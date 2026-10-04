#!/usr/bin/env python3
"""Differential test: this engine vs Pokemon Showdown on generated battles.

Both simulators receive the same validated teams and the same choices (a seeded random policy over the
legal actions, which must agree), and every random draw in both is pinned to one fixed value per case
("quantile" mode: crits, misses, procs and damage rolls are the same semantic draw in both, whatever the
number of RNG calls).  After every decision the compared state must match:

    every Pokemon's HP / max HP / status (fainted normalised) / stats / boosts / ability / item / PP /
    Substitute HP, the active Pokemon, weather, Spikes layers, Reflect / Light Screen / Wish presence,
    the legal actions of both sides and the result.

The first difference ends the case.  Cases where both actives had equal Speed are flagged separately
(speed ties are shuffled differently by the two simulators).

    bash tests/showdown_differential/setup.sh          # once: download + build the pinned Showdown
    python3 tests/showdown_differential/run.py --count 500 --out /tmp/sd-results.jsonl
    python3 tests/showdown_differential/run.py --replay 17 -v      # one case with both logs
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import Action, Battle, Dex, Rules, random_team  # noqa: E402
from engine.rng import BattleRNG  # noqa: E402

FORMAT = "gen3ou"
PRESETS = {"gen3ou": "gen3_ou", "gen2ou": "gen2_ou", "gen1ou": "gen1_ou"}
QUANTILES = (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99)
STATS = ("atk", "def", "spa", "spd", "spe")


class FixedRNG(BattleRNG):
    """Every draw uses the same 32-bit value R, exactly like Showdown's PRNG.random with a fixed source."""

    def __init__(self, R: int):
        super().__init__(0)
        self.R = R

    def _rand(self, n: int) -> int:
        return (self.R * int(n)) >> 32

    def chance(self, numerator, denominator=1):
        return self._rand(denominator) < numerator

    def range(self, lo, hi):
        return lo + self._rand(hi - lo)

    def randint(self, lo, hi):
        return self.range(lo, hi + 1)

    def sample(self, seq):
        return seq[self._rand(len(seq))]

    def shuffle(self, lst):                 # Showdown PRNG.shuffle (Fisher-Yates from the front)
        start, end = 0, len(lst)
        while start < end - 1:
            j = self.range(start, end)
            if j != start:
                lst[start], lst[j] = lst[j], lst[start]
            start += 1

    def damage_roll(self, base):
        return (base * (100 - self._rand(16))) // 100


class Bridge:
    def __init__(self, showdown: Path):
        self.proc = subprocess.Popen(["node", str(HERE / "bridge.js"), str(showdown)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)

    def call(self, **msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        out = json.loads(self.proc.stdout.readline())
        if not out["ok"]:
            raise RuntimeError(out["error"])
        return out["data"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def to_showdown_set(dex: Dex, p, rules: Rules | None = None) -> dict:
    sp = dex.species[p.species]
    out = {"name": sp.name, "species": sp.name, "item": p.item or "", "ability": p.ability, "moves": list(p.moves),
           "nature": p.nature, "evs": dict(p.evs), "ivs": dict(p.ivs), "gender": p.gender or "", "level": 100,
           "happiness": 255}
    if rules is not None and rules["stat_formula"] == "dv_statexp":
        # gen 1-2: maxed stat experience, no natures (Showdown reads EVs as stat experience / 4)
        out.update(evs={s: 255 for s in ("hp",) + STATS}, nature="")
        if rules["held_items"] is False:
            out["item"] = ""
    return out


def normalise_hidden_power(dex: Dex, team, hpivs: dict, gen: int = 3) -> None:
    if gen <= 2:
        for p in team:
            dvs = {s: 15 for s in STATS}
            for m in p.moves:
                if dex.moves[m].base_id == "hiddenpower" and m != "hiddenpower":
                    dvs.update(hpivs[dex.moves[m].type.lower()])
            dvs["spd"] = dvs["spa"]                       # one Special DV
            hp = (dvs["atk"] & 1) * 8 + (dvs["def"] & 1) * 4 + (dvs["spe"] & 1) * 2 + (dvs["spa"] & 1)
            p.ivs = {s: 2 * v + 1 if v == 15 else 2 * v for s, v in dict(dvs, hp=hp).items()}
            p.ivs = {s: min(31, v) for s, v in p.ivs.items()}
            p.gender = None                               # derived from the Attack DV
        return
    for p in team:
        for m in p.moves:
            if dex.moves[m].base_id == "hiddenpower" and m != "hiddenpower":
                ivs = {s: 31 for s in ("hp",) + STATS}
                ivs.update(hpivs[dex.moves[m].type.lower()])
                p.ivs = ivs


def sd_move_id(dex: Dex, mid: str) -> str:
    return "hiddenpower" if mid in dex.moves and dex.moves[mid].base_id == "hiddenpower" else mid


def engine_legal(b: Battle, dex: Dex, side: int) -> dict:
    if b.ended:
        return {"kind": "end"}
    req = b.request(side)
    if req.kind in ("wait", "end"):
        return {"kind": req.kind}
    sw = sorted(a.index for a in req.actions if a.kind == "switch")
    if req.kind == "switch":
        return {"kind": "switch", "switches": sw}
    moves = []
    for a in req.actions:
        if a.kind == "recharge":
            moves.append("recharge")
        elif a.kind == "move":
            moves.append("struggle" if a.index == -1 else sd_move_id(dex, b.sides[side].active.moves[a.index].id))
    return {"kind": "move", "moves": moves, "switches": sw}


def engine_state(b: Battle, dex: Dex) -> dict:
    sides = []
    for s in b.sides:
        mons = []
        for p in s.team:
            sub = p.volatiles.get("substitute")
            mons.append({
                "idx": p.position, "hp": p.hp, "maxhp": p.maxhp,
                "status": "fnt" if p.fainted else (p.status or ""),
                "boosts": dict(p.boosts), "ability": p.ability or "", "item": p.item or "",
                "pp": [m.pp for m in p.moves], "sub": sub["hp"] if sub else None,
                "stats": {k: p.stats[k] for k in STATS}, "volatiles": sorted(p.volatiles),
            })
        sides.append({
            "active": s.active.position if s.active is not None else None,
            "spikes": s.conditions.get("spikes", {}).get("layers", 0),
            "reflect": "reflect" in s.conditions, "lightscreen": "lightscreen" in s.conditions,
            "wish": "wish" in s.slot_conditions, "mons": mons, "legal": engine_legal(b, dex, s.index),
        })
    winner = "" if b.winner is None else b.sides[b.winner].name
    return {"ended": b.ended, "winner": winner, "turn": b.turn, "weather": b.field.weather or "", "sides": sides}


def norm_legal(lg: dict) -> dict:
    out = {"kind": lg["kind"]}
    if "moves" in lg:
        # gen 1 Showdown offers a single "Fight" button while asleep / frozen / partially trapped: any move is the same
        out["moves"] = ["fight"] if lg["moves"] == ["fight"] else sorted(lg["moves"])
    if "switches" in lg:
        out["switches"] = sorted(lg["switches"])
    return out


def compare(e: dict, s: dict) -> list[str]:
    diffs = []
    if e["ended"] != s["ended"]:
        diffs.append(f"ended {e['ended']} vs {s['ended']}")
    if e["ended"] and s["ended"] and e["winner"] != s["winner"]:
        diffs.append(f"winner {e['winner']!r} vs {s['winner']!r}")
    if e["weather"] != s["weather"]:
        diffs.append(f"weather {e['weather']!r} vs {s['weather']!r}")
    for i, (es, ss) in enumerate(zip(e["sides"], s["sides"])):
        tag = f"p{i + 1}"
        for k in ("active", "spikes", "reflect", "lightscreen", "wish"):
            if es[k] != ss[k]:
                diffs.append(f"{tag} {k} {es[k]} vs {ss[k]}")
        el, sl = norm_legal(es["legal"]), norm_legal(ss["legal"])
        if sl.get("moves") == ["fight"] and el.get("moves"):
            el["moves"] = ["fight"]
        if not (e["ended"] or s["ended"]) and el != sl:
            diffs.append(f"{tag} legal {norm_legal(es['legal'])} vs {norm_legal(ss['legal'])}")
        for em, sm in zip(es["mons"], ss["mons"]):
            name = f"{tag}[{em['idx']}]"
            fields = ("hp", "maxhp", "status") if em["status"] == "fnt" or sm["status"] == "fnt" else \
                ("hp", "maxhp", "status", "boosts", "ability", "item", "pp", "sub", "stats")
            for k in fields:
                if em[k] != sm[k]:
                    diffs.append(f"{name} {k} {em[k]} vs {sm[k]}")
    return diffs


def make_case(dex: Dex, rules: Rules, bridge: Bridge, hpivs: dict, rng: random.Random, stats: Counter):
    while True:
        t0 = random_team(dex, rng=rng, rules=rules)
        t1 = random_team(dex, rng=rng, rules=rules)
        normalise_hidden_power(dex, t0, hpivs, rules.gen)
        normalise_hidden_power(dex, t1, hpivs, rules.gen)
        s0 = [to_showdown_set(dex, p, rules) for p in t0]
        s1 = [to_showdown_set(dex, p, rules) for p in t1]
        v = bridge.call(cmd="validate", p1=s0, p2=s1, format=FORMAT)
        if v["p1"] or v["p2"]:
            stats["rejected"] += 1
            for prob in (v["p1"] or []) + (v["p2"] or []):
                stats["reject:" + prob[:90]] += 1
            continue
        return t0, t1, s0, s1


def choose(b: Battle, dex: Dex, side: int, rng: random.Random, exclude=()):
    acts = [a for a in b.legal_actions(side) if a not in exclude]
    a = rng.choice(acts)
    if a.kind == "switch":
        return a, {"kind": "switch", "idx": a.index}
    if a.kind == "recharge":
        return a, {"kind": "move", "id": "recharge"}
    if a.index == -1:
        return a, {"kind": "move", "id": "struggle"}
    return a, {"kind": "move", "id": sd_move_id(dex, b.sides[side].active.moves[a.index].id)}


def run_case(case_id: int, seed: int, dex: Dex, rules: Rules, bridge: Bridge, hpivs: dict, max_turns: int,
             stats: Counter, verbose: bool = False, hook=None) -> dict:
    rng = random.Random(seed * 1_000_003 + case_id)
    t0, t1, s0, s1 = make_case(dex, rules, bridge, hpivs, rng, stats)
    q = QUANTILES[case_id % len(QUANTILES)]
    R = int(q * 2 ** 32)
    b = Battle(dex, t0, t1, seed=case_id, rules=rules, max_turns=10 ** 6)
    b.rng = FixedRNG(R)
    b.start()
    sd = bridge.call(cmd="start", R=R, p1=s0, p2=s1, format=FORMAT)
    tie = False
    log_from = 0
    transitions = 0
    history = []
    result = {"id": case_id, "q": q, "teams": [s0, s1]}
    while True:
        es = engine_state(b, dex)
        diffs = compare(es, sd)
        if diffs:
            result.update(outcome="diverged", tie=tie, turn=b.turn, diffs=diffs, history=history,
                          engine_log=b.log_lines[-60:], showdown_log=sd.get("log", [])[-60:])
            return result
        if b.ended:
            result.update(outcome="matched_end", tie=tie, turn=b.turn)
            return result
        if b.turn >= max_turns and b.phase == "move":
            result.update(outcome="matched_cutoff", tie=tie, turn=b.turn)
            return result
        if b.phase == "move":
            p, o = b.sides[0].active, b.sides[1].active
            if b.action_speed(p) == b.action_speed(o):
                tie = True
        if hook is not None:
            hook(b, bridge, transitions)
        choices, sd_choices = {}, {}
        for side in (0, 1):
            if b.request(side).kind in ("wait", "end"):
                continue
            choices[side], sd_choices[f"p{side + 1}"] = choose(b, dex, side, rng)
        # Showdown first: a choice it rejects (Imprison-sealed move it hides in the request) is re-picked
        rejected = {0: set(), 1: set()}
        for _ in range(8):
            sd_new = bridge.call(cmd="choose", choices=sd_choices, logFrom=log_from)
            if not sd_new["errors"]:
                break
            stats["showdown_rejected_choice"] += 1
            retry = {}
            for sid, err in sd_new["errors"].items():
                side = int(sid[1]) - 1
                rejected[side].add(choices[side])
                choices[side], retry[sid] = choose(b, dex, side, rng, exclude=rejected[side])
                history.append({"rejected": sid, "error": err})
            sd_choices = retry
        sd = sd_new
        log_from = sd["logLen"]
        history.append({k: str(v) for k, v in choices.items()})
        b.step(choices)
        transitions += 1
        stats["transitions"] += 1
        if verbose:
            print(f"turn {b.turn}: {history[-1]}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261003)
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--showdown", default=os.environ.get("SHOWDOWN_DIR", str(HERE / "pokemon-showdown")))
    ap.add_argument("--out", default=None, help="write every non-matching case as JSON lines")
    ap.add_argument("--replay", type=int, default=None, help="run one case id and print both logs")
    ap.add_argument("--format", default="gen3ou", choices=sorted(PRESETS))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    global FORMAT
    FORMAT = args.format
    rules = Rules(preset=PRESETS[FORMAT])
    dex = Dex.load(rules.gen, rules.chart)
    bridge = Bridge(Path(args.showdown))
    hpivs = bridge.call(cmd="hpivs", gen=rules.gen)
    stats: Counter = Counter()
    if args.replay is not None:
        r = run_case(args.replay, args.seed, dex, rules, bridge, hpivs, args.max_turns, stats, verbose=args.verbose)
        print(json.dumps({k: v for k, v in r.items() if k not in ("engine_log", "showdown_log", "teams")}, indent=1))
        if "engine_log" in r:
            print("---- engine log (tail)\n" + "\n".join(r["engine_log"]))
            print("---- showdown log (tail)\n" + "\n".join(r["showdown_log"]))
        bridge.close()
        return
    out = open(args.out, "w") if args.out else None
    outcomes: Counter = Counter()
    t = time.time()
    for cid in range(args.start, args.start + args.count):
        try:
            r = run_case(cid, args.seed, dex, rules, bridge, hpivs, args.max_turns, stats)
        except Exception as e:  # noqa: BLE001 - record adapter/engine errors as their own outcome
            r = {"id": cid, "outcome": "error", "error": repr(e)}
        key = r["outcome"] + ("_tie" if r.get("tie") and r["outcome"] == "diverged" else "")
        outcomes[key] += 1
        if out and r["outcome"] not in ("matched_end", "matched_cutoff"):
            out.write(json.dumps(r) + "\n")
            out.flush()
    bridge.close()
    print(json.dumps({"outcomes": dict(outcomes), "transitions": stats["transitions"],
                      "rejected_team_pairs": stats["rejected"],
                      "showdown_rejected_choices": stats["showdown_rejected_choice"],
                      "seconds": round(time.time() - t, 1)}, indent=1))
    rej = [(k, v) for k, v in stats.items() if k.startswith("reject:")]
    for k, v in sorted(rej, key=lambda kv: -kv[1])[:15]:
        print(f"  {v:5d}  {k}")


if __name__ == "__main__":
    main()
