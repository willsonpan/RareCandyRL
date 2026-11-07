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

from engine import Battle, Dex, Rules, random_team  # noqa: E402
from engine.rng import BattleRNG  # noqa: E402

FORMAT = "gen3ou"
STRICT = False
OBSERVE = False
RNG_MODE = "quantile"
PRESETS = {"gen3ou": "gen3_ou", "gen2ou": "gen2_ou", "gen1ou": "gen1_ou",
           "gen3ubers": "gen3_ubers", "gen2ubers": "gen2_ubers", "gen1ubers": "gen1_ubers"}
POLICY = "random"
POLICIES = ("random", "greedy", "maxdamage", "setup")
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


def hash32(text: str) -> int:
    """FNV-1a, then murmur3's fmix32 (bridge.js hash32)."""
    h = 0x811C9DC5
    for ch in text.encode():
        h = ((h ^ ch) * 0x01000193) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


# "labeled" mode: engine function (innermost first) -> purpose name, the same names bridge.js gives Showdown's draws.
# A callable gets (method, args). Effect handlers use Showdown's "fx:<effect>:<event>" form.
def _contact_ability(frame, method, args):
    p = frame.f_locals.get("p")
    return f"fx:{p.ability}:DamagingHit" if p is not None else "fx:?:DamagingHit"


ENGINE_LABELS = {
    "speed_sort": "speed_tie",
    "insert_order": "speed_tie",
    "force_switch": "phaze",
    "damage_roll": "damage_roll",
    "_old_damage": "damage_roll",
    "get_damage": "crit",
    "_try_move_hit": lambda f, m, a: "accuracy" if m == "chance" else "multihit",
    "_apply_secondaries": "secondary",
    "_hit_substitute": "secondary",
    "_apply_self_effects": "self_roll",
    "_before_move": lambda f, m, a: {(1, 5): "fx:frz:BeforeMove", (1, 2): "fx:confusion:BeforeMove"}.get(
        tuple(a), "fx:par:BeforeMove"),
    "set_status": "fx:slp:Start",
    "add_volatile": "fx:confusion:Start",
    "_encore_duration": "encore:duration",
    "_partialtrap_duration": "partiallytrapped:duration",
    "_frz_residual": "fx:frz:Residual",
    "_stall_try_hit": "fx:stall:StallMove",
    "on_damaging_hit": _contact_ability,
    "_effectspore_hit": "fx:effectspore:DamagingHit",
    "_focusband_damage": "fx:focusband:Damage",
    "_present_modify": "fx:present:ModifyMove",
    "_sleeptalk_try": "fx:sleeptalk:Hit",
    "_triattack_hit": lambda f, m, a: "secondary" if m == "chance" else "fx:triattack:Hit",
    "_partialtrap_hit": "partialtrappinglock:duration",
    "_psywave_damage": "damageCallback:psywave",
    "_try_pursuit": "fx:pursuit:BeforeSwitchOut",
}


class LabeledRNG(BattleRNG):
    """Each draw is hash(seed, turn, purpose), like bridge.js labeled mode; draw counts do not matter."""

    def __init__(self, seed: int, battle: Battle):
        super().__init__(0)
        self.label_seed = seed
        self.battle = battle
        self.counts: Counter = Counter()

    def _label(self, method: str, args: tuple) -> str:
        f = sys._getframe(2)
        while f is not None:
            rule = ENGINE_LABELS.get(f.f_code.co_name)
            if rule is not None:
                label = rule if isinstance(rule, str) else rule(f, method, args)
                # a handler's pick is independent of its proc roll (bridge.js adds the same suffix)
                return label + ":sample" if label.startswith("fx:") and method == "sample" else label
            f = f.f_back
        return "unknown:" + sys._getframe(2).f_code.co_name

    def _draw(self, n: int, method: str, args: tuple) -> int:
        label = self._label(method, args)
        self.counts[label] += 1
        r = (hash32(f"{self.label_seed}:{self.battle.turn}:{label}") * int(n)) >> 32
        if self.outcomes is not None:
            self.outcomes.setdefault(f"{label}/{int(n)}", set()).add(r)
        return r

    outcomes: dict | None = None            # "label/n" -> results seen (coverage report)

    def chance(self, numerator, denominator=1):
        return self._draw(denominator, "chance", (numerator, denominator)) < numerator

    def range(self, lo, hi):
        return lo + self._draw(hi - lo, "range", (lo, hi))

    def randint(self, lo, hi):
        return lo + self._draw(hi + 1 - lo, "randint", (lo, hi))

    def sample(self, seq):
        return seq[self._draw(len(seq), "sample", ())]

    def shuffle(self, lst):                 # Showdown PRNG.shuffle (Fisher-Yates from the front)
        start, end = 0, len(lst)
        while start < end - 1:
            j = start + self._draw(end - start, "shuffle", ())
            if j != start:
                lst[start], lst[j] = lst[j], lst[start]
            start += 1

    def damage_roll(self, base):
        return (base * (100 - self._draw(16, "damage_roll", ()))) // 100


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


# --strict: the effect-state fields compared (engine name -> Showdown name); bridge.js STRICT_KEYS is the same list
STRICT_KEYS = {"duration": "duration", "time": "time", "stage": "stage", "counter": "counter", "hp": "hp",
               "move": "move", "layers": "layers", "skipped": "skippedTime"}


def to_id(text: str) -> str:
    return "".join(c for c in str(text).lower() if c.isalnum())


def pick(st: dict | None) -> dict:
    out = {}
    for ek, sk in STRICT_KEYS.items():
        v = (st or {}).get(ek)
        if v is None:
            continue
        if not isinstance(v, (bool, int, float, str)):
            v = getattr(v, "id", "")
        if sk == "move":
            v = to_id(v)
        out[sk] = v
    return out


def engine_state(b: Battle, dex: Dex) -> dict:
    # requests first: building one retires a dead Choice lock (Showdown onDisableMove ran when its request was made)
    legal = [engine_legal(b, dex, s.index) for s in b.sides]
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
                "vstate": {k: pick(v) for k, v in p.volatiles.items()},
                "sstate": pick(p.status_state) if p.status else {},
                "lastMove": sd_move_id(dex, p.last_move) if p.last_move else "",
                "modStats": dict(p.mod_stats) if b.rules.gen == 1 else None,
            })
        sides.append({
            "active": s.active.position if s.active is not None else None,
            "spikes": s.conditions.get("spikes", {}).get("layers", 0),
            "reflect": "reflect" in s.conditions, "lightscreen": "lightscreen" in s.conditions,
            "wish": "wish" in s.slot_conditions, "mons": mons, "legal": legal[s.index],
            "conds": {k: pick(v) for k, v in s.conditions.items()},
            "slot": {k: pick(v) for k, v in s.slot_conditions.items()},
        })
    winner = "" if b.winner is None else b.sides[b.winner].name
    return {"ended": b.ended, "winner": winner, "turn": b.turn, "phase": b.phase, "gen": b.rules.gen,
            "weather": b.field.weather or "",
            "weatherDuration": b.field.weather_turns or 0, "sides": sides}


# --strict normalisation of representation-only differences (never behaviour); each entry names its reason.
# Showdown sets the Sleep Talk counter lazily, and gen 1-2 keep Toxic's counter in residualdmg (no stage): 0 == absent
SKIP_ZERO = {"skippedTime", "stage"}
def _released(sd: dict) -> bool:
    st = sd.get("twoturnmove") or {}
    return st.get("duration") == 1 and norm_move_id(st.get("move")) not in sd


# Effects Showdown may hold while the engine does not: excused only when the engine lacks them (when both have one,
# it is compared). Each predicate gets Showdown's effect dict for that Pokemon / side.
SHOWDOWN_EXTRA_OK = {
    "substitutebroken": (lambda sd: True, "gen 4 mod bookkeeping (inherited by gen 3); only read for U-turn"),
    "trapper": (lambda sd: True, "marks the source of 'trapped'; the engine keeps the source inside 'trapped'"),
    # one-turn markers that Showdown keeps until the end-of-turn countdown; they only act before the holder's own
    # move that turn, which the engine reads from the queued action or consumes at that point
    "pursuit": (lambda sd: True, "beforeTurnCallback marker; the engine reads the queued Pursuit"),
    "counter": (lambda sd: True, "beforeTurnCallback marker; the engine keeps damage_taken_this_turn"),
    "mirrorcoat": (lambda sd: True, "as counter"),
    "beatup": (lambda sd: True, "beforeTurnCallback marker; the engine reads the queued Beat Up"),
    "flinch": (lambda sd: sd["flinch"].get("duration") == 1,
               "read at the holder's BeforeMove, where the engine removes it; Showdown waits for the residual"),
    "twoturnmove": (_released, "after the release Showdown keeps it until the residual; the engine drops it at once"),
    "fakepartiallytrapped": (lambda sd: True, "gen 1 interface only: hides the end of Wrap from the request "
                                              "(maybeLocked), no mechanics"),
    "partiallytrapped": (lambda sd: sd["partiallytrapped"].get("sourceActive") is False,
                         "trapper fainted or left: Showdown ends it at the next residual without damage or trapping, "
                         "the engine at once"),
}
IGNORED_FIELDS = {
    ("mustrecharge", "duration"): "Showdown's 2-turn bound; both remove the volatile at the recharge turn's "
                                  "BeforeMove, so the bound never decides anything",
}


def norm_move_id(v):
    # typed Hidden Power ids (engine) vs Showdown's single "hiddenpower"
    return "hiddenpower" if isinstance(v, str) and v.startswith("hiddenpower") else v


def norm_effects(d: dict, showdown: bool = False) -> dict:
    out = {}
    charging = norm_move_id((d.get("twoturnmove") or {}).get("move"))
    for k, st in d.items():
        if showdown and charging and k == charging:
            continue    # Showdown's twoturnmove.onStart also adds a volatile named after the charging move
        st = dict(st)
        st.pop("sourceActive", None)
        src = st.pop("sourceEffect", None)
        if showdown and k == "partiallytrapped" and src:
            st["move"] = src    # Showdown keeps the trapping move as the effect's source; the engine as "move"
        out[k] = {f: norm_move_id(to_id(v)) if f == "move" else v for f, v in st.items()
                  if not (f in SKIP_ZERO and v == 0) and (k, f) not in IGNORED_FIELDS}
    return out


# which Showdown field holds the last move the mechanics read, per generation: gen 3 Encore / Torment / Choice read
# lastMove; gen 2 Encore reads lastMoveEncore (lastMove is also wiped by any switch-in, which only Mirror Move,
# Disable and Conversion2 read, none of them in the pools); gen 1 Counter reads the side's moves, compared nowhere yet
LAST_MOVE_FIELD = {3: "lastMove", 2: "lastMoveEncore", 1: None}


def diff_effects(label: str, ev: dict, sv: dict) -> list[str]:
    """One line per effect present on one side only, and per differing field of a shared effect."""
    sv = {k: v for k, v in sv.items() if not (k in SHOWDOWN_EXTRA_OK and k not in ev and SHOWDOWN_EXTRA_OK[k][0](sv))}
    ev, sv = norm_effects(ev), norm_effects(sv, showdown=True)
    out = []
    for k in sorted(set(ev) | set(sv)):
        if k not in sv:
            out.append(f"{label} {k} engine only {ev[k]}")
        elif k not in ev:
            out.append(f"{label} {k} showdown only {sv[k]}")
        else:
            for f in sorted(set(ev[k]) | set(sv[k])):
                if ev[k].get(f) != sv[k].get(f):
                    out.append(f"{label} {k}.{f} {ev[k].get(f)} vs {sv[k].get(f)}")
    return out


def compare_strict(e: dict, s: dict) -> list[str]:
    diffs = []
    # the engine increments its turn when a turn starts, Showdown when the next turn's choices open: at a move
    # decision Showdown is one ahead, during a replacement inside a turn both show the same number
    want = e["turn"] + (1 if e["phase"] == "move" else 0)
    if want != s["turn"] and not (e["ended"] or s["ended"]):
        diffs.append(f"turn {e['turn']} ({e['phase']}) vs {s['turn']}")
    if e["weather"] and e["weatherDuration"] != s.get("weatherDuration", 0):
        diffs.append(f"weatherDuration {e['weatherDuration']} vs {s.get('weatherDuration')}")
    for i, (es, ss) in enumerate(zip(e["sides"], s["sides"])):
        tag = f"p{i + 1}"
        diffs += diff_effects(f"{tag} side", es["conds"], ss["conds"])
        diffs += diff_effects(f"{tag} slot", es["slot"], ss["slot"])
        for em, sm in zip(es["mons"], ss["mons"]):
            if em["status"] == "fnt" or sm["status"] == "fnt":
                continue
            name = f"{tag}[{em['idx']}]"
            diffs += diff_effects(f"{name} volatile", em["vstate"], sm["vstate"])
            est = dict(em["sstate"])
            if e["gen"] <= 2:
                est.pop("stage", None)    # gen 1-2: Toxic's counter is residualdmg.counter (compared as a volatile)
            diffs += diff_effects(f"{name} status", {em["status"]: est} if em["status"] else {},
                                  {sm["status"]: sm["sstate"]} if sm["status"] else {})
            field = LAST_MOVE_FIELD.get(e["gen"])
            if field and norm_move_id(em["lastMove"]) != norm_move_id(sm.get(field, "")):
                diffs.append(f"{name} lastMove {em['lastMove']} vs {field} {sm.get(field)}")
            # gen 1 modified stats: only the active Pokemon's are live (both simulators keep stale bench values)
            if em["idx"] == es["active"] and em["modStats"] != sm["modStats"]:
                diffs.append(f"{name} modStats {em['modStats']} vs {sm['modStats']}")
    return diffs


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


class Coverage:
    """Which pool entries the run actually exercised (moves executed; species / items / abilities of Pokemon that
    were sent out), and team draws biased toward the least-covered ones (--coverage)."""

    KINDS = ("move", "item", "ability", "species")

    def __init__(self, dex: Dex, rules: Rules, bias: float):
        bl = rules.banlist()
        banned = set(bl["moves"]) | set(bl["items"]) | set(bl["abilities"])
        tiers, bspecies = set(bl["tiers"]), set(bl["species"])
        self.dex, self.rules, self.bias = dex, rules, bias
        self.species = sorted(s for s, sp in dex.species.items() if s in dex.pools["speciesUsage"]
                              and sp.tier not in tiers and s not in bspecies)
        learnable = set().union(*(set(dex.moves) if dex.species[s].can_sketch else dex.species[s].learnset_pool
                                  for s in self.species))
        self.pool = {
            "move": sorted(m for m in learnable if m in dex.moves and m not in banned and m != "struggle"),
            "item": sorted(i for i in dex.items if i not in banned) if rules["held_items"] else [],
            "ability": sorted({a for s in self.species for a in dex.species[s].abilities} - banned)
            if rules["abilities"] else [],
            "species": self.species,
        }
        self.used = {k: Counter() for k in self.KINDS}

    def record(self, b: Battle) -> None:
        for entry in b.action_log:
            if entry[0] == "move":
                self.used["move"][entry[3]] += 1
        for s in b.sides:
            for p in s.team:
                if p.revealed:
                    self.used["species"][p.species.id] += 1
                    if p.set.item:
                        self.used["item"][p.set.item] += 1
                    if p.base_ability:
                        self.used["ability"][p.base_ability] += 1

    def target(self, rng: random.Random):
        kinds = [k for k in self.KINDS if self.pool[k]]
        kind = rng.choice(kinds)
        low = min(self.used[kind][x] for x in self.pool[kind])
        return kind, rng.choice([x for x in self.pool[kind] if self.used[kind][x] == low])

    def forced_set(self, rng: random.Random, kind: str, key: str):
        from engine.team import random_set
        dex = self.dex
        if kind == "species":
            cands = [key]
        elif kind == "move":
            cands = [s for s in self.species if dex.species[s].can_sketch or key in dex.species[s].learnset_pool]
        elif kind == "ability":
            cands = [s for s in self.species if key in dex.species[s].abilities]
        else:
            cands = self.species
        if not cands:
            return None
        p = random_set(dex, rng.choice(cands), rng=rng, rules=self.rules)
        if kind == "move" and key not in p.moves:
            if len(p.moves) < 4:
                p.moves.append(key)
            else:
                p.moves[rng.randrange(4)] = key
        elif kind == "ability":
            p.ability = key
        elif kind == "item":
            p.item = key
        return p

    def report(self) -> None:
        print("coverage (pool entries exercised in battle):")
        for k in self.KINDS:
            if not self.pool[k]:
                continue
            missing = [x for x in self.pool[k] if not self.used[k][x]]
            print(f"  {k:8s} {len(self.pool[k]) - len(missing):4d} / {len(self.pool[k]):<4d}"
                  + (f"  never: {' '.join(missing[:40])}{' ...' if len(missing) > 40 else ''}" if missing else ""))


COVERAGE: Coverage | None = None


def make_case(dex: Dex, rules: Rules, bridge: Bridge, hpivs: dict, rng: random.Random, stats: Counter):
    while True:
        t0 = random_team(dex, rng=rng, rules=rules)
        t1 = random_team(dex, rng=rng, rules=rules)
        if COVERAGE is not None and rng.random() < COVERAGE.bias:
            from engine import validate_team
            team = rng.choice((t0, t1))
            kind, key = COVERAGE.target(rng)
            p = COVERAGE.forced_set(rng, kind, key)
            if p is None:
                continue
            same = [i for i, q in enumerate(team) if q.species == p.species]
            team[same[0] if same else rng.randrange(len(team))] = p
            try:
                validate_team(dex, team, rules)
            except Exception:  # noqa: BLE001 - an illegal forced set: draw again
                stats["coverage_rejected"] += 1
                continue
            stats[f"coverage_forced:{kind}"] += 1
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


def policy_action(b: Battle, dex: Dex, side: int, rng: random.Random, policy: str, acts: list):
    """The action a policy picks, from the engine's state (the simulators agree on it up to the first difference).
    random: uniform; greedy / maxdamage: the heuristic bots (observation only); setup: status moves (boosts,
    hazards, statuses, screens) three times out of four, else uniform, to reach set-up and stall positions."""
    if policy in ("greedy", "maxdamage"):
        from engine.observe import observe
        from heuristics.score import pick
        a = pick(observe(b, side), b.request(side), dex, mode=policy, rng=rng, rules=b.rules)
        return a if a in acts else rng.choice(acts)
    if policy == "setup":
        p = b.sides[side].active
        status = [a for a in acts if a.kind == "move" and a.index >= 0 and p is not None
                  and dex.moves[p.moves[a.index].id].category == "Status"]
        if status and rng.random() < 0.75:
            return rng.choice(status)
    return rng.choice(acts)


def choose(b: Battle, dex: Dex, side: int, rng: random.Random, exclude=(), policy: str = "random"):
    acts = [a for a in b.legal_actions(side) if a not in exclude]
    a = policy_action(b, dex, side, rng, policy, acts)
    if a.kind == "switch":
        return a, {"kind": "switch", "idx": a.index}
    if a.kind == "recharge":
        return a, {"kind": "move", "id": "recharge"}
    if a.index == -1:
        return a, {"kind": "move", "id": "struggle"}
    return a, {"kind": "move", "id": sd_move_id(dex, b.sides[side].active.moves[a.index].id)}


def run_case(case_id: int, seed: int, dex: Dex, rules: Rules, bridge: Bridge, hpivs: dict, max_turns: int,
             stats: Counter, verbose: bool = False, hook=None, teams=None) -> dict:
    team_rng = random.Random(seed * 1_000_003 + case_id)
    if teams is None:
        t0, t1, s0, s1 = make_case(dex, rules, bridge, hpivs, team_rng, stats)
    else:                                     # --teams-from: the recorded (already normalised) teams of the case
        from engine import PokemonSet
        t0, t1 = ([PokemonSet.from_dict(d) for d in t] for t in teams)
        s0, s1 = ([to_showdown_set(dex, p, rules) for p in t] for t in (t0, t1))
    # With --coverage the team draw depends on the run so far, so the decisions get their own stream and a case
    # replays exactly from its recorded teams; without it they share the team stream (as in the earlier runs, whose
    # case ids the regression tests cite)
    rng = random.Random(f"decisions:{seed}:{case_id}") if (COVERAGE is not None or teams is not None) else team_rng
    b = Battle(dex, t0, t1, seed=case_id, rules=rules)          # the rules' turn limit (1000, as in Showdown)
    pol = [rng.choice(POLICIES) for _ in (0, 1)] if POLICY == "mix" else [POLICY, POLICY]
    if RNG_MODE == "labeled":
        q, R, label_seed = None, 0, seed * 1_000_003 + case_id
        b.rng = LabeledRNG(label_seed, b)
    else:
        q, label_seed = QUANTILES[case_id % len(QUANTILES)], 0
        R = int(q * 2 ** 32)
        b.rng = FixedRNG(R)
    b.start()
    sd = bridge.call(cmd="start", R=R, mode=RNG_MODE, labelSeed=label_seed, p1=s0, p2=s1, format=FORMAT)
    if RNG_MODE == "labeled":
        b.rng.counts = stats.setdefault("engine_labels", Counter())
        b.rng.outcomes = stats.setdefault("engine_outcomes", {})
    tie = False
    log_from = sd.get("logLen", 0)
    views = None
    if OBSERVE:
        from observe_view import SideView, side_lines
        views = [SideView("p1"), SideView("p2")]
        for i, v in enumerate(views):
            v.feed(side_lines(sd.get("log", []), f"p{i + 1}"))
    transitions = 0
    history = []
    result = {"id": case_id, "q": q, "policies": pol, "teams": [s0, s1],
              "engine_teams": [[p.to_dict() for p in t0], [p.to_dict() for p in t1]]}
    trace = {"format": FORMAT, "id": case_id, "rng": RNG_MODE, "R": R, "label_seed": label_seed,
             "engine_teams": result["engine_teams"], "choices": [], "hashes": []}
    while True:
        es = engine_state(b, dex)
        trace["hashes"].append(state_hash(es))
        diffs = compare(es, sd)
        if STRICT and not diffs:
            diffs = compare_strict(es, sd)
        if views is not None and not diffs:
            from engine.observe import observe
            from observe_view import diff_views, engine_view
            for i, v in enumerate(views):
                diffs += diff_views(f"p{i + 1} sees", engine_view(observe(b, i)), v.view())
        if diffs:
            result.update(outcome="diverged", tie=tie, turn=b.turn, diffs=diffs, history=history,
                          engine_log=b.log_lines[-60:], showdown_log=sd.get("log", [])[-60:])
            return result
        if b.ended or (b.turn >= max_turns and b.phase == "move"):
            if COVERAGE is not None:
                COVERAGE.record(b)
            result.update(outcome="matched_end" if b.ended else "matched_cutoff", tie=tie, turn=b.turn, trace=trace)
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
            choices[side], sd_choices[f"p{side + 1}"] = choose(b, dex, side, rng, policy=pol[side])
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
                choices[side], retry[sid] = choose(b, dex, side, rng, exclude=rejected[side], policy=pol[side])
                history.append({"rejected": sid, "error": err})
            sd_choices = retry
        sd = sd_new
        log_from = sd["logLen"]
        if views is not None:
            for i, v in enumerate(views):
                v.feed(side_lines(sd.get("log", []), f"p{i + 1}"))
        history.append({k: str(v) for k, v in choices.items()})
        trace["choices"].append({str(s): [a.kind, a.index, a.move_id] for s, a in choices.items()})
        b.step(choices)
        transitions += 1
        stats["transitions"] += 1
        if verbose:
            print(f"turn {b.turn}: {history[-1]}")


def state_hash(es: dict) -> str:
    """Fingerprint of the engine's compared state at one decision (recorded traces, tests/test_showdown_traces.py)."""
    import hashlib
    return hashlib.blake2b(json.dumps(es, sort_keys=True, default=str).encode(), digest_size=8).hexdigest()


def replay_trace(rec: dict) -> str | None:
    """Replay a recorded, Showdown-verified case in the engine alone (no Node): the same teams, RNG mode and
    choices. Returns where the engine's state first leaves the recorded trajectory, or None if it never does."""
    from engine import Action, PokemonSet
    rules = Rules(preset=PRESETS[rec["format"]])
    dex = Dex.load(rules.gen, rules.chart)
    t0, t1 = ([PokemonSet.from_dict(d) for d in t] for t in rec["engine_teams"])
    b = Battle(dex, t0, t1, seed=rec["id"], rules=rules)
    b.rng = LabeledRNG(rec["label_seed"], b) if rec["rng"] == "labeled" else FixedRNG(rec["R"])
    b.start()
    for k, h in enumerate(rec["hashes"]):
        if state_hash(engine_state(b, dex)) != h:
            return f"decision {k} (engine turn {b.turn}, phase {b.phase})"
        if k < len(rec["choices"]):
            b.step({int(s): Action(kind, idx, mid) for s, (kind, idx, mid) in rec["choices"][k].items()})
    return None


def print_labels(engine: Counter, showdown: dict) -> None:
    """Draw purposes seen by each simulator. A purpose seen by one side only means the label maps disagree (or
    one simulator rolls for something the other decides without a draw, e.g. Showdown's per-turn Quick Claw roll)."""
    print("draw purposes (engine / showdown):")
    for k in sorted(set(engine) | set(showdown), key=lambda k: -(engine.get(k, 0) + showdown.get(k, 0))):
        e, s = engine.get(k, 0), showdown.get(k, 0)
        flag = "" if e and s else "   <-- one side only"
        print(f"  {e:8d} {s:8d}  {k}{flag}")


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
    ap.add_argument("--strict", action="store_true",
                    help="also compare timers and counters: volatile / status / side / slot effect states, weather "
                         "turns, turn number, last move, gen 1 modified stats")
    ap.add_argument("--rng", choices=("quantile", "labeled"), default="quantile",
                    help="quantile: every draw of a case is one fixed value (the original mode); labeled: each draw "
                         "is hash(case, turn, purpose), so crits, misses, rolls and procs are independent")
    ap.add_argument("--observe", action="store_true",
                    help="also compare what each player knows about the opponent (engine observe() vs Showdown's log)")
    ap.add_argument("--policy", choices=POLICIES + ("mix",), default="random",
                    help="how both sides choose (mix: each side draws one of the policies per case)")
    ap.add_argument("--record", default=None, metavar="FILE.json.gz",
                    help="save every matching case as a Node-free trace (teams, choices, per-decision state hashes) "
                         "for tests/test_showdown_traces.py")
    ap.add_argument("--teams-from", default=None, metavar="OUT_JSONL",
                    help="with --replay: take the case's teams from a run's --out file (exact replay of --coverage runs)")
    ap.add_argument("--coverage", type=float, default=None, metavar="P",
                    help="report which pool moves / items / abilities / species were exercised, and with probability "
                         "P build one team member around the least-covered entry (0 = report only)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    global FORMAT, STRICT, RNG_MODE, POLICY, OBSERVE
    FORMAT = args.format
    STRICT = args.strict
    OBSERVE = args.observe
    RNG_MODE = args.rng
    POLICY = args.policy
    global COVERAGE
    rules = Rules(preset=PRESETS[FORMAT])
    dex = Dex.load(rules.gen, rules.chart)
    COVERAGE = Coverage(dex, rules, args.coverage) if args.coverage is not None else None
    bridge = Bridge(Path(args.showdown))
    hpivs = bridge.call(cmd="hpivs", gen=rules.gen)
    stats: Counter = Counter()
    if args.replay is not None:
        teams = None
        if args.teams_from:
            with open(args.teams_from, encoding="utf-8") as f:
                rec = next(json.loads(line) for line in f if json.loads(line).get("id") == args.replay)
            teams = rec["engine_teams"]
        r = run_case(args.replay, args.seed, dex, rules, bridge, hpivs, args.max_turns, stats, verbose=args.verbose,
                     teams=teams)
        print(json.dumps({k: v for k, v in r.items() if k not in ("engine_log", "showdown_log", "teams")}, indent=1))
        if "engine_log" in r:
            print("---- engine log (tail)\n" + "\n".join(r["engine_log"]))
            print("---- showdown log (tail)\n" + "\n".join(r["showdown_log"]))
        bridge.close()
        return
    out = open(args.out, "w") if args.out else None
    traces: list = []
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
            out.write(json.dumps({k: v for k, v in r.items() if k != "trace"}) + "\n")
            out.flush()
        if args.record and "trace" in r:
            traces.append(dict(r["trace"], policies=r["policies"]))
    if args.record:
        import gzip
        with gzip.open(args.record, "wt", encoding="utf-8") as f:
            json.dump(traces, f, separators=(",", ":"))
        print(f"recorded {len(traces)} Showdown-verified traces to {args.record}")
    if RNG_MODE == "labeled":
        print_labels(stats.get("engine_labels", Counter()), bridge.call(cmd="labels"))
        print("outcome coverage of the engine's draws (purpose/range: distinct results seen / possible):")
        for key, seen in sorted(stats.get("engine_outcomes", {}).items()):
            n = int(key.rsplit("/", 1)[1])
            print(f"  {len(seen):5d} / {n:<5d} {key}{'' if len(seen) == n else '   <-- not all seen'}")
    if COVERAGE is not None:
        COVERAGE.report()
        print("  forced sets:", {k.split(":")[1]: v for k, v in stats.items() if k.startswith("coverage_forced:")},
              "rejected:", stats["coverage_rejected"])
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
