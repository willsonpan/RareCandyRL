#!/usr/bin/env python3
"""Native-RNG distribution parity: the engine's real BattleRNG against Showdown's own PRNG.

The differential harness pins every draw, so it proves that each draw maps to the same outcome in both
simulators; it cannot see whether the engine draws outcomes with Showdown's *probabilities* (a 2-5 hit weighting, a
sleep length range, a crit or effect chance, a speed-tie coin). Here short scripted scenarios (one Pokemon each,
one move each, so every choice is the default one) are played N times in each simulator with its own RNG, and the
histograms of the end state (HP, status, Attack stage of both sides, winner) are compared with a two-sample
chi-square test.

    python3 tests/showdown_differential/mc.py                 # every scenario, N = 10,000 per simulator
    python3 tests/showdown_differential/mc.py -n 20000 -k sleep
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from engine import Battle, Dex, PokemonSet, Rules  # noqa: E402
from run import Bridge, to_showdown_set  # noqa: E402

FULL = {s: 252 for s in ("hp", "atk", "def", "spa", "spd", "spe")}


def mon(species, move, gen, nature="hardy", item=None, ability=None):
    evs = {"hp": 252, "atk": 252, "def": 4, "spa": 0, "spd": 0, "spe": 0} if gen == 3 else dict(FULL)
    return PokemonSet(species=species, moves=[move], item=item, nature=nature, evs=evs,
                      ability=ability or "", gender="M")


# name: (format, preset, p1, p2, turns, what it exercises)
SCENARIOS = {
    "gen3_earthquake": ("gen3ou", "gen3_ou", ("swampert", "earthquake"), ("snorlax", "curse"), 1,
                        "16 damage rolls, 1/16 crit"),
    "gen3_thunder": ("gen3ou", "gen3_ou", ("zapdos", "thunder"), ("snorlax", "curse"), 1,
                     "70% accuracy, 30% paralysis, crit, rolls"),
    "gen3_rockblast": ("gen3ou", "gen3_ou", ("armaldo", "rockblast"), ("snorlax", "curse"), 1,
                       "2-5 hits weighted 3/8 3/8 1/8 1/8, 80% accuracy"),
    "gen3_sleep": ("gen3ou", "gen3_ou", ("breloom", "spore"), ("snorlax", "curse"), 6,
                   "sleep lengths (2-5 turns, waking turn included)"),
    "gen3_paralysis": ("gen3ou", "gen3_ou", ("jolteon", "thunderwave"), ("snorlax", "curse"), 6,
                       "25% full paralysis"),
    "gen3_speedtie": ("gen3ou", "gen3_ou", ("gengar", "shadowball"), ("gengar", "shadowball"), 1,
                      "speed tie coin, crit, rolls"),
    "gen3_icebeam": ("gen3ou", "gen3_ou", ("lapras", "icebeam"), ("snorlax", "curse"), 2,
                     "10% freeze, 20% thaw per attempt"),
    "gen2_bodyslam": ("gen2ou", "gen2_ou", ("snorlax", "bodyslam"), ("snorlax", "curse"), 3,
                      "gen 2 crit, 217-255 roll, 76/256 paralysis, 63/256 full paralysis"),
    "gen2_sleep": ("gen2ou", "gen2_ou", ("jynx", "lovelykiss"), ("snorlax", "curse"), 8,
                   "gen 2 accuracy out of 256, sleep 1-6 turns"),
    "gen2_icebeam": ("gen2ou", "gen2_ou", ("jynx", "icebeam"), ("snorlax", "curse"), 2,
                     "gen 2 freeze 25/256 chance, 25/256 end-of-turn thaw"),
    "gen1_bodyslam": ("gen1ou", "gen1_ou", ("tauros", "bodyslam"), ("chansey", "softboiled"), 3,
                      "gen 1 Speed-based crit, 1/256 miss, paralysis"),
    "gen1_sleep": ("gen1ou", "gen1_ou", ("exeggutor", "sleeppowder"), ("starmie", "recover"), 8,
                   "gen 1 sleep 1-7 turns, 75% accuracy"),
}


def engine_counts(scn, n: int) -> Counter:
    fmt, preset, a, b, turns, _ = scn
    rules = Rules(preset=preset)
    dex = Dex.load(rules.gen, rules.chart)
    t0, t1 = [mon(*a, gen=rules.gen)], [mon(*b, gen=rules.gen)]
    counts: Counter = Counter()
    for i in range(n):
        bt = Battle(dex, t0, t1, seed=1_000_000 + i, rules=rules, log=False)
        bt.start()
        for _ in range(turns):
            if bt.ended:
                break
            choices = {}
            for s in (0, 1):
                req = bt.request(s)
                if req.kind not in ("wait", "end"):
                    choices[s] = req.actions[0]
            bt.step(choices)
        key = [[p.hp, "fnt" if p.fainted else (p.status or ""), p.boosts["atk"], p.moves[0].pp]
               for p in (bt.sides[0].team[0], bt.sides[1].team[0])]
        key.append("" if bt.winner is None else bt.sides[bt.winner].name)
        counts[json.dumps(key, separators=(",", ":"))] += 1
    return counts


def showdown_counts(scn, n: int, bridge: Bridge) -> Counter:
    fmt, preset, a, b, turns, _ = scn
    rules = Rules(preset=preset)
    dex = Dex.load(rules.gen, rules.chart)
    s0 = [to_showdown_set(dex, mon(*a, gen=rules.gen), rules)]
    s1 = [to_showdown_set(dex, mon(*b, gen=rules.gen), rules)]
    raw = bridge.call(cmd="mc", format=fmt, p1=s0, p2=s1, turns=turns, n=n)
    return Counter({json.dumps(json.loads(k), separators=(",", ":")): v for k, v in raw.items()})


def chi2_two_sample(c1: Counter, c2: Counter, min_expected: float = 5.0):
    """Two-sample chi-square on the outcome histograms; bins with a small expected count are pooled.
    Returns (statistic, degrees of freedom, p value via Wilson-Hilferty, largest absolute share difference)."""
    n1, n2 = sum(c1.values()), sum(c2.values())
    keys = sorted(set(c1) | set(c2), key=lambda k: -(c1[k] + c2[k]))
    rows, pool = [], [0, 0]
    for k in keys:
        tot = c1[k] + c2[k]
        if tot * min(n1, n2) / (n1 + n2) < min_expected:
            pool[0] += c1[k]
            pool[1] += c2[k]
        else:
            rows.append((c1[k], c2[k]))
    if sum(pool):
        rows.append(tuple(pool))
    x2 = 0.0
    for o1, o2 in rows:
        tot = o1 + o2
        for o, n in ((o1, n1), (o2, n2)):
            e = tot * n / (n1 + n2)
            x2 += (o - e) ** 2 / e
    df = max(1, len(rows) - 1)
    z = ((x2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    maxdiff = max(abs(c1[k] / n1 - c2[k] / n2) for k in keys)
    return x2, df, p, maxdiff


def main(argv=None):
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=10_000)
    ap.add_argument("-k", default="", help="only scenarios whose name contains this")
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--showdown", default=os.environ.get("SHOWDOWN_DIR", str(HERE / "pokemon-showdown")))
    args = ap.parse_args(argv)
    bridge = Bridge(Path(args.showdown))
    failed = 0
    for name, scn in SCENARIOS.items():
        if args.k not in name:
            continue
        t = time.time()
        e, s = engine_counts(scn, args.n), showdown_counts(scn, args.n, bridge)
        x2, df, p, md = chi2_two_sample(e, s)
        bad = p < args.alpha
        failed += bad
        print(f"{'FAIL' if bad else 'ok  '} {name:18s} p={p:.4f} chi2={x2:8.1f} df={df:3d} max|diff|={md * 100:4.1f}pt "
              f"outcomes={len(set(e) | set(s)):4d} ({time.time() - t:.0f}s)  {scn[5]}")
        if bad:
            for k in sorted(set(e) | set(s), key=lambda k: -abs(e[k] - s[k]))[:6]:
                print(f"       {k}: engine {e[k]}  showdown {s[k]}")
    bridge.close()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
