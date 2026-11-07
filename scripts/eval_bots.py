"""Play bot vs bot and print win rates — the first baseline numbers for the battle policy.

Usage (from the RareCandyRL folder):

    python scripts/eval_bots.py                                  # every pair, 100 games each, gen3_ou
    python scripts/eval_bots.py --bots random greedy -n 300
    python scripts/eval_bots.py --bots maxdamage greedy -n 3000 --random-rules
    python scripts/eval_bots.py --json results.json

Each game seeds both bots and the battle; sides are swapped every other game so
turn-order / lead advantages cancel. Bots only ever see ``observe(battle, side)``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import Battle, Dex, Rules, observe  # noqa: E402
from engine.team import TeamValidationError  # noqa: E402
from web.bots import BOTS  # noqa: E402

MAX_TURNS = 3000
_DEX: dict[tuple[int, str], Dex] = {}


def _dex(rules: Rules) -> Dex:
    key = (rules.gen, rules.chart)
    if key not in _DEX:
        _DEX[key] = Dex.load(*key)
    return _DEX[key]


def play(bot_a, bot_b, dex: Dex, rules: Rules, seed: int) -> tuple[int | None, int]:
    """Return (winner side or None for a tie, number of decision steps)."""
    bots = (bot_a, bot_b)
    teams = (bot_a.team(dex, rules), bot_b.team(dex, rules))
    b = Battle(dex, teams[0], teams[1], seed=seed, rules=rules, names=(bot_a.name, bot_b.name))
    b.start()
    steps = 0
    while not b.ended and steps < MAX_TURNS:
        choices = {}
        for side in (0, 1):
            req = b.request(side)
            if req.kind not in ("wait", "end"):
                choices[side] = bots[side].choose(observe(b, side), req)
        b.step(choices)
        steps += 1
    return b.winner, steps


def evaluate(bot_ids: list[str], n: int, rules: Rules | None = None, seed: int = 0,
             *, random_rules: bool = False) -> list[dict]:
    results = []
    for id_a, id_b in itertools.combinations(bot_ids, 2):
        wins = {id_a: 0, id_b: 0}
        ties = 0
        total_steps = 0
        gens = {1: 0, 2: 0, 3: 0}
        t0 = time.time()
        g = 0
        attempts = 0
        while g < n and attempts < n * 8:
            attempts += 1
            game_seed = seed * 100_000 + attempts
            if random_rules:
                match_rules = Rules.sample(random.Random(game_seed))
            else:
                match_rules = rules if rules is not None else Rules()
            try:
                dex = _dex(match_rules)
                first, second = (id_a, id_b) if g % 2 == 0 else (id_b, id_a)
                bot0 = BOTS[first](seed=game_seed)
                bot1 = BOTS[second](seed=game_seed + 1)
                winner, steps = play(bot0, bot1, dex, match_rules, game_seed)
            except (TeamValidationError, ValueError, KeyError):
                continue
            gens[match_rules.gen] = gens.get(match_rules.gen, 0) + 1
            total_steps += steps
            g += 1
            if winner is None:
                ties += 1
            else:
                wins[first if winner == 0 else second] += 1
        elapsed = time.time() - t0
        results.append({
            "a": id_a, "b": id_b, "games": g, "wins_a": wins[id_a], "wins_b": wins[id_b], "ties": ties,
            "winrate_a": wins[id_a] / g if g else 0.0, "avg_steps": total_steps / g if g else 0.0,
            "seconds": round(elapsed, 1), "gens": gens, "random_rules": random_rules,
        })
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    available = [k for k, v in BOTS.items() if getattr(v, "available", True)]
    ap.add_argument("--bots", nargs="+", default=available, choices=available, help="bots to pit against each other (all pairs)")
    ap.add_argument("-n", "--games", type=int, default=100, help="games per pair")
    ap.add_argument("--preset", default="gen3_ou", help="rules preset")
    ap.add_argument("--rules", default=None, help="JSON dict of rule overrides, e.g. '{\"team_preview\": true}'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-rules", action="store_true",
                    help="sample a new valid ruleset for every game (rule-conditioned eval)")
    ap.add_argument("--json", default=None, help="also write results to this file")
    args = ap.parse_args(argv)
    if len(args.bots) < 2:
        ap.error("need at least two bots")
    rules = None if args.random_rules else Rules(values=json.loads(args.rules) if args.rules else None, preset=args.preset)
    label = "random rules / game" if args.random_rules else rules.summary()
    print(f"{label}  |  {args.games} games per pair, seed {args.seed}\n")
    results = evaluate(args.bots, args.games, rules, seed=args.seed, random_rules=args.random_rules)
    print(f"{'A':<12}{'B':<12}{'A wins':>8}{'B wins':>8}{'ties':>6}{'A win%':>9}{'steps':>8}{'sec':>7}")
    for r in results:
        print(f"{r['a']:<12}{r['b']:<12}{r['wins_a']:>8}{r['wins_b']:>8}{r['ties']:>6}{100 * r['winrate_a']:>8.1f}%"
              f"{r['avg_steps']:>8.0f}{r['seconds']:>7}")
        if r.get("gens"):
            g = r["gens"]
            print(f"  pools: gen1 {g.get(1, 0)}  gen2 {g.get(2, 0)}  gen3 {g.get(3, 0)}")
    if args.json:
        payload = {"random_rules": args.random_rules, "results": results}
        if rules is not None:
            payload["rules"] = rules.to_dict()
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
