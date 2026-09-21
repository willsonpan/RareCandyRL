"""Measure team builders: the first baseline numbers for the team / set model (B).

Both sides play with the same battle policy, so the only difference between them
is who built the team. Sides are swapped every other game.

Usage (from the RareCandyRL folder):

    python scripts/eval_selectors.py                                   # heuristic vs random, gen3_ou
    python scripts/eval_selectors.py -n 400 --random-rules
    python scripts/eval_selectors.py --a heuristic --b random --bot maxdamage
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import Battle, Rules, observe  # noqa: E402
from engine.team import TeamValidationError  # noqa: E402
from eval_bots import MAX_TURNS, _dex  # noqa: E402
from web.bots import BOTS  # noqa: E402
from web.models import SELECTORS  # noqa: E402


def play(dex, rules, teams, bot_id: str, seed: int) -> int | None:
    bots = [BOTS[bot_id](seed=seed), BOTS[bot_id](seed=seed + 1)]
    b = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    b.start()
    steps = 0
    while not b.ended and steps < MAX_TURNS:
        choices = {}
        for side in (0, 1):
            req = b.request(side)
            if req.kind not in ("wait", "end"):
                bots[side].dex, bots[side].rules = dex, rules     # team() is not used here
                choices[side] = bots[side].choose(observe(b, side), req)
        b.step(choices)
        steps += 1
    return b.winner


def evaluate(a_id: str, b_id: str, n: int, bot_id: str, preset: str, random_rules: bool, seed: int) -> dict:
    wins = {a_id: 0, b_id: 0}
    ties = 0
    g = attempts = 0
    t0 = time.time()
    while g < n and attempts < n * 8:
        attempts += 1
        gs = seed * 100_000 + attempts
        rules = Rules.sample(random.Random(gs)) if random_rules else Rules(preset=preset)
        try:
            dex = _dex(rules)
            first, second = (a_id, b_id) if g % 2 == 0 else (b_id, a_id)
            teams = [SELECTORS[first]().build(dex, rules, random.Random(gs)),
                     SELECTORS[second]().build(dex, rules, random.Random(gs + 7))]
            winner = play(dex, rules, teams, bot_id, gs)
        except (TeamValidationError, ValueError, KeyError):
            continue
        g += 1
        if winner is None:
            ties += 1
        else:
            wins[first if winner == 0 else second] += 1
    return {"a": a_id, "b": b_id, "bot": bot_id, "games": g, "wins_a": wins[a_id], "wins_b": wins[b_id],
            "ties": ties, "winrate_a": wins[a_id] / g if g else 0.0, "seconds": round(time.time() - t0, 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    available = [k for k, v in SELECTORS.items() if getattr(v, "available", True)]
    ap.add_argument("--a", default="heuristic", choices=available)
    ap.add_argument("--b", default="random", choices=available)
    ap.add_argument("--bot", default="greedy", choices=[k for k, v in BOTS.items() if getattr(v, "available", True)],
                    help="battle policy both sides play with")
    ap.add_argument("-n", "--games", type=int, default=200)
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--random-rules", action="store_true", help="sample a new valid ruleset for every game")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    label = "random rules / game" if args.random_rules else Rules(preset=args.preset).summary()
    print(f"{label}  |  both sides play {args.bot}  |  {args.games} games, seed {args.seed}\n")
    r = evaluate(args.a, args.b, args.games, args.bot, args.preset, args.random_rules, args.seed)
    print(f"{'builder A':<12}{'builder B':<12}{'A wins':>8}{'B wins':>8}{'ties':>6}{'A win%':>9}{'sec':>7}")
    print(f"{r['a']:<12}{r['b']:<12}{r['wins_a']:>8}{r['wins_b']:>8}{r['ties']:>6}{100 * r['winrate_a']:>8.1f}%{r['seconds']:>7}")
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
