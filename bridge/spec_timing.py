"""Seconds per decision of search specs, on the sweep's Gen 3 OU positions (no façade, no Metamon).

    python -m bridge.spec_timing search:sharp:checkpoints/vq100k.pt "search:sharp@rollouts=16:checkpoints/vq100k.pt"

Our bot plays seat p2 against Greedy for the first turns of a few sweep pairs (k = 0). Each spec is warmed up once
(model loading) before timing. Also prints the parsed search config, to confirm the overrides took effect.
"""
from __future__ import annotations

import argparse
import time


def time_spec(spec: str, pairs: int = 3, turns: int = 15) -> tuple[float, int]:
    from battle_bot.h2h import make_bot
    from bridge.rule_sweep import RuleSweep
    sweep = RuleSweep("0")
    seconds, decisions = 0.0, 0
    for p in range(pairs):
        battle, _ = sweep.build(p, 0, battle_seed=7_799_000 + p, max_turns=1000)
        bot = make_bot(spec, battle.dex, battle.rules, 1)
        greedy = make_bot("greedy", battle.dex, battle.rules, 2)
        if p == 0:
            bot(battle, 1, 0)                         # warm-up: loads the value network
        for step in range(2 * turns):
            if battle.ended:
                break
            choices = {}
            g = greedy(battle, 0, step)
            if g is not None:
                choices[0] = g
            start = time.perf_counter()
            a = bot(battle, 1, step)
            if a is not None:
                seconds += time.perf_counter() - start
                decisions += 1
                choices[1] = a
            battle.step(choices)
    return seconds / max(1, decisions), decisions


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="+", help="h2h bot specs, e.g. search:sharp@temperature=0.5:checkpoints/vq100k.pt")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--turns", type=int, default=15)
    args = ap.parse_args(argv)
    from battle_bot.search import config_from_spec
    for spec in args.specs:
        print(spec)
        if spec.startswith("search:"):
            print(f"    {config_from_spec(spec[len('search:'):])}")
        mean, n = time_spec(spec, args.pairs, args.turns)
        print(f"    {mean:.2f} s per decision over {n} decisions")


if __name__ == "__main__":
    main()