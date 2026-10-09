"""Command line: win rates of a checkpoint against the heuristic bots (works as soon as a checkpoint exists).

    python -m battle_bot.compare --checkpoint checkpoints/bc_gen3ou.pt
    python -m battle_bot.compare --checkpoint checkpoints/bc_random.pt --rules random -n 300
    python -m battle_bot.compare --checkpoint a.pt --vs-checkpoint b.pt          # two nets head to head

Sides swap every game and every game has its own fixed seeds (teams, tie-breaks), so different checkpoints meet the same
games and the result does not depend on --workers.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

from battle_bot.eval import evaluate_parallel

OPPONENTS = ("greedy", "maxdamage", "random")        # bot specs of battle_bot.eval.evaluate_parallel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Win rates of a battle_bot checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--opponents", nargs="+", default=list(OPPONENTS), choices=list(OPPONENTS))
    p.add_argument("--vs-checkpoint", default=None, help="also play against this checkpoint")
    p.add_argument("--rules", default="gen3_ou", help="a preset name, or 'random' for a sampled rule set per game")
    p.add_argument("-n", "--games", type=int, default=500, help="games per opponent")
    p.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)),
                   help="game-playing processes (results do not depend on this number)")
    p.add_argument("--sample", action="store_true", help="sample actions instead of always the most likely one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None, help="also write the results to this file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    opponents = {name: name for name in args.opponents}
    if args.vs_checkpoint:
        opponents[f"ckpt:{args.vs_checkpoint}"] = f"ckpt:{args.vs_checkpoint}"
    results = {}
    for name, spec in opponents.items():
        r = evaluate_parallel(f"ckpt:{args.checkpoint}", spec, args.games, rules=args.rules, workers=args.workers,
                              seed=args.seed, sample=args.sample)
        results[name] = r
        print(f"{args.rules:10s} vs {name:12s}: {r['win_rate']:6.1%} +- {r['ci95']:.1%}   "
              f"({r['wins']}-{r['losses']}-{r['draws']})  {r['seconds']:.0f}s", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "rules": args.rules, "results": results}, f, indent=2)
    return results


if __name__ == "__main__":
    main()
