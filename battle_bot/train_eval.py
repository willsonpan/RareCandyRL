"""CLI entry: evaluate a checkpoint vs greedy (fixed + random rules).

Run from RareCandyRL root:
  python -m battle_bot.train_eval --checkpoint checkpoints/ppo/latest.pt -n 500
"""

from __future__ import annotations

import argparse
import json

from engine import Dex

from battle_bot.agent import LearnedBot
from battle_bot.eval import evaluate_random_rules, evaluate_vs_greedy


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate learned battle bot")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("-n", type=int, default=500, help="games per evaluation setting")
    p.add_argument("--preset", type=str, default="gen3_ou")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load ``LearnedBot``, print win rates vs greedy.

    Pseudo:
      args = parse_args(argv)
      dex = Dex.load()
      bot = LearnedBot(args.checkpoint, seed=args.seed, deterministic=True)
      fixed = evaluate_vs_greedy(dex, bot, n_games=args.n, preset=args.preset)
      rand = evaluate_random_rules(dex, bot, n_games=args.n)
      print(json.dumps({"fixed": fixed, "random_rules": rand}, indent=2))
    """
    raise NotImplementedError("train_eval.main")


if __name__ == "__main__":
    main()
