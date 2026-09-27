"""CLI entry: behavior cloning.

Run from RareCandyRL root:
  python -m battle_bot.train_bc --games 50000 --out checkpoints/bc.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from engine import Dex

from battle_bot.clone import run_bc_pipeline
from battle_bot.features import ActionIndexer
from battle_bot.model import BattleNet


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Behavior-clone the greedy battle bot")
    p.add_argument("--games", type=int, default=50_000, help="greedy self-play games to log")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", type=str, default="checkpoints/bc.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build indexer + net, run BC pipeline, save checkpoint.

    Pseudo:
      args = parse_args(argv)
      dex = Dex.load()
      indexer = ActionIndexer(dex)
      net = BattleNet(obs_dim=..., rules_dim=..., n_actions=indexer.n_actions)
      Path(args.out).parent.mkdir(parents=True, exist_ok=True)
      run_bc_pipeline(dex, indexer, net, n_games=args.games, epochs=args.epochs,
                      out_path=args.out)
    """
    raise NotImplementedError("train_bc.main")


if __name__ == "__main__":
    main()
