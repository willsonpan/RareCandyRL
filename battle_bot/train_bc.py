"""Command line: behaviour cloning from the Greedy bot (step 4).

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
    """Build the indexer and a fresh net, run the cloning pipeline, save the checkpoint.

    Pseudo-code:
        args = parse_args(argv)
        torch.manual_seed(args.seed)
        dex = Dex.load()                                         # gen 3 pool; other pools: Dex.load(gen, chart)
        indexer = ActionIndexer(dex)
        net = BattleNet(obs_dim=OBS_DIM, rules_dim=Rules.vector_size(), n_actions=indexer.n_actions,
                        belief_dim=indexer.n_actions)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        run_bc_pipeline(dex, indexer, net, n_games=args.games, epochs=args.epochs, out_path=args.out)

    Names:
        uses      parse_args, Dex.load, ActionIndexer, BattleNet, features.OBS_DIM, Rules.vector_size,
                  clone.run_bc_pipeline
    """
    raise NotImplementedError("train_bc.main")


if __name__ == "__main__":
    main()
