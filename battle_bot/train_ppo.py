"""CLI entry: self-play PPO (+ opponent pool).

Run from RareCandyRL root:
  python -m battle_bot.train_ppo --init checkpoints/bc.pt --updates 1000
"""

from __future__ import annotations

import argparse

from engine import Dex, Rules

from battle_bot.features import ActionIndexer
from battle_bot.model import BattleNet
from battle_bot.pool import OpponentPool
from battle_bot.ppo import PPOConfig, PPOTrainer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PPO self-play for the battle bot")
    p.add_argument("--init", type=str, default="checkpoints/bc.pt",
                   help="BC (or prior) checkpoint to start from")
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--games-per-update", type=int, default=64)
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints/ppo")
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument("--current-prob", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args(argv)


def make_rules_sampler(seed: int = 0):
    """Return a callable that samples training rules each game.

    Pseudo:
      rng = random.Random(seed)
      def sample():
          return Rules.sample(rng)   # or mix with Rules(preset="gen3_ou")
      return sample
    """
    raise NotImplementedError("make_rules_sampler")


def main(argv: list[str] | None = None) -> None:
    """Load BC net, build pool + PPOTrainer, run ``train``.

    Pseudo:
      args = parse_args(argv)
      dex = Dex.load()
      indexer = ActionIndexer(dex)
      net = BattleNet.load(args.init)
      pool = OpponentPool(max_size=args.pool_size, current_prob=args.current_prob)
      cfg = PPOConfig(n_games_per_update=args.games_per_update)
      trainer = PPOTrainer(net, dex, indexer, pool, cfg)
      trainer.train(args.updates, make_rules_sampler(args.seed),
                    checkpoint_every=args.checkpoint_every,
                    checkpoint_dir=args.checkpoint_dir)
    """
    raise NotImplementedError("train_ppo.main")


if __name__ == "__main__":
    main()
