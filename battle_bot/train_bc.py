"""Command line for step 4 (behaviour cloning).

    python -m battle_bot.train_bc --data data/bc/gen3ou --epochs 5 --out checkpoints/bc_gen3ou.pt
    python -m battle_bot.train_bc --data data/bc/random --epochs 5 --out checkpoints/bc_random.pt
    python -m battle_bot.train_bc --games 200 --epochs 3 --out checkpoints/bc_small.pt     # no data folder: play games in memory
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from engine import Dex, Rules

from battle_bot.clone import run_bc_pipeline
from battle_bot.data import read_meta
from battle_bot.features import OBS_DIM, ActionIndexer
from battle_bot.model import BattleNet


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Behaviour-clone the greedy battle bot")
    p.add_argument("--data", type=str, default=None,
                   help="folder of shards from `python -m battle_bot.collect_bc` (instead of playing games)")
    p.add_argument("--games", type=int, default=50_000, help="games to play in memory when --data is not given")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--latent-dim", type=int, default=256, help="width of the network's shared layers")
    p.add_argument("--belief-weight", type=float, default=0.0,
                   help="weight of the auxiliary 'predict the opponent's action' loss (0 = no belief head)")
    p.add_argument("--value-weight", type=float, default=0.5,
                   help="weight of the value-head loss (game outcome); gives PPO a trained critic to start from")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader worker processes reading the shards (2-4 helps on a GPU)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--action-head", action="store_true",
                   help="add the per-action scorer (starts as a no-op, so --init from a plain clone keeps its play)")
    p.add_argument("--init", type=str, default=None,
                   help="start from this checkpoint instead of a fresh net (e.g. the clone, to train on search labels)")
    p.add_argument("--greedy-anchor", type=float, default=None,
                   help="add this x Greedy's ranking to the policy's move scores (model.py), so the net starts from "
                        "Greedy and learns where to leave it; with --init it overrides the checkpoint's own anchor "
                        "(default: keep it). --epochs 0 just re-saves the --init checkpoint with the new anchor")
    p.add_argument("--out", type=str, default="checkpoints/bc.pt")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def _bag_item_kinds(data_dir: str | None) -> int | None:
    """The action layout the data was collected with (from its meta.json); checks the feature layout too."""
    if not data_dir:
        return None
    meta = read_meta(data_dir)
    if meta.get("obs_dim") != OBS_DIM:
        raise SystemExit(f"{data_dir} was collected with obs_dim {meta.get('obs_dim')}, but features.py now gives "
                         f"{OBS_DIM}; collect the data again")
    if meta.get("rules_dim") not in (None, Rules.vector_size()):
        raise SystemExit(f"{data_dir} was collected with a different rules vector; collect the data again")
    return meta.get("bag_item_kinds")


def main(argv: list[str] | None = None) -> None:
    """Build the indexer and a fresh net with the data's layout, then run cloning."""
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dex = Dex.load()
    indexer = ActionIndexer(dex, max_bag_item_kinds=_bag_item_kinds(args.data))
    if args.init:
        overrides = {"action_head": True} if args.action_head else {}
        if args.greedy_anchor is not None:
            overrides["greedy_anchor"] = args.greedy_anchor
        net = BattleNet.load(args.init, map_location="cpu", **overrides)
        if net.config["obs_dim"] != OBS_DIM or net.config["n_actions"] != indexer.n_actions:
            raise SystemExit(f"{args.init} has obs_dim {net.config['obs_dim']} / {net.config['n_actions']} actions, "
                             f"the data needs {OBS_DIM} / {indexer.n_actions}: clone again with the current features")
    else:
        net = BattleNet(OBS_DIM, Rules.vector_size(), indexer.n_actions, latent_dim=args.latent_dim,
                        belief_dim=indexer.n_actions if args.belief_weight > 0 else None,
                        action_head=args.action_head, greedy_anchor=args.greedy_anchor or 0.0)
    print(f"training on {args.data or f'{args.games} in-memory games'}: {indexer.n_actions} actions, "
          f"{sum(p.numel() for p in net.parameters()):,} parameters, Greedy anchor {net.greedy_anchor:g}, "
          f"device {args.device}", flush=True)
    
    run_bc_pipeline(dex, indexer, net, n_games=args.games, epochs=args.epochs, out_path=args.out,
                    data_dir=args.data, batch_size=args.batch_size, lr=args.lr, belief_weight=args.belief_weight,
                    device=args.device, num_workers=args.num_workers, value_weight=args.value_weight)
    print(f"saved {args.out}", flush=True)

if __name__ == "__main__":
    main()