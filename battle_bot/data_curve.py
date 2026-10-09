"""Does the network predict the search better with more labels? Decides whether collecting more is worth it.

    python -m battle_bot.data_curve --data runs/phase1_quick/data/search/it1 --init checkpoints/bc_gen3ou.pt

Trains the same starting network on nested parts of a label folder (``--shares``: 1/8, 1/4, 1/2, all of the training
shards) and validates every one on the *same* held-out games, keeping each run's best epoch (early stopping). Two
reference lines: always predicting the default move the labels were compared with (Greedy's, from ``default_index``),
and the learnable ceiling ``label_noise`` measures (~76% for the sharp search). If the best held-out accuracy climbs
steadily with every doubling, more labels should carry the network past the Greedy line; if it is flat, more labels of
this kind will not.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import data as bc_data
from .clone import train_from_shards
from .features import OBS_DIM
from .model import BattleNet


def default_accuracy(files: list[Path]) -> float:
    """Share of labels equal to the move they were compared with (Greedy's): the accuracy of never leaving it."""
    right = total = 0
    for f in files:
        with np.load(f) as z:
            if "default_index" not in z.files:
                return float("nan")
            right += int((z["action_index"] == z["default_index"]).sum())
            total += len(z["action_index"])
    return right / total if total else float("nan")


def curve(data: str, init: str, shares: list[float], anchors: list[float], epochs: int, lr: float, batch_size: int,
          device: str, seed: int = 0) -> dict[str, Any]:
    train, val = bc_data.split_files(data, val_fraction=0.05, seed=0)      # the same held-out games for every run
    order = list(train)
    random.Random(seed).shuffle(order)                                      # nested parts: 1/8 inside 1/4 inside ...
    rows = []
    for anchor in anchors:
        for share in shares:
            part = sorted(order[: max(1, round(len(order) * share))])
            torch.manual_seed(seed)
            net = BattleNet.load(init, map_location="cpu", action_head=True, greedy_anchor=anchor)
            if net.config["obs_dim"] != OBS_DIM:
                raise SystemExit(f"{init} was trained with another observation layout")
            history: list[dict[str, float]] = []
            print(f"--- anchor {anchor:g}, {share:.0%} of the training shards ({len(part)} files)", flush=True)
            train_from_shards(net, data, epochs=epochs, batch_size=batch_size, lr=lr, device=device,
                              split=(part, val), history=history)
            best = max(history, key=lambda h: h["val_accuracy"])
            rows.append({"anchor": anchor, "share": share, "labels": bc_data.count_decisions(part),
                         "best_val_accuracy": best["val_accuracy"], "best_epoch": best["epoch"],
                         "train_accuracy_at_best": best["train_accuracy"],
                         "final_val_accuracy": history[-1]["val_accuracy"], "history": history})
    return {"rows": rows, "val_labels": bc_data.count_decisions(val), "default_accuracy": default_accuracy(val),
            "epochs": epochs, "lr": lr}


def describe(r: dict[str, Any]) -> str:
    lines = [f"held-out: {r['val_labels']} labels; always the default move (Greedy's) = {r['default_accuracy']:.1%}; "
             f"the label_noise ceiling for the sharp search ~76%",
             f"{'anchor':>6} {'labels':>8} {'best held-out':>14} {'at epoch':>9} {'train acc':>10} {'last epoch':>11}"]
    for x in r["rows"]:
        lines.append(f"{x['anchor']:>6g} {x['labels']:>8} {x['best_val_accuracy']:>13.1%} {x['best_epoch']:>9} "
                     f"{x['train_accuracy_at_best']:>9.1%} {x['final_val_accuracy']:>10.1%}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Held-out accuracy against the amount of search labels")
    p.add_argument("--data", required=True, help="label folder from collect_search (with default_index)")
    p.add_argument("--init", default="checkpoints/bc_gen3ou.pt", help="the network every run starts from")
    p.add_argument("--shares", default="0.125,0.25,0.5,1", help="parts of the training shards, nested")
    p.add_argument("--anchors", default="0,2", help="Greedy anchors to try (model.py greedy_anchor; 0 = none)")
    p.add_argument("--epochs", type=int, default=10, help="per run; the best held-out epoch is kept")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    r = curve(a.data, a.init, [float(s) for s in a.shares.split(",")], [float(x) for x in a.anchors.split(",")],
              a.epochs, a.lr, a.batch_size, a.device, a.seed)
    print(describe(r))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
