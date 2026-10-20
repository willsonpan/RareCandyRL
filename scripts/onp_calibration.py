"""Is an on-policy gain in how V ranks positions, or only in its calibration?

For each checkpoint: log loss on the results of held-out on-policy games, raw and after a 2-parameter recalibration
(sigmoid(a * logit + b)) cross-fitted on those held-out games themselves: fitted on one half of the games and scored on
the other, both ways, so no network is recalibrated on games it trained on. Rescaling and shifting V leaves the search's
choices alone, so the recalibrated loss is the part that can change play. Differences from the first checkpoint are
paired over the same positions, with bootstrap 95% intervals over games.

A candidate is worth a gate only if its recalibrated difference from the reference is below zero with the whole
interval below zero.

    python scripts/onp_calibration.py --onpolicy data/rl/onp_r1_enc checkpoints/vq100k.pt checkpoints/vq_td_n4.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from battle_bot import rl_dataset
from battle_bot.train_vq import predict, recal_row_losses, row_log_loss


def paired_diff(diff: np.ndarray, gi: np.ndarray, n_games: int, boots: np.ndarray) -> tuple[float, float, float]:
    """Mean of a per-row difference over decided rows, and a bootstrap 95% interval resampling whole games."""
    ok = np.isfinite(diff)
    sums = np.bincount(gi[ok], weights=diff[ok], minlength=n_games)
    counts = np.bincount(gi[ok], minlength=n_games).astype(np.float64)
    mean = float(sums.sum() / max(1.0, counts.sum()))
    bs = sums[boots].sum(1) / np.maximum(counts[boots].sum(1), 1.0)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return mean, float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser(description="Raw vs recalibrated on-policy log loss of V checkpoints (the first is the "
                                            "reference)")
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--onpolicy", required=True, help="encoded on-policy folder (rl_dataset.py --sides player)")
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    import torch

    from battle_bot.vq_net import VQNet
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    _, val_files = rl_dataset.split_files(a.onpolicy, a.val_every)
    val = rl_dataset.load(val_files)
    z, game = val["z"].astype(np.float64), val["game"].astype(np.int64)
    decided = z != 0
    games, gi = np.unique(game, return_inverse=True)
    gi = gi.reshape(-1)
    boots = np.random.default_rng(0).integers(0, len(games), (a.boot, len(games)))
    print(f"{len(z)} held-out on-policy positions of {len(games)} games; the player won {np.mean(z[decided] > 0):.1%} "
          f"of the decided positions; differences vs {a.checkpoints[0]}, 95% intervals over games")
    print(f"{'checkpoint':<30} {'raw':>7} {'recal':>7} {'mean p':>7}   {'raw diff':>26}   {'recal diff':>26}")
    ref = None
    for ck in a.checkpoints:
        net = VQNet.load(ck).to(device)
        logit = predict(net, val, device)[0]
        raw, rec = row_log_loss(logit, z), recal_row_losses(logit, z, game)
        mean_p = float(np.mean(1.0 / (1.0 + np.exp(-logit[decided]))))
        if ref is None:
            ref, d_raw, d_rec = (raw, rec), "reference", "reference"
        else:
            d_raw = "{:+.4f} [{:+.4f}, {:+.4f}]".format(*paired_diff(raw - ref[0], gi, len(games), boots))
            d_rec = "{:+.4f} [{:+.4f}, {:+.4f}]".format(*paired_diff(rec - ref[1], gi, len(games), boots))
        print(f"{ck:<30} {np.nanmean(raw):>7.4f} {np.nanmean(rec):>7.4f} {mean_p:>7.1%}   {d_raw:>26}   {d_rec:>26}")


if __name__ == "__main__":
    main()