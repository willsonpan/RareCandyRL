"""Temperature calibration of the learned opponent model (battle_bot/opp_model.py).

    python scripts/calibrate_opp_model.py --ckpt runs/step4/opp_v2/opp_model.pt --cache data/probe/step3/dataset.npz \\
        --out data/probe/models/opp_v2_cal.pt

Fits one temperature T (probabilities softmax(logits / T)) by minimising log-loss on the held-out agents' decisions
(--fit-groups; neither model ever trained on them), then reports log-loss at T = 1 and at T for every group's test
rows (the stable md5 game split of scripts/train_opp_model.py). The top move, and so top-move accuracy, does not change.
--out: a copy of the checkpoint with info["temperature"] = T; OpponentModel applies it.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def game_split(game: str) -> str:
    """Same as scripts/train_opp_model.py."""
    h = int(hashlib.md5(str(game).encode()).hexdigest()[:8], 16) % 20
    return "test" if h < 2 else "val" if h < 4 else "fit"


def nll(logits: np.ndarray, labels: np.ndarray, t: float) -> float:
    z = logits / t
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-logp[np.arange(len(labels)), labels].mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """(T, log-loss at T): a coarse grid, then a fine one around its best point."""
    grid = np.arange(0.20, 3.01, 0.05)
    best = min(grid, key=lambda t: nll(logits, labels, t))
    fine = np.arange(max(0.05, best - 0.05), best + 0.051, 0.005)
    best = float(min(fine, key=lambda t: nll(logits, labels, t)))
    return best, nll(logits, labels, best)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True, help="dataset .npz written by scripts/train_opp_model.py")
    ap.add_argument("--fit-groups", default="heldout_mediumil,heldout_alakazam")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import torch
    from battle_bot.opp_model import batch_tensors, load_net, save_model, source_group
    z = np.load(os.path.expanduser(a.cache), allow_pickle=False)
    data = {k: z[k] for k in z.files}
    groups = np.array([source_group(s) for s in data["source"]])
    split = np.array([game_split(g) for g in data["game"]])
    held = np.char.startswith(groups.astype(str), "heldout")
    use = np.where(held | (split == "test"))[0]
    net = load_net(a.ckpt)
    logits = []
    with torch.no_grad():
        for s in range(0, len(use), 4096):
            logits.append(net(*batch_tensors(data, use[s:s + 4096], "cpu")).numpy())
    logits = np.concatenate(logits).astype(np.float64)
    labels = data["label"][use]
    g_use = groups[use]
    fit = np.isin(g_use, a.fit_groups.split(","))
    t, loss = fit_temperature(logits[fit], labels[fit])
    print(f"{a.ckpt}: temperature {t:.3f} (fitted on {int(fit.sum())} decisions of {a.fit_groups})\n")
    print(f"{'group (test rows)':22s} {'rows':>7s} {'log-loss T=1':>13s} {'at T':>8s} {'change':>8s} {'top move':>9s}")
    for g in sorted(set(g_use), key=lambda x: (x.startswith("heldout"), x)):
        m = g_use == g
        l1, lt = nll(logits[m], labels[m], 1.0), nll(logits[m], labels[m], t)
        top = float((logits[m].argmax(1) == labels[m]).mean())
        print(f"{g:22s} {int(m.sum()):7d} {l1:13.3f} {lt:8.3f} {lt - l1:+8.3f} {top:9.1%}")
    if a.out:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        info = dict(ck.get("info") or {})
        info.update({"temperature": t, "calibrated_on": a.fit_groups, "source_ckpt": a.ckpt})
        save_model(net, os.path.expanduser(a.out), info)
        print(f"\nsaved {a.out} (temperature {t:.3f})")


if __name__ == "__main__":
    main()