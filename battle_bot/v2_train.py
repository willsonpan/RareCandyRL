"""Phase 2, steps 2B.2-2B.3: V2 = the value network (vq_net.VQNet), fine-tuned on game outcomes.

V2 starts from the trained V100k network and learns the outcome of the games our bot plays, from the L7 decision logs
(scripts/l7_join.py). The inputs are the same as the V network's: the encoded state (``num``, ``ids``, ``glob``). ``glob``
already holds the rule vector (state_features.py), so V2 sees the rules of each game. The head is a logit, so the
search's value tanh(logit / 2) = 2 * sigmoid(logit) - 1 is the win probability, as for V100k.

Labels are game outcomes (1 win, 0 loss, 0.5 tie), trained with binary cross-entropy. Splits are by game, never by decision.
Two held-out sets are reported: the validation games (split off the training data) and, optionally, an independent test
file (for example, games the training never saw). For each, V2 is compared with V100k and with a constant baseline.

    python -m battle_bot.v2_train --data runs/phase2/train.npz --test runs/bench/l7/p2v2_adaptive_kall.npz \\
        --init checkpoints/vq100k.pt --out runs/phase2/v2.pt
    python -m battle_bot.v2_train ... --train head      # train the trunk and V head only (the encoder stays V100k's)

The checkpoint is a VQNet checkpoint: ``search`` uses it through the same ``vq_path`` as V100k (e.g. ``:runs/phase2/v2.pt``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .value2 import game_ids, gain_ci, log_loss, metrics, split_games
from .vq_net import VQNet

INPUT_KEYS = ("num", "ids", "glob")


def load_arrays(path: str | Path) -> dict:
    """The joined L7 arrays (scripts/l7_join.py --out), as numpy arrays."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def batch_inputs(arr: dict, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The network's three inputs for the rows ``idx``, converted to torch here (memory stays at the stored dtype)."""
    num = torch.from_numpy(np.asarray(arr["num"][idx], dtype=np.float32))
    ids = torch.from_numpy(np.asarray(arr["ids"][idx], dtype=np.int64))
    glob = torch.from_numpy(np.asarray(arr["glob"][idx], dtype=np.float32))
    return num, ids, glob


def logits(net: VQNet, arr: dict, idx: np.ndarray, batch: int = 2048) -> np.ndarray:
    """The V head's logits of the rows ``idx`` (eval mode, no gradients)."""
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            v, _ = net(*batch_inputs(arr, idx[i:i + batch]))
            out.append(v.numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_part_params(net: VQNet, part: str) -> list:
    """The parameters that training changes: all of them, or only the trunk and the V head (``head``)."""
    if part == "all":
        return list(net.parameters())
    if part == "head":
        for p in net.parameters():
            p.requires_grad_(False)
        params = list(net.trunk.parameters()) + list(net.v_head.parameters())
        for p in params:
            p.requires_grad_(True)
        return params
    raise ValueError(f"train part {part!r}: choose all or head")


def train(net: VQNet, arr: dict, tr: np.ndarray, va: np.ndarray, *, epochs: int = 10, lr: float = 1e-4,
          batch: int = 256, weight_decay: float = 1e-5, part: str = "all", seed: int = 0,
          patience: int = 3) -> dict:
    """Train V2 on the rows ``tr`` with BCE; keep the epoch with the best validation loss on ``va`` (early stopping)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = torch.from_numpy(np.asarray(arr["outcome"], dtype=np.float32))
    params = train_part_params(net, part)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def val_loss() -> float:
        return float(loss_fn(torch.from_numpy(logits(net, arr, va)), y[torch.from_numpy(va)]))

    history = [val_loss()]                                     # epoch 0: V100k as it is
    best, bad = history[0], 0
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    for _ in range(epochs):
        net.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), batch):
            sel = np.sort(order[i:i + batch])
            v, _ = net(*batch_inputs(arr, sel))
            loss = loss_fn(v, y[torch.from_numpy(sel)])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = val_loss()
        history.append(val)
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(True)
    return {"val_logloss": history, "best_val_logloss": best, "epochs_run": len(history) - 1}


def calibrate_head(net: VQNet, arr: dict, tr: np.ndarray) -> dict:
    """Fit a scale a and a bias b so that sigmoid(a * logit + b) matches the outcomes of the training games, then fold
    them into the V head: head = a * head + b. The network's logit is then the calibrated one, and the checkpoint is the
    same kind as V100k. Only two numbers are fitted, so little data is enough (unlike training the whole network)."""
    z = torch.from_numpy(logits(net, arr, tr)).double()
    y = torch.from_numpy(np.asarray(arr["outcome"], dtype=np.float64)[tr])
    a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(a * z + b, y)
        loss.backward()
        return loss

    before = float(loss_fn(z, y))
    opt.step(closure)
    a_v, b_v = float(a.detach()), float(b.detach())
    with torch.no_grad():
        net.v_head.weight.mul_(a_v)
        net.v_head.bias.mul_(a_v).add_(b_v)
    net.eval()
    return {"scale": a_v, "bias": b_v, "train_logloss_before": before,
            "train_logloss_after": float(loss_fn(a_v * z + b_v, y))}


def compare(net: VQNet, init: VQNet, arr: dict, idx: np.ndarray, label: str) -> dict:
    """V2 and V100k against a constant baseline on the rows ``idx`` (the constant is the rate of the training games)."""
    y = np.asarray(arr["outcome"], dtype=np.float32)[idx]
    gids = game_ids(arr)[idx]
    p_v2 = 1.0 / (1.0 + np.exp(-logits(net, arr, idx).astype(np.float64)))
    p_v100k = 1.0 / (1.0 + np.exp(-logits(init, arr, idx).astype(np.float64)))
    return {"set": label, "games": int(len(set(gids.tolist()))), "rows": int(len(idx)),
            "v2": metrics(p_v2, y), "v100k": metrics(p_v100k, y),
            "v2_gain_over_v100k": gain_ci(log_loss(p_v2, y), log_loss(p_v100k, y), gids)}


def run(data: dict, *, test: dict | None, init_path: str, val_frac: float = 0.2, seed: int = 0, **train_kw) -> tuple:
    """Split, train V2 from V100k, and report on the validation games and (if given) the independent test games."""
    init = VQNet.load(init_path)
    net = VQNet.load(init_path)
    gids = game_ids(data)
    tr_mask, va_mask = split_games(gids, val_frac, seed)
    tr, va = np.flatnonzero(tr_mask), np.flatnonzero(va_mask)
    if train_kw.get("part") == "calib":
        hist = calibrate_head(net, data, tr)
    else:
        hist = train(net, data, tr, va, seed=seed, **train_kw)
    rate = float(np.asarray(data["outcome"], dtype=np.float32)[tr].mean())
    rep = {"train_games": int(len(set(gids[tr].tolist()))), "train_rows": int(len(tr)),
           "val_games": int(len(set(gids[va].tolist()))), "val_rows": int(len(va)), "baseline_rate": rate,
           "train_part": train_kw.get("part", "all"), **hist,
           "validation": compare(net, init, data, va, "validation (split by game)")}
    rep["validation"]["constant_rate_logloss"] = float(log_loss(np.full(len(va), rate),
        np.asarray(data["outcome"], dtype=np.float32)[va]).mean())
    if test is not None:
        rep["test"] = compare(net, init, test, np.arange(len(test["outcome"])), "independent test")
        rep["test"]["constant_rate_logloss"] = float(log_loss(
            np.full(len(test["outcome"]), rate), np.asarray(test["outcome"], dtype=np.float32)).mean())
    return net, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="joined L7 arrays for training (validation is split off by game)")
    ap.add_argument("--test", default=None, help="optional independent joined L7 arrays for the test report")
    ap.add_argument("--init", default="checkpoints/vq100k.pt", help="the network V2 starts from")
    ap.add_argument("--out", required=True, help="V2 checkpoint (.pt); the report is written beside it as .json")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--train", choices=("all", "head", "calib"), default="all",
                    help="all parameters; the trunk and V head only; or calib: a scale and bias on V100k's logit (2 numbers)")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    data = load_arrays(a.data)
    test = load_arrays(a.test) if a.test else None
    net, rep = run(data, test=test, init_path=a.init, val_frac=a.val_frac, seed=a.seed, epochs=a.epochs, lr=a.lr,
                   batch=a.batch, part=a.train, patience=a.patience)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rep = json.loads(json.dumps(rep, default=float))
    net.save(str(out), meta={"report": rep, "init": a.init, "data": a.data, "test": a.test})
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
