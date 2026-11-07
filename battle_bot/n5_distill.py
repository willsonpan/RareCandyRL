"""N5: distil the opponent model into a learned rollout policy (the research summary in README.md).

The data are the rows the adaptive bot writes when RARECANDY_N5_LOG is set (adaptive.py _log_n5): for both sides of each
searched position, the engine features StudentPolicy reads (raw_state), the options legal then, and the opponent model's
distribution over those options (its target). The student is the same network as the I1 and L10 priors
(student_policy.Student), trained by cross-entropy against the full target distribution (soft labels), so the checkpoint
loads in battle_bot/rollout_student.py unchanged:

    rollout_policy=runs/n5/student.pt       (the search's options spec)

Inputs are standardised with the training rows' mean and std (clipped at +-10). Splits are by game (value2.split_games),
early stopping on the validation cross-entropy. The report gives the KL divergence from the target to the student and to
the uniform distribution over the legal options (the no-information baseline), with a 95% interval clustered by game, and
the student's top-1 agreement with the target's most likely option.

    python -m battle_bot.n5_distill --data runs/n5/rows --out runs/n5/student.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import rowlog
from .l10_prior import apply_std, standardise_fit
from .student_policy import N_OPTIONS, Student
from .value2 import gain_ci, split_games


def load_rows(directory: str) -> dict:
    """The rows in ``directory`` (all shards) as arrays. Rows with no target mass are not written by the logger."""
    raw, target, legal, game, turn = [], [], [], [], []
    for row in rowlog.read_dir(directory, "n5"):
        raw.append(np.asarray(row["raw"], dtype=np.float32))
        target.append(np.asarray(row["target"], dtype=np.float32))
        m = np.zeros(N_OPTIONS, dtype=bool)
        m[list(row["legal"])] = True
        legal.append(m)
        game.append(str(row["game"]))
        turn.append(int(row["turn"]))
    if not raw:
        raise SystemExit(f"no rollout-policy rows in {directory!r}")
    return {"raw": np.stack(raw), "target": np.stack(target), "legal": np.stack(legal),
            "game": np.array(game), "turn": np.array(turn, dtype=np.int32)}


def _soft_ce(net: Student, x: torch.Tensor, legal: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Per-row cross-entropy -sum_k t_k log p_k over the legal options (the mask is applied by the network)."""
    logp = net(x, legal)
    return -(t * logp).sum(dim=1)


def train(net: Student, x: np.ndarray, legal: np.ndarray, target: np.ndarray, tr: np.ndarray, va: np.ndarray, *,
          epochs: int, lr: float, batch: int, weight_decay: float, patience: int, seed: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    X = torch.from_numpy(x)
    L = torch.from_numpy(legal)
    T = torch.from_numpy(target)
    va_t = torch.from_numpy(np.asarray(va, dtype=np.int64))

    def val_ce() -> float:
        net.eval()
        with torch.no_grad():
            return float(_soft_ce(net, X[va_t], L[va_t], T[va_t]).mean())

    history = [val_ce()]
    best, bad = history[0], 0
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    for _ in range(epochs):
        net.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), batch):
            sel = torch.from_numpy(np.sort(order[i:i + batch]))
            loss = _soft_ce(net, X[sel], L[sel], T[sel]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = val_ce()
        history.append(val)
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return {"val_ce": history, "best_val_ce": best, "epochs_run": len(history) - 1}


def run(data: dict, *, val_frac: float = 0.2, seed: int = 0, hidden: int = 128, dropout: float = 0.1,
        **train_kw) -> tuple[Student, dict, dict]:
    gids = data["game"]
    tr_mask, va_mask = split_games(gids, val_frac, seed)
    tr, va = np.flatnonzero(tr_mask), np.flatnonzero(va_mask)
    mean, std = standardise_fit(data["raw"][tr])
    x = apply_std(data["raw"], mean, std)
    target, legal = data["target"], data["legal"]

    net = Student(x.shape[1], hidden, dropout=dropout)
    hist = train(net, x, legal, target, tr, va, seed=seed, **train_kw)

    with torch.no_grad():
        logp = net(torch.from_numpy(x[va]), torch.from_numpy(legal[va])).numpy()
    t = target[va].astype(np.float64)
    entropy = -np.where(t > 0, t * np.log(np.maximum(t, 1e-12)), 0.0).sum(axis=1)
    ce_student = -(t * logp).sum(axis=1)
    kl_student = ce_student - entropy
    n_legal = legal[va].sum(axis=1)
    ce_uniform = -(t * np.where(legal[va], -np.log(n_legal)[:, None], 0.0)).sum(axis=1)
    kl_uniform = ce_uniform - entropy
    top1 = (logp.argmax(axis=1) == t.argmax(axis=1)).astype(float)
    gids_va = gids[va]
    rep = {
        "rows": int(len(target)), "games": int(len(set(gids.tolist()))),
        "train_games": int(len(set(gids[tr].tolist()))), "train_rows": int(len(tr)),
        "val_games": int(len(set(gids_va.tolist()))), "val_rows": int(len(va)),
        "hidden": hidden, "dropout": dropout, **hist,
        "val_kl_student": float(kl_student.mean()),
        "val_kl_uniform_over_legal": float(kl_uniform.mean()),
        "student_gain_over_uniform_kl": gain_ci(kl_student, kl_uniform, gids_va),
        "val_top1_student": float(top1.mean()),
    }
    fields = {"state_dict": net.state_dict(), "mean": mean, "std": std, "d_in": int(x.shape[1]),
              "hidden": int(hidden), "own_history": 0}
    return net, fields, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of the N5 shards (RARECANDY_N5_LOG)")
    ap.add_argument("--out", required=True, help="rollout-policy checkpoint (.pt); the report goes beside it as .json")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    data = load_rows(a.data)
    _, fields, rep = run(data, val_frac=a.val_frac, seed=a.seed, hidden=a.hidden, dropout=a.dropout,
                         epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay, batch=a.batch, patience=a.patience)
    rep = json.loads(json.dumps(rep, default=float))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**fields, "meta": {"report": rep, "data": a.data, "method": "N5 rollout policy"}}, str(out))
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
