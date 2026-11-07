"""L10: distil the search into a move prior (the search's own choices as the labels).

The data are the rows the adaptive bot writes when RARECANDY_PRIOR_LOG is set (adaptive.py _log_prior): one row per
searched decision of ours, with the engine features StudentPolicy reads (raw_state), the options legal then, and the
option the search chose. The student is the same network as the I1 prior (student_policy.Student), trained with
cross-entropy over the legal options, so the checkpoint loads in search.prior_policy unchanged:

    prior=runs/l10/prior.pt,prior_top=2,prior_rollout=0      (the search's options spec)

Inputs are standardised with the training rows' mean and std (clipped at +-10, as StudentPolicy does). Splits are by game
(battle_bot/value2.split_games). Early stopping on the validation log-loss. The report compares the student's top-1
agreement with the search's choice against the majority option (the most common legal choice of the training games),
with a 95% interval clustered by game.

    python -m battle_bot.l10_prior --data runs/l10/prior --out runs/l10/prior.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import rowlog
from .student_policy import CLIP, N_OPTIONS, Student
from .value2 import gain_ci, split_games


def load_rows(directory: str) -> dict:
    """The search-distillation rows in ``directory`` (all shards), as arrays. Rows whose chosen action was not one of the
    options (option -1) are dropped and counted."""
    raw, opt, legal, game, turn = [], [], [], [], []
    dropped = 0
    for row in rowlog.read_dir(directory, "prior"):
        if row["option"] < 0:
            dropped += 1
            continue
        raw.append(np.asarray(row["raw"], dtype=np.float32))
        opt.append(int(row["option"]))
        m = np.zeros(N_OPTIONS, dtype=bool)
        m[list(row["legal"])] = True
        legal.append(m)
        game.append(str(row["game"]))
        turn.append(int(row["turn"]))
    if not raw:
        raise SystemExit(f"no search-distillation rows in {directory!r}")
    return {"raw": np.stack(raw), "option": np.array(opt, dtype=np.int64), "legal": np.stack(legal),
            "game": np.array(game), "turn": np.array(turn, dtype=np.int32), "dropped": dropped}


def masked_logp(net: Student, x: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Log-probabilities over the legal options (the Student's forward applies the mask)."""
    return net(x, legal)


def standardise_fit(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    return mean, np.where(std < 1e-6, 1.0, std)


def apply_std(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((raw - mean) / std, -CLIP, CLIP).astype(np.float32)


def train(net: Student, x: np.ndarray, legal: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, *,
          epochs: int, lr: float, batch: int, weight_decay: float, patience: int, seed: int) -> dict:
    """Cross-entropy over the legal options on the rows ``tr``; keeps the epoch with the best validation loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    X = torch.from_numpy(x)
    L = torch.from_numpy(legal)
    Y = torch.from_numpy(y)
    va_t = torch.from_numpy(np.asarray(va, dtype=np.int64))

    def val_nll() -> float:
        net.eval()
        with torch.no_grad():
            lp = masked_logp(net, X[va_t], L[va_t])
            return float(-lp.gather(1, Y[va_t].unsqueeze(1)).mean())

    history = [val_nll()]
    best, bad = history[0], 0
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    for _ in range(epochs):
        net.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), batch):
            sel = torch.from_numpy(np.sort(order[i:i + batch]))
            lp = masked_logp(net, X[sel], L[sel])
            loss = -lp.gather(1, Y[sel].unsqueeze(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = val_nll()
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
    return {"val_nll": history, "best_val_nll": best, "epochs_run": len(history) - 1}


def run(data: dict, *, val_frac: float = 0.2, seed: int = 0, hidden: int = 128, dropout: float = 0.1,
        **train_kw) -> tuple[Student, dict, dict]:
    """Split by game, standardise, train the student; returns (student, checkpoint fields, report)."""
    gids = data["game"]
    tr_mask, va_mask = split_games(gids, val_frac, seed)
    tr, va = np.flatnonzero(tr_mask), np.flatnonzero(va_mask)
    mean, std = standardise_fit(data["raw"][tr])
    x = apply_std(data["raw"], mean, std)
    y = data["option"]
    legal = data["legal"]

    net = Student(x.shape[1], hidden, dropout=dropout)
    hist = train(net, x, legal, y, tr, va, seed=seed, **train_kw)

    # Top-1 agreement with the search's choice on the validation rows: the student vs the majority option
    with torch.no_grad():
        lp = masked_logp(net, torch.from_numpy(x[va]), torch.from_numpy(legal[va])).numpy()
    pred = lp.argmax(axis=1)
    truth = y[va]
    student_hit = (pred == truth).astype(float)
    counts = np.bincount(y[tr], minlength=N_OPTIONS).astype(float)
    majority = np.where(legal[va], counts[None, :], -1.0).argmax(axis=1)
    majority_hit = (majority == truth).astype(float)
    p_true = np.exp(lp[np.arange(len(truth)), truth])
    uniform = 1.0 / legal[va].sum(axis=1)
    gids_va = gids[va]
    rep = {
        "rows": int(len(y)), "dropped_rows": int(data["dropped"]), "games": int(len(set(gids.tolist()))),
        "train_games": int(len(set(gids[tr].tolist()))), "train_rows": int(len(tr)),
        "val_games": int(len(set(gids_va.tolist()))), "val_rows": int(len(va)),
        "standardised_with": "training rows", "hidden": hidden, "dropout": dropout, **hist,
        "val_top1_student": float(student_hit.mean()),
        "val_top1_majority": float(majority_hit.mean()),
        "student_gain_over_majority_top1": gain_ci(1 - student_hit, 1 - majority_hit, gids_va),
        "val_nll_student": float(-np.log(np.maximum(p_true, 1e-12)).mean()),
        "val_nll_uniform_over_legal": float(-np.log(uniform).mean()),
    }
    fields = {"state_dict": net.state_dict(), "mean": mean, "std": std, "d_in": int(x.shape[1]),
              "hidden": int(hidden), "own_history": 0}
    return net, fields, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of the L10 shards (RARECANDY_PRIOR_LOG)")
    ap.add_argument("--out", required=True, help="prior checkpoint (.pt); the report is written beside it as .json")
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
    torch.save({**fields, "meta": {"report": rep, "data": a.data, "method": "L10 search distillation"}}, str(out))
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
