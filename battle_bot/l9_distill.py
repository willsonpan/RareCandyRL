"""L9: distil Kakuna's critic into V2, the value network the search uses as its leaf scorer.

The teacher is Kakuna (Metamon's agent). At each decision of its own, its critic gives a Q for each action (reward units,
denormalised), and it samples from its safe action probabilities. The teacher's value of the state is the expectation of
Q under that policy, over the legal actions:

    V_K(s) = sum_a safe_a Q_a / sum_a safe_a   (a legal)

Critic values are in reward units (Metamon's reward gives a win +100 and a loss -100 plus shaping), so they are not win
chances. They are mapped to one: x = (V_K - mu) / sd (mu, sd of the training rows), and p = sigmoid(a x + b) with (a, b)
fitted by maximum likelihood against the games' outcomes on the training games (two numbers, as the calibration in
v2_train). p is the soft label the student is trained on. Its scale is the win chance, as for V2 and V100k.

The student is V2 (checkpoints/v2_p2.pt by default), trained with binary cross-entropy on p (battle_bot/v2_train.train, the
same loss and early stopping on the validation games). Splits are by game. The report compares the student with its
starting point (V2), the teacher and a constant on the validation games, both against the teacher's labels and against
the game outcomes.

    python -m battle_bot.l9_distill --chunks "runs/l9/chunks/joined*.npz" --init checkpoints/v2_p2.pt \\
        --out runs/l9/student.pt
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from . import v2_train
from .value2 import gain_ci, log_loss, metrics, split_games
from .vq_net import VQNet

ARRAY_KEYS = ("num", "ids", "glob", "q", "safe", "valid", "won", "game", "turn", "chosen")


def load_chunks(pattern: str) -> tuple[dict, list[str]]:
    """Concatenate the chunk files (scripts/l9_join.py) matching ``pattern``."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no chunk files match {pattern!r}")
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            part = {k: z[k] for k in ARRAY_KEYS}
        # Battle tags restart in every chunk (each chunk starts a new façade), so the same tag can occur in two chunks.
        # A game is one chunk's battle: key it by the chunk file as well, or the split merges games across chunks.
        part["game"] = np.array([f"{Path(f).name}|{g}" for g in part["game"]])
        parts.append(part)
    data = {k: np.concatenate([p[k] for p in parts]) for k in ARRAY_KEYS}
    return data, files


def teacher_value(q: np.ndarray, safe: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V_K per row: the expectation of Kakuna's Q under its sampling probabilities over the legal actions.
    Returns (value, keep): keep is False for rows where Kakuna had no legal action with probability (none expected)."""
    w = np.where(valid, safe.astype(np.float64), 0.0)
    mass = w.sum(axis=1)
    keep = mass > 0
    value = (w * q.astype(np.float64)).sum(axis=1) / np.maximum(mass, 1e-12)
    return value, keep


def fit_calibration(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(a, b) maximising the likelihood of outcomes y under sigmoid(a x + b) (LBFGS, as in v2_train.calibrate_head)."""
    xt = torch.from_numpy(x).double()
    yt = torch.from_numpy(y).double()
    a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(a * xt + b, yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.detach()), float(b.detach())


def teacher_labels(v: np.ndarray, won: np.ndarray, game: np.ndarray, tr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Map the teacher's value to a win chance: standardise on the training rows, then calibrate on their outcomes."""
    mu = float(v[tr].mean())
    sd = float(v[tr].std()) or 1.0
    x = ((v - mu) / sd).astype(np.float64)
    a, b = fit_calibration(x[tr], won[tr].astype(np.float64))
    p = 1.0 / (1.0 + np.exp(-(a * x + b)))
    cal = {"mu": mu, "sd": sd, "a": a, "b": b, "train_rows": int(len(tr)),
           "train_games": int(len(set(game[tr].tolist())))}
    return p.astype(np.float32), cal


def run(data: dict, *, init_path: str, val_frac: float = 0.2, seed: int = 0, **train_kw) -> tuple[VQNet, dict]:
    v, keep = teacher_value(data["q"], data["safe"], data["valid"])
    arr = {k: data[k][keep] for k in ("num", "ids", "glob", "won", "game", "turn")}
    v = v[keep]
    won = arr["won"].astype(np.float32)
    game = arr["game"]

    tr_mask, va_mask = split_games(game, val_frac, seed)
    tr, va = np.flatnonzero(tr_mask), np.flatnonzero(va_mask)
    p_teacher, cal = teacher_labels(v, won, game, tr)
    arr["outcome"] = p_teacher                              # the soft labels; v2_train reads them as "outcome"

    student = VQNet.load(init_path)
    init = VQNet.load(init_path)
    hist = v2_train.train(student, arr, tr, va, seed=seed, **train_kw)

    idx_va = va
    p_student = 1.0 / (1.0 + np.exp(-v2_train.logits(student, arr, idx_va).astype(np.float64)))
    p_init = 1.0 / (1.0 + np.exp(-v2_train.logits(init, arr, idx_va).astype(np.float64)))
    y_out = won[idx_va]
    y_t = p_teacher[idx_va]
    gids_va = game[idx_va]
    rate = float(won[tr].mean())
    rep = {
        "rows": int(len(v)), "rows_dropped": int((~keep).sum()),
        "games": int(len(set(game.tolist()))),
        "calibration": cal,
        "train_games": cal["train_games"], "train_rows": int(len(tr)),
        "val_games": int(len(set(gids_va.tolist()))), "val_rows": int(len(va)),
        "baseline_rate": rate, **hist,
        "validation_vs_teacher_label": {
            "student": metrics(p_student, y_t), "v2_init": metrics(p_init, y_t)},
        "validation_vs_outcome": {
            "student": metrics(p_student, y_out), "v2_init": metrics(p_init, y_out), "teacher": metrics(y_t, y_out),
            "constant_rate": metrics(np.full(len(y_out), rate), y_out),
            "student_gain_over_v2_init": gain_ci(log_loss(p_student, y_out), log_loss(p_init, y_out), gids_va),
            "teacher_gain_over_v2_init": gain_ci(log_loss(y_t, y_out), log_loss(p_init, y_out), gids_va)},
    }
    return student, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True, help="glob of the joined chunk files (scripts/l9_join.py)")
    ap.add_argument("--init", default="checkpoints/v2_p2.pt", help="the network the student starts from (V2)")
    ap.add_argument("--out", required=True, help="student checkpoint (.pt); the report is written beside it as .json")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    data, files = load_chunks(a.chunks)
    student, rep = run(data, init_path=a.init, val_frac=a.val_frac, seed=a.seed, epochs=a.epochs, lr=a.lr,
                       batch=a.batch, part="all", patience=a.patience)
    rep["chunk_files"] = len(files)
    rep = json.loads(json.dumps(rep, default=float))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    student.save(str(out), meta={"report": rep, "init": a.init, "chunks": a.chunks, "method": "L9 distillation"})
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
