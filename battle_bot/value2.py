"""Phase 2, steps 2B.2-2B.3: the first opponent-aware value network (V2), trained on game outcomes.

It learns the win probability of the side to move from what the bot knew at decision time: the encoded state
(``glob``, ``num``) and the belief over the opponent's types (``belief``). The label is the game's outcome for that side
(1 win, 0.5 tie, 0 loss), from the L7 join (``scripts/l7_join.py --out joined.npz``).

Two rules keep the numbers honest:
- the split is by game, never by decision: decisions from one game are strongly correlated, so a decision split would
  leak the outcome into the validation set;
- the gain over a constant baseline is reported with its uncertainty, clustered by game.

Not in this version (later steps): the species/ability embeddings (``ids``), the search value (``value`` is the bot's
own estimate, not the outcome, so it is never a feature here), and the rule vector (the L7 rows do not store it yet).

    python -m battle_bot.value2 --data runs/bench/l7/p2v2_adaptive_kall.npz --out checkpoints/v2_slice1.pt
    python -m battle_bot.value2 --data joined.npz --features glob,belief,num --out checkpoints/v2_num.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FEATURE_SETS = {"glob": ("glob",), "glob,belief": ("glob", "belief"), "glob,belief,num": ("glob", "belief", "num")}
DEFAULT_FEATURES = "glob,belief"


def game_ids(arr: dict) -> np.ndarray:
    """One string per decision: its game, (k, pair, swap). Decisions of one game share it."""
    return np.array([f"{k}|{int(p)}|{int(s)}" for k, p, s in zip(arr["k"], arr["pair"], arr["swap"])])


def split_games(gids: np.ndarray, val_frac: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(train mask, validation mask) with whole games on one side. The same seed gives the same split."""
    games = sorted(set(gids.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(games)
    n_val = max(1, round(val_frac * len(games)))
    val_games = set(games[:n_val])
    val = np.array([g in val_games for g in gids])
    return ~val, val


def features(arr: dict, names: tuple[str, ...]) -> np.ndarray:
    """Rows x features: the named arrays flattened and concatenated (float32)."""
    parts = []
    for name in names:
        x = np.asarray(arr[name], dtype=np.float32)
        parts.append(x.reshape(len(x), -1))
    x = np.concatenate(parts, axis=1)
    if not np.isfinite(x).all():
        raise ValueError("non-finite feature values: the L7 arrays should not contain NaN or inf here")
    return x


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row binary cross-entropy with soft labels y in [0, 1]."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def metrics(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Log-loss, Brier score, and expected calibration error (equal-width bins) of predictions p against outcomes y."""
    ll = log_loss(p, y)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"logloss": float(ll.mean()), "brier": float(((p - y) ** 2).mean()), "ece": float(ece), "n": int(len(y))}


def gain_ci(model_ll: np.ndarray, base_ll: np.ndarray, gids: np.ndarray) -> dict:
    """Mean log-loss gain of the model over the baseline (positive = model better), with a 95% interval clustered by game."""
    diff = base_ll - model_ll
    games = np.unique(gids)
    per_game = np.array([diff[gids == g].mean() for g in games])
    g = len(per_game)
    se = per_game.std(ddof=1) / np.sqrt(g) if g > 1 else float("nan")
    return {"gain": float(diff.mean()), "ci95": float(1.96 * se), "games": int(g)}


def build_net(d_in: int, hidden: tuple[int, ...] = (128, 32), dropout: float = 0.2):
    import torch.nn as nn
    layers, last = [], d_in
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
        last = h
    layers.append(nn.Linear(last, 1))                       # a logit: the win probability is its sigmoid
    return nn.Sequential(*layers)


def fit(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, *, hidden=(128, 32), dropout=0.2,
        lr=1e-3, weight_decay=1e-4, batch=256, max_epochs=40, patience=5, seed=0) -> tuple[object, dict, dict]:
    """Train with BCE on the training games; keep the epoch with the best validation log-loss (early stopping).

    Returns (model, normalisation {mu, sd}, history). Standardisation uses the training rows only."""
    import torch
    torch.manual_seed(seed)
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt = torch.tensor((x_tr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    xv = torch.tensor((x_va - mu) / sd, dtype=torch.float32)
    yv = torch.tensor(y_va, dtype=torch.float32)
    model = build_net(x_tr.shape[1], tuple(hidden), dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]).squeeze(1), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(xv).squeeze(1), yv))
        history.append(val)
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"mu": mu, "sd": sd}, {"val_logloss": history, "best_val_logloss": best,
                                          "epochs": len(history)}


def predict(model, norm: dict, x: np.ndarray) -> np.ndarray:
    import torch
    with torch.no_grad():
        logit = model(torch.tensor((x - norm["mu"]) / norm["sd"], dtype=torch.float32)).squeeze(1)
        return torch.sigmoid(logit).numpy()


def run(data: dict, names: tuple[str, ...], *, val_frac=0.2, seed=0, **train_kw) -> dict:
    """Split, train, and score one feature set. Returns the report (JSON-serialisable) and the fitted model."""
    y = np.asarray(data["outcome"], dtype=np.float32)
    gids = game_ids(data)
    tr, va = split_games(gids, val_frac, seed)
    x = features(data, names)
    model, norm, hist = fit(x[tr], y[tr], x[va], y[va], seed=seed, **train_kw)
    p_va = predict(model, norm, x[va])
    base = float(y[tr].mean())                             # the best constant from the training games
    p_base = np.full(va.sum(), base, dtype=np.float32)
    model_ll, base_ll = log_loss(p_va, y[va]), log_loss(p_base, y[va])
    report = {"features": list(names), "dim": int(x.shape[1]), "train_rows": int(tr.sum()), "val_rows": int(va.sum()),
              "train_games": int(len(set(gids[tr]))), "val_games": int(len(set(gids[va]))),
              "baseline_rate": base, "model": metrics(p_va, y[va]), "baseline": metrics(p_base, y[va]),
              "gain_over_baseline": gain_ci(model_ll, base_ll, gids[va]), **hist}
    return {"report": report, "model": model, "norm": norm, "names": names}


def main(argv=None) -> int:
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="joined L7 arrays (.npz from scripts/l7_join.py --out)")
    ap.add_argument("--features", default=DEFAULT_FEATURES, choices=sorted(FEATURE_SETS))
    ap.add_argument("--out", required=True, help="checkpoint (.pt); the report is written beside it as .json")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--hidden", default="128,32")
    ap.add_argument("--dropout", type=float, default=0.2)
    a = ap.parse_args(argv)
    with np.load(a.data, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    hidden = tuple(int(h) for h in a.hidden.split(",") if h)
    out = run(data, FEATURE_SETS[a.features], val_frac=a.val_frac, seed=a.seed, hidden=hidden, dropout=a.dropout,
              max_epochs=a.max_epochs)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": out["model"].state_dict(), "mu": out["norm"]["mu"], "sd": out["norm"]["sd"],
                "features": list(out["names"]), "hidden": list(hidden), "dropout": a.dropout,
                "report": out["report"]}, path)
    path.with_suffix(".json").write_text(json.dumps(out["report"], indent=2))
    print(json.dumps(out["report"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
