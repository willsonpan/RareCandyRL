"""Train the opponent-set inference network (infer_net.py) on infer_data.py examples and compare it with species usage
frequencies on held-out games.

    python -m battle_bot.train_infer --data data/inf/v1 data/inf/ou --out checkpoints/infer_v1.pt --json runs/5_inference/infer_v1.json

Held-out games: every --val-every-th shard of each folder (the split rl_dataset uses). Metrics, per folder, only on
what was still hidden from the observer:
    hidden-move recall   of the set's moves not used yet, the share among as many top guesses (used moves excluded)
    item, ability        accuracy and log loss when not revealed (and the rules have items / abilities)
    nature, EV bins      accuracy / log loss under the stat formula with natures and EVs
Baseline: usage frequency per species and generation in the training examples, what a draw from usage statistics knows
without conditioning on anything seen.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from . import infer_data

CHUNK = 20_000


def load_split(folders: list[str], val_every: int, max_train: int, seed: int):
    """(train examples of every folder together, {folder: held-out examples}, meta)."""
    metas = [infer_data.read_meta(f) for f in folders]
    for m in metas[1:]:
        if (m["sizes"], m["natures"], m["num_dim"]) != (metas[0]["sizes"], metas[0]["natures"], metas[0]["num_dim"]):
            raise SystemExit("the data folders were built with different vocabularies or features")
    trains, vals = [], {}
    for f in folders:
        tr, va = infer_data.split_files(f, val_every)
        trains.append(infer_data.load(tr))
        vals[f] = infer_data.load(va)
    train = {k: np.concatenate([t[k] for t in trains]) for k in infer_data.KEYS}
    if max_train and len(train["species"]) > max_train:
        idx = np.random.default_rng(seed).choice(len(train["species"]), max_train, replace=False)
        train = {k: v[idx] for k, v in train.items()}
    return train, vals, metas[0]


def batch(d: dict[str, np.ndarray], idx: np.ndarray, device: str) -> dict[str, Any]:
    import torch
    out = {}
    for k in ("species", "rmoves", "ritem", "rability", "mates", "y_moves", "y_item", "y_ability", "y_nature", "y_ev"):
        out[k] = torch.from_numpy(np.ascontiguousarray(d[k][idx]).astype(np.int64)).to(device)
    out["num"] = torch.from_numpy(np.ascontiguousarray(d["num"][idx]).astype(np.float32)).to(device)
    return out


def forward(net, b: dict[str, Any]):
    return net(b["species"], b["rmoves"], b["ritem"], b["rability"], b["mates"], b["num"])


# ------------------------------------------------------------------ baseline: usage frequency per species and generation
def baseline_tables(d: dict[str, np.ndarray], sz: dict[str, int], n_nat: int, alpha: float = 0.1) -> dict[str, Any]:
    key = d["species"].astype(np.int64) * 4 + d["gen"].astype(np.int64)
    n_keys = sz["species"] * 4
    n_key = np.bincount(key, minlength=n_keys).astype(np.float64)
    mv = np.zeros((n_keys, sz["moves"]))
    for j in range(d["y_moves"].shape[1]):
        ok = d["y_moves"][:, j] > 0
        np.add.at(mv, (key[ok], d["y_moves"][ok, j].astype(np.int64)), 1.0)
    glob_mv = mv.sum(0) / max(1.0, n_key.sum())
    tables = {"moves": (mv + alpha * glob_mv) / (n_key[:, None] + alpha)}

    def cat(y: np.ndarray, n: int) -> np.ndarray:
        ok = y >= 0
        c = np.zeros((n_keys, n))
        np.add.at(c, (key[ok], y[ok].astype(np.int64)), 1.0)
        g = c.sum(0) + 1e-3
        g = g / g.sum()
        return (c + alpha * g) / (c.sum(1, keepdims=True) + alpha)

    tables["item"] = cat(d["y_item"], sz["items"])
    tables["ability"] = cat(d["y_ability"], sz["abilities"])
    tables["nature"] = cat(d["y_nature"], n_nat)
    tables["ev"] = np.stack([cat(d["y_ev"][:, s], 4) for s in range(6)], axis=1)       # [keys, 6, 4]
    return tables


def baseline_probs(tables: dict[str, Any]) -> Callable:
    def probs(d: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
        key = d["species"][idx].astype(np.int64) * 4 + d["gen"][idx].astype(np.int64)
        return {k: tables[k][key] for k in ("moves", "item", "ability", "nature", "ev")}
    return probs


def model_probs(net, device: str) -> Callable:
    import torch

    def probs(d: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
        net.eval()
        with torch.no_grad():
            out = forward(net, batch(d, idx, device))
            return {"moves": torch.sigmoid(out["moves"]).cpu().numpy(),
                    "item": torch.softmax(out["item"], 1).cpu().numpy(),
                    "ability": torch.softmax(out["ability"], 1).cpu().numpy(),
                    "nature": torch.softmax(out["nature"], 1).cpu().numpy(),
                    "ev": torch.softmax(out["ev"], 2).cpu().numpy()}
    return probs


# ------------------------------------------------------------------ metrics
def move_recall(p_moves: np.ndarray, rmoves: np.ndarray, y_moves: np.ndarray) -> tuple[int, int]:
    """(hits, hidden moves): for each example, as many top guesses as it has unused moves (used moves excluded)."""
    s = np.asarray(p_moves, np.float64).copy()
    s[:, 0] = -np.inf
    s[np.arange(len(s))[:, None], rmoves.astype(np.int64)] = -np.inf
    top = np.argsort(-s, axis=1)[:, :4]
    hits = total = 0
    for i in range(len(s)):
        hidden = {int(x) for x in y_moves[i] if x > 0} - {int(x) for x in rmoves[i] if x > 0}
        k = len(hidden)
        if k:
            hits += len(hidden & {int(x) for x in top[i, :k]})
            total += k
    return hits, total


def _cat(p: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[int, float, int]:
    ok = mask & (y >= 0)
    if not ok.any():
        return 0, 0.0, 0
    pp, yy = p[ok], y[ok].astype(np.int64)
    return (int((pp.argmax(1) == yy).sum()), float(-np.log(np.clip(pp[np.arange(len(yy)), yy], 1e-9, 1.0)).sum()),
            int(ok.sum()))


def evaluate(probs: Callable, d: dict[str, np.ndarray]) -> dict[str, float]:
    acc: dict[str, list[float]] = {k: [0, 0.0, 0] for k in ("item", "ability", "nature", "ev")}
    hits = hidden = 0
    for i in range(0, len(d["species"]), CHUNK):
        idx = np.arange(i, min(len(d["species"]), i + CHUNK))
        p = probs(d, idx)
        h, t = move_recall(p["moves"], d["rmoves"][idx], d["y_moves"][idx])
        hits, hidden = hits + h, hidden + t
        for name, y, mask in (("item", d["y_item"][idx], d["rev_item"][idx] == 0),
                              ("ability", d["y_ability"][idx], d["rev_ability"][idx] == 0),
                              ("nature", d["y_nature"][idx], np.ones(len(idx), bool))):
            a, ll, n = _cat(p[name], y, mask)
            acc[name] = [acc[name][0] + a, acc[name][1] + ll, acc[name][2] + n]
        ev_p, ev_y = p["ev"].reshape(-1, 4), d["y_ev"][idx].reshape(-1)
        a, ll, n = _cat(ev_p, ev_y, np.ones(len(ev_y), bool))
        acc["ev"] = [acc["ev"][0] + a, acc["ev"][1] + ll, acc["ev"][2] + n]
    out = {"move_recall": hits / max(1, hidden), "hidden_moves": hidden}
    for k, (a, ll, n) in acc.items():
        out[f"{k}_acc"], out[f"{k}_loss"], out[f"{k}_n"] = a / max(1, n), ll / max(1, n), n
    return out


def val_loss(net, d: dict[str, np.ndarray], device: str) -> float:
    import torch

    from .infer_net import infer_loss
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(d["species"]), CHUNK):
            idx = np.arange(i, min(len(d["species"]), i + CHUNK))
            b = batch(d, idx, device)
            loss, _ = infer_loss(forward(net, b), b["y_moves"], b["y_item"], b["y_ability"], b["y_nature"], b["y_ev"])
            tot, n = tot + float(loss) * len(idx), n + len(idx)
    return tot / max(1, n)


def describe(name: str, n: int, games: int, rows: list[tuple[str, dict]]) -> str:
    lines = [f"{name}: {n} held-out examples of {games} games (accuracy / log loss on what was still hidden)",
             f"  {'':<16} {'hidden moves':>12} {'item':>15} {'ability':>15} {'nature':>15} {'EV bins':>15}"]
    for label, m in rows:
        lines.append(f"  {label:<16} {m['move_recall']:>12.1%} "
                     + " ".join(f"{m[k + '_acc']:>7.1%} {m[k + '_loss']:>6.3f}" for k in ("item", "ability", "nature", "ev")))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the opponent-set inference network")
    p.add_argument("--data", nargs="+", required=True, help="infer_data.py folders (trained together, reported apart)")
    p.add_argument("--out", required=True)
    p.add_argument("--json", default=None)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--max-train", type=int, default=0, help="cap on training examples (0 = all)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--emb", type=int, default=32)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    import torch

    from .infer_net import InferNet, infer_loss
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    train, vals, meta = load_split(a.data, a.val_every, a.max_train, a.seed)
    sz, nats = meta["sizes"], meta["natures"]
    val_all = {k: np.concatenate([v[k] for v in vals.values()]) for k in infer_data.KEYS}
    print(f"{len(train['species'])} training / {len(val_all['species'])} held-out examples, device {device}", flush=True)
    torch.manual_seed(a.seed)
    net = InferNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(nats), int(meta["num_dim"]),
                   emb=a.emb, hidden=a.hidden, dropout=a.dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    rng = np.random.default_rng(a.seed)
    n = len(train["species"])
    best, best_state, stale, hist = float("inf"), None, 0, []
    for epoch in range(1, a.epochs + 1):
        net.train()
        t0, tot, steps = time.time(), 0.0, 0
        order = rng.permutation(n)
        for i in range(0, n, a.batch_size):
            b = batch(train, order[i:i + a.batch_size], device)
            loss, _ = infer_loss(forward(net, b), b["y_moves"], b["y_item"], b["y_ability"], b["y_nature"], b["y_ev"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, steps = tot + loss.item(), steps + 1
        vl = val_loss(net, val_all, device)
        hist.append({"epoch": epoch, "train_loss": tot / max(1, steps), "val_loss": vl})
        print(f"  epoch {epoch}: train {tot / max(1, steps):.4f} | held-out {vl:.4f} | {time.time() - t0:.0f}s",
              flush=True)
        if vl < best - 1e-5:
            best, stale = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= a.patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    tables = baseline_tables(train, sz, len(nats))
    report = {}
    for folder, v in vals.items():
        rows = [("usage frequency", evaluate(baseline_probs(tables), v)), ("model", evaluate(model_probs(net, device), v))]
        print(describe(folder, len(v["species"]), int(len(np.unique(v["game"]))), rows), flush=True)
        report[folder] = {label: m for label, m in rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    net.cpu().save(a.out, meta={"sizes": sz, "natures": nats, "num_dim": meta["num_dim"], "data": a.data})
    print(f"saved {a.out}", flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"args": vars(a), "history": hist, "report": report}, indent=2,
                                           default=float))


if __name__ == "__main__":
    main()