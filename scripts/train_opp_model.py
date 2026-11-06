"""Train and evaluate the learned opponent model (battle_bot/opp_model.py) on the records of collect_opp_*.

    python scripts/train_opp_model.py --rec data/probe/step3/rec --out runs/step4/opp_v4 --cache data/probe/step3/dataset.npz \\
        --old-student /home/huyic/probe/phase2/learn_v4_seed4/student_v1.pt --kakuna-weight 3.5 --no-hints --dropout 0 \\
        --compare-ckpt runs/step4/opp_v2/opp_model.pt

Splits are by game, never by decision, and stable as the data grows: a hash of the game id puts 10% of the training
sources' games in test, 10% in validation (early stopping), the rest in fit; every held-out source (heldout_*) is test
only and never trained on. Training rows are weighted so each source group (kakuna, heuristics, styles, each other
agent) carries the same total weight; --kakuna-weight multiplies Kakuna's (3.5 with eight groups: one third).

Report, per group, on test rows: top move = actual move (with a 95% game-bootstrap interval), log-loss (and the
uniform-guess log-loss), and the top-move rate of Greedy's move, MaxDamage's move and the old Phase 2 student.
--compare-ckpt scores another opponent-model checkpoint on the same test rows (only the held-out groups are a clean
comparison: the other model may have trained on some of these games).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battle_bot.opp_model import (FLAG_K, compute_flags, load_dataset, load_net, new_net, predict,  # noqa: E402
                                  save_model, source_group, train_model)
from battle_bot.state_features import ACTIVE_COL, FAINTED_COL, PRESENT_COL, vocab  # noqa: E402

GROUP_ORDER = ["kakuna", "heuristics", "styles", "heldout_styles", "heldout_mediumil", "heldout_alakazam"]


def game_split(game: str) -> str:
    """fit / val / test from a hash of the game id: stable as the data grows (a test game stays a test game)."""
    h = int(hashlib.md5(str(game).encode()).hexdigest()[:8], 16) % 20
    return "test" if h < 2 else "val" if h < 4 else "fit"


def game_ci(correct: np.ndarray, games: np.ndarray, rng, draws: int = 1000) -> tuple[float, float]:
    ug, inv = np.unique(games, return_inverse=True)
    c = np.bincount(inv, weights=correct.astype(float), minlength=len(ug))
    n = np.bincount(inv, minlength=len(ug)).astype(float)
    pick = rng.integers(0, len(ug), size=(draws, len(ug)))
    vals = c[pick].sum(1) / n[pick].sum(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def old_student_top(path: str, data: dict, idx: np.ndarray) -> np.ndarray | None:
    """The old Phase 2 student's top slot on each row (-1: no option), or None if it cannot read these features."""
    import torch
    from battle_bot.student_policy import Student, move_key, standardise
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if int(ck.get("own_history", 0)):
        print("old student: uses its own history; skipped")
        return None
    mean, std = np.asarray(ck["mean"], float), np.asarray(ck["std"], float)
    d = data["num"][0].size + data["ids"][0].size + data["glob"][0].size
    if mean.shape[0] != d:
        print(f"old student: expects {mean.shape[0]} inputs, the records have {d}; skipped")
        return None
    net = Student(int(ck["d_in"]), int(ck["hidden"]))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    v = vocab()
    inv_mv = {i: k for k, i in v["moves"].items()}
    inv_sp = {i: k for k, i in v["species"].items()}
    tops = np.full(len(idx), -1)
    for s in range(0, len(idx), 4096):
        sub = idx[s:s + 4096]
        num, ids, glob, mask = data["num"][sub].astype(np.float32), data["ids"][sub], data["glob"][sub], data["mask"][sub]
        raw = np.concatenate([num.reshape(len(sub), -1), ids.reshape(len(sub), -1).astype(np.float32), glob], 1)
        x = torch.tensor(standardise(np.nan_to_num(raw.astype(float)), mean, std), dtype=torch.float32)
        maps, omask = [], np.zeros((len(sub), 9), dtype=bool)
        for i in range(len(sub)):
            m, n_, d_ = {}, num[i], ids[i]
            active = [r for r in range(6) if n_[r, ACTIVE_COL] > 0.5]
            if active:
                a = active[0]
                js = sorted((j for j in range(4) if d_[a, 3 + j] > 0),
                            key=lambda j: move_key(inv_mv.get(int(d_[a, 3 + j]), "")))
                for k, j in enumerate(js[:4]):
                    if mask[i, j]:
                        m[k] = j
            bench = sorted((r for r in range(6) if n_[r, PRESENT_COL] > 0.5 and n_[r, FAINTED_COL] < 0.5
                            and n_[r, ACTIVE_COL] < 0.5), key=lambda r: inv_sp.get(int(d_[r, 0]), ""))
            for t, r in enumerate(bench[:5]):
                if mask[i, 6 + r]:
                    m[4 + t] = 6 + r
            maps.append(m)
            omask[i, list(m)] = True
        with torch.no_grad():
            logp = net(x, torch.tensor(omask)).numpy()
        for i, m in enumerate(maps):
            if m:
                tops[s + i] = m[max(m, key=lambda k: logp[i, k])]
    return tops


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", required=True, help="folder of .rec files (step 3)")
    ap.add_argument("--out", required=True, help="output folder: opp_model.pt, metrics.json")
    ap.add_argument("--cache", default=None, help=".npz cache of the loaded records (rebuilt when they change)")
    ap.add_argument("--old-student", default=None, help="Phase 2 student checkpoint, scored as a baseline")
    ap.add_argument("--compare-ckpt", default=None, help="another opponent-model checkpoint, scored on the same rows")
    ap.add_argument("--kakuna-weight", type=float, default=1.0)
    ap.add_argument("--no-hints", action="store_true", help="v1/v2 recipe: no heuristic hints")
    ap.add_argument("--flags", action="store_true", help="v5: the player's earlier decisions this game as input")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    a = ap.parse_args(argv)
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    data = load_dataset(a.rec, a.cache)
    if a.flags or "flags" not in data:
        data["flags"] = compute_flags(data, FLAG_K)
    groups = np.array([source_group(s) for s in data["source"]])
    held = np.char.startswith(groups.astype(str), "heldout")
    split = np.array([game_split(g) for g in data["game"]])
    fit = np.where(~held & (split == "fit"))[0]
    val = np.where(~held & (split == "val"))[0]
    test = np.where(held | (split == "test"))[0]

    def weights(idx: np.ndarray) -> np.ndarray:
        g = groups[idx]
        names_, counts = np.unique(g, return_counts=True)
        per = {nm: 1.0 / c for nm, c in zip(names_, counts)}
        w = np.array([per[x] * (a.kakuna_weight if x == "kakuna" else 1.0) for x in g])
        return w / w.mean()

    hints = not a.no_hints
    print(f"rows: fit {len(fit)}, validation {len(val)}, test {len(test)} (held-out sources: {int(held.sum())}); "
          f"device {device}; hints {'on' if hints else 'off'}, dropout {a.dropout}, kakuna weight {a.kakuna_weight}")
    print("fit groups: " + ", ".join(f"{g} {c}" for g, c in zip(*np.unique(groups[fit], return_counts=True))))
    torch.manual_seed(a.seed)
    net = new_net(d=a.d, dropout=a.dropout, hints=hints, flags=a.flags)
    net.set_norm(data["num"][fit[:20000]].astype(np.float32), data["glob"][fit[:20000]])
    net = train_model(net, data, fit, val, weights(fit), weights(val), epochs=a.epochs, patience=a.patience,
                      batch=a.batch, lr=a.lr, weight_decay=a.weight_decay, device=device, seed=a.seed)
    net.to("cpu")
    ckpt = os.path.join(a.out, "opp_model.pt")
    save_model(net, ckpt, {"rec": str(a.rec), "seed": a.seed, "kakuna_weight": a.kakuna_weight, "hints": hints,
                           "dropout": a.dropout, "weight_decay": a.weight_decay, "split": "md5(game) % 20"})

    probs = predict(net, data, test)
    label = data["label"][test]
    top = probs.argmax(1)
    ll = np.log(np.clip(probs[np.arange(len(test)), label], 1e-9, None))
    uni = np.log(data["mask"][test].sum(1))
    old = old_student_top(a.old_student, data, test) if a.old_student else None
    tg = groups[test]
    names = [g for g in GROUP_ORDER if g in set(tg)] + sorted(set(tg) - set(GROUP_ORDER))
    ci_rng = np.random.default_rng(a.seed + 1)
    metrics = {}
    print(f"\n{'group (test rows)':20s} {'rows':>6s} {'games':>5s} {'model top move [95% CI]':>26s} "
          f"{'log-loss':>8s} {'uniform':>7s} {'=Greedy':>7s} {'=MaxDmg':>7s} {'old stud.':>9s}")
    for g in names:
        m = tg == g
        corr = top[m] == label[m]
        lo, hi = game_ci(corr, data["game"][test][m], ci_rng)
        row = {"rows": int(m.sum()), "games": int(len(np.unique(data["game"][test][m]))),
               "top1": float(corr.mean()), "top1_ci": [lo, hi], "logloss": float(-ll[m].mean()),
               "uniform_logloss": float(uni[m].mean()),
               "greedy": float((data["greedy"][test][m] == label[m]).mean()),
               "maxdamage": float((data["maxdamage"][test][m] == label[m]).mean()),
               "old_student": float((old[m] == label[m]).mean()) if old is not None else None}
        metrics[g] = row
        old_txt = f"{row['old_student']:9.1%}" if old is not None else "        -"
        print(f"{g:20s} {row['rows']:6d} {row['games']:5d} {row['top1']:12.1%} [{lo:5.1%}, {hi:5.1%}] "
              f"{row['logloss']:8.3f} {row['uniform_logloss']:7.3f} {row['greedy']:7.1%} {row['maxdamage']:7.1%} "
              f"{old_txt}")

    comp = {}
    if a.compare_ckpt:
        ctop = predict(load_net(a.compare_ckpt), data, test).argmax(1)
        print(f"\ncompared with {a.compare_ckpt} on the same test rows (top move = actual move):")
        for g in names:
            m = tg == g
            comp[g] = float((ctop[m] == label[m]).mean())
            clean = "" if g.startswith("heldout") else "   (not clean: may be in its training data)"
            print(f"  {g:20s} this {metrics[g]['top1']:6.1%}   compared {comp[g]:6.1%}   "
                  f"diff {100 * (metrics[g]['top1'] - comp[g]):+5.1f}{clean}")

    checks = []
    if "kakuna" in metrics:
        checks.append(("Kakuna test games: top move >= 50%", metrics["kakuna"]["top1"] >= 0.50))
    for g in ("heldout_mediumil", "heldout_alakazam"):
        if g in metrics:
            checks.append((f"{g}: >= Greedy baseline + 5 points",
                           metrics[g]["top1"] >= metrics[g]["greedy"] + 0.05))
    print()
    for text, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {text}")
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"groups": metrics, "checks": {t: bool(ok) for t, ok in checks},
                   "compare": {"ckpt": a.compare_ckpt, "top1": comp},
                   "config": {"hints": hints, "dropout": a.dropout, "weight_decay": a.weight_decay,
                              "kakuna_weight": a.kakuna_weight, "seed": a.seed},
                   "rows": {"fit": int(len(fit)), "validation": int(len(val)), "test": int(len(test))}}, f, indent=2)
    print(f"\nsaved {ckpt} and metrics.json ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()