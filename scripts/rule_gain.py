"""Which rule changes help or hurt each bot: a regression of the game score on the rules changed (random-rules runs).

    python scripts/rule_gain.py --run step5a=runs/bench/kakuna_vs_b_step5a_kall.jsonl \\
        baseline=runs/metamon/rules/kakuna_vs_rarecandy_kall.jsonl --compare step5a baseline

Score: seat p2's (win 1, tie 0.5, loss 0); every row of a random-rules run lists its changed rules
(assignment.changed). Per run: score = intercept + one effect per rule, fitted by least squares; a rule's effect is
the change in the score when that rule is changed, in percentage points with a 95% interval. --compare A B adds A's
effect minus B's: the rules where A's edge over B grows (rule-aware gains) or shrinks (where to work next).
Rules changed in fewer than --min-games games of the first run are left out.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def load(path: str) -> list[tuple[float, list[str]]]:
    rows = []
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("error") or "p2" not in r:
                continue
            a = r.get("assignment") or {}
            s = 0.5 if r.get("winner") is None else float(r["winner"] == r["p2"])
            rows.append((s, sorted((a.get("changed") or {}).keys())))
    return rows


def fit(rows: list[tuple[float, list[str]]], keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(coefficients, standard errors): intercept first, then one per key."""
    idx = {k: i for i, k in enumerate(keys)}
    X = np.zeros((len(rows), 1 + len(keys)))
    X[:, 0] = 1.0
    y = np.zeros(len(rows))
    for i, (s, changed) in enumerate(rows):
        y[i] = s
        for k in changed:
            if k in idx:
                X[i, 1 + idx[k]] = 1.0
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = max(1, len(rows) - X.shape[1])
    s2 = float(((y - X @ beta) ** 2).sum()) / dof
    se = np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(X.T @ X)), 0.0, None))
    return beta, se


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True, help="name=path of a random-rules results file")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None)
    ap.add_argument("--min-games", type=int, default=20)
    a = ap.parse_args(argv)
    runs = {}
    for item in a.run:
        name, _, path = item.partition("=")
        if not path or not os.path.exists(os.path.expanduser(path)):
            print(f"skipped {item!r}: file not found")
            continue
        runs[name] = load(path)
    if not runs:
        raise SystemExit("no runs to analyse")
    first = next(iter(runs.values()))
    counts: dict[str, int] = {}
    for _, changed in first:
        for k in changed:
            counts[k] = counts.get(k, 0) + 1
    keys = sorted(k for k, c in counts.items() if a.min_games <= c < len(first))
    fits = {name: fit(rows, keys) for name, rows in runs.items()}
    print("mean score: " + ", ".join(f"{n} {100 * np.mean([s for s, _ in r]):.1f}% ({len(r)} games)"
                                     for n, r in runs.items()))
    print(f"{len(keys)} rules changed in >= {a.min_games} games; effect of changing each rule, points [95% CI]\n")
    cols = list(runs)
    diff = None
    if a.compare and all(x in fits for x in a.compare):
        (ba, sa), (bb, sb) = fits[a.compare[0]], fits[a.compare[1]]
        diff = (ba - bb, np.sqrt(sa ** 2 + sb ** 2))
    order = sorted(range(len(keys)), key=lambda i: -(diff[0][1 + i] if diff else fits[cols[0]][0][1 + i]))
    head = f"{'rule':26s} {'games':>5s} " + " ".join(f"{c[:14]:>16s}" for c in cols)
    if diff:
        head += f" {(a.compare[0] + ' - ' + a.compare[1])[:24]:>26s}"
    print(head)
    for i in order:
        line = f"{keys[i]:26s} {counts[keys[i]]:5d} "
        line += " ".join(f"{100 * fits[c][0][1 + i]:+7.1f} ± {196 * fits[c][1][1 + i]:5.1f}" for c in cols)
        if diff:
            line += f" {100 * diff[0][1 + i]:+15.1f} ± {196 * diff[1][1 + i]:5.1f}"
        print(line)


if __name__ == "__main__":
    main()