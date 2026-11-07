"""Which rule changes hurt Kakuna? A regression over the random-rules sweep.

    python -m bridge.rule_effects runs/metamon/rules/*.jsonl            # one effect per rule
    python -m bridge.rule_effects runs/metamon/rules/*.jsonl --groups   # per changed rule, by rule group

Every complete mirrored pair of every k is one observation per matchup: the second seat's score (mean of its two
games) and the set of rules the pair changed. A linear model, score = base + sum of effects of the changed rules, is
fitted by least squares with robust (HC1) standard errors. An effect is the change in the second seat's score, in
points, when that rule differs from Gen 3 OU, with the other changes held fixed. All matchups played the same pairs,
so their effects line up rule by rule:
    Greedy vs Kakuna      Greedy reads the rules, Kakuna does not: the clearest view of what hurts Kakuna
    RareCandy vs Kakuna   the same for our bot
    RareCandy vs Greedy   the control: both read the rules
With about 1,000 pairs per matchup, an effect needs roughly 7 points to stand out (marked *).
"""
from __future__ import annotations

import argparse
import collections
import json
import re

import numpy as np

SORT_BY = "Greedy vs Kakuna"


def load(files) -> dict:
    """matchup -> list of (changed rule keys, pair score of the second seat)."""
    pairs = collections.defaultdict(dict)
    for path in files:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            a = r.get("assignment") or {}
            if "k" not in a or r.get("error"):
                continue
            opponent = re.sub(r"MM\d*$", "", r["p1"])
            matchup = f"{r['p2']} vs {opponent}"
            score = 0.5 if r["winner"] is None else float(r["winner"] == r["p2"])
            entry = pairs[matchup].setdefault((str(a["k"]), a["pair"]),
                                              [tuple(sorted(a.get("changed") or {})), {}])
            entry[1][a["swap"]] = score
    return {m: [(changed, (s[0] + s[1]) / 2) for changed, s in entries.values() if len(s) == 2]
            for m, entries in pairs.items()}


def fit(rows, columns, value_of):
    """Least squares with HC1 robust standard errors; index 0 is the intercept."""
    X = np.array([[1.0] + [value_of(changed, c) for c in columns] for changed, _ in rows])
    y = np.array([score for _, score in rows])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    n, p = X.shape
    bread = np.linalg.pinv(X.T @ X)
    meat = (X * (e ** 2)[:, None]).T @ X
    cov = bread @ meat @ bread * n / max(1, n - p)
    return beta, np.sqrt(np.clip(np.diag(cov), 0.0, None))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--groups", action="store_true", help="one effect per rule group (per changed rule in it)")
    ap.add_argument("--min-changes", type=int, default=15, help="leave out rules changed in fewer pairs")
    args = ap.parse_args(argv)
    data = load(args.files)
    if not data:
        raise SystemExit("no sweep games in these files")
    matchups = sorted(data, key=lambda m: (m != SORT_BY, m))
    counts = collections.Counter(key for changed, _ in data[matchups[0]] for key in changed)

    if args.groups:
        from engine.rules import FIELD_MAP
        group_of = {key: FIELD_MAP[key].group for key in counts if key in FIELD_MAP}
        columns = sorted(set(group_of.values()))
        value_of = lambda changed, g: float(sum(1 for key in changed if group_of.get(key) == g))
        exposure = lambda c: sum(n for key, n in counts.items() if group_of.get(key) == c)
    else:
        columns = sorted(key for key, n in counts.items() if n >= args.min_changes)
        value_of = lambda changed, c: 1.0 if c in changed else 0.0
        exposure = lambda c: counts[c]

    fits = {m: fit(data[m], columns, value_of) for m in matchups}
    for m in matchups:
        beta, se = fits[m]
        print(f"{m}: {len(data[m])} pairs; fitted score with no rule changed {100 * beta[0]:.1f}% "
              f"± {196 * se[0]:.1f}")
    print()
    rows = [(c, [(fits[m][0][j], fits[m][1][j]) for m in matchups]) for j, c in enumerate(columns, start=1)]
    rows.sort(key=lambda r: -r[1][0][0])
    width = 22
    print(f"{'group' if args.groups else 'rule changed':28s}{'pairs':>6s}  " + "".join(m.ljust(width) for m in matchups))
    for c, effects in rows:
        cells = "".join(f"{100 * b:+6.1f} ± {196 * s:4.1f}{'*' if abs(b) > 1.96 * s else ' '}".ljust(width)
                        for b, s in effects)
        print(f"{c:28s}{exposure(c):6d}  {cells}")
    print("\npoints of the first-named side's score; * = 95% interval excludes 0"
          + ("; per changed rule in the group" if args.groups else ""))


if __name__ == "__main__":
    main()