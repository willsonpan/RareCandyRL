"""The random-rules sweep at a glance: every matchup's score by number of changed rules.

    python -m bridge.sweep_report ~/rules/*.jsonl

Each matchup scores its second seat (the façade's house player; RareCandy in the engine-only runs) against the
first, by mirrored pair (win 1, tie 0.5), with a 95% interval: e.g. 'RareCandy vs Kakuna', 'Greedy vs Kakuna',
'RareCandy vs Greedy'. Games with engine errors are counted and excluded; only complete pairs are scored.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re


def _mean_ci(values):
    n = len(values)
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return m, 1.96 * math.sqrt(var / n)


def _k_order(k: str):
    return (k == "all", int(k) if k.isdigit() else 0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    pairs = collections.defaultdict(dict)          # (matchup, k, pair) -> {swap: score of seat p2}
    errors = collections.Counter()
    for path in args.files:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            a = r.get("assignment") or {}
            if "k" not in a:
                continue                           # not a sweep game
            opponent = re.sub(r"MM\d*$", "", r["p1"])
            matchup = f"{r['p2']} vs {opponent}"
            if r.get("error"):
                errors[matchup] += 1
                continue
            score = 0.5 if r["winner"] is None else float(r["winner"] == r["p2"])
            pairs[(matchup, str(a["k"]), a["pair"])][a["swap"]] = score
    table = collections.defaultdict(dict)          # matchup -> k -> pair scores
    for (matchup, k, _), p in pairs.items():
        if len(p) == 2:
            table[matchup].setdefault(k, []).append((p[0] + p[1]) / 2)
    matchups = sorted(table)
    ks = sorted({k for m in matchups for k in table[m]}, key=_k_order)
    width = 26
    print("k".ljust(5) + "".join(m.ljust(width) for m in matchups))
    for k in ks:
        cells = []
        for m in matchups:
            scores = table[m].get(k)
            if scores:
                mean, ci = _mean_ci(scores)
                cells.append(f"{100 * mean:5.1f} ± {100 * ci:4.1f} ({len(scores)})".ljust(width))
            else:
                cells.append("—".ljust(width))
        print(k.ljust(5) + "".join(cells))
    print("(score of the first-named side, %, by mirrored pair; pairs in brackets)")
    if errors:
        print("games with engine errors, excluded:", dict(errors))


if __name__ == "__main__":
    main()