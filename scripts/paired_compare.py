"""Paired comparison of two runs that played the same games (same pair, swap and rule setting): seat p2's score.

    python scripts/paired_compare.py ~/bench/kakuna_vs_b_step5c_k0.jsonl ~/bench/kakuna_vs_b_step5a_k0.jsonl

Pairs complete in both files are compared pair by pair (the mean of the pair's two games), with a 95% interval.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys


def load(path: str) -> dict[tuple[str, int, int], float]:
    out = {}
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            a = r.get("assignment") or {}
            if r.get("error") or "pair" not in a or "p2" not in r:
                continue
            out[(str(a.get("k", "0")), int(a["pair"]), int(a["swap"]))] = \
                0.5 if r.get("winner") is None else float(r["winner"] == r["p2"])
    return out


def compare(new: dict, old: dict) -> dict:
    pairs = sorted({(k, p) for (k, p, _s) in new} & {(k, p) for (k, p, _s) in old})
    pairs = [kp for kp in pairs if all((kp[0], kp[1], s) in new and (kp[0], kp[1], s) in old for s in (0, 1))]
    diffs = [((new[(k, p, 0)] + new[(k, p, 1)]) - (old[(k, p, 0)] + old[(k, p, 1)])) / 2 for k, p in pairs]
    n = len(diffs)
    mean_new = sum((new[(k, p, 0)] + new[(k, p, 1)]) / 2 for k, p in pairs) / max(1, n)
    mean_old = sum((old[(k, p, 0)] + old[(k, p, 1)]) / 2 for k, p in pairs) / max(1, n)
    m = sum(diffs) / max(1, n)
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (n - 1)) if n > 1 else math.nan
    return {"pairs": n, "new": mean_new, "old": mean_old, "diff": m, "ci": 1.96 * sd / math.sqrt(n) if n > 1 else math.nan}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new")
    ap.add_argument("old")
    a = ap.parse_args(argv)
    for p in (a.new, a.old):
        if not os.path.exists(os.path.expanduser(p)):
            print(f"not found: {p}")
            return 1
    r = compare(load(a.new), load(a.old))
    if not r["pairs"]:
        print("no common complete pairs")
        return 1
    verdict = ("better" if r["diff"] - r["ci"] > 0 else "worse" if r["diff"] + r["ci"] < 0
               else "no clear difference")
    print(f"{os.path.basename(a.new)} vs {os.path.basename(a.old)}: {r['pairs']} common pairs; "
          f"{100 * r['new']:.1f}% vs {100 * r['old']:.1f}%; paired difference {100 * r['diff']:+.1f} ± "
          f"{100 * r['ci']:.1f} points -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())