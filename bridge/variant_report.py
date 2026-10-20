"""Opponent-model experiment: search variants vs Kakuna, compared pair by pair with the sweep's baseline.

    python -m bridge.variant_report --baseline ~/rules/kakuna_vs_rarecandy_k0.jsonl ~/rules/kakuna_vs_rarecandy_kall.jsonl \\
        --variants ~/variants/*.jsonl

Each variant played the sweep's first pairs at some k with the same rules, teams and battle seeds as the baseline run
at that k, so the difference is taken pair by pair, over the pairs complete in both: most of the team and rule luck
cancels. Scores are our bot's (the second seat's) by mirrored pair; thinking time is per decision.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path


def load(path: str):
    """(k, {pair: our pair score}, seconds per decision or None)."""
    pairs, k, seconds, decisions = collections.defaultdict(dict), None, 0.0, 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        a = r.get("assignment") or {}
        if "k" not in a or r.get("error"):
            continue
        k = str(a["k"])
        pairs[a["pair"]][a["swap"]] = 0.5 if r["winner"] is None else float(r["winner"] == r["p2"])
        seconds += r.get("house_seconds", 0.0)
        decisions += r.get("house_decisions", 0)
    scores = {p: (v[0] + v[1]) / 2 for p, v in pairs.items() if len(v) == 2}
    return k, scores, (seconds / decisions if decisions else None)


def _mean_ci(values):
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return m, 1.96 * math.sqrt(var / n)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", nargs="+", required=True, help="the sweep's RareCandy-vs-Kakuna files")
    ap.add_argument("--variants", nargs="+", required=True)
    args = ap.parse_args(argv)
    baselines = {}
    for path in args.baseline:
        k, scores, spd = load(path)
        if k is not None:
            baselines[k] = (Path(path).stem, scores, spd)
    print(f"{'run':34s} {'k':>4s} {'pairs':>6s} {'score %':>14s}   {'Δ vs baseline, same pairs':>34s}   s/decision")
    for k, (name, scores, spd) in sorted(baselines.items()):
        m, ci = _mean_ci(list(scores.values()))
        print(f"{name:34s} {k:>4s} {len(scores):6d} {100 * m:6.1f} ± {100 * ci:4.1f}   {'(baseline)':>34s}   "
              f"{spd:.2f}" if spd else "")
    for path in sorted(args.variants):
        k, scores, spd = load(path)
        if k is None:
            continue
        m, ci = _mean_ci(list(scores.values()))
        delta = "(no baseline at this k)"
        if k in baselines:
            base = baselines[k][1]
            common = sorted(set(scores) & set(base))
            dm, dci = _mean_ci([scores[p] - base[p] for p in common])
            bm, _ = _mean_ci([base[p] for p in common])
            delta = f"{100 * dm:+5.1f} ± {100 * dci:4.1f} (baseline {100 * bm:4.1f}, {len(common)})"
        print(f"{Path(path).stem:34s} {k:>4s} {len(scores):6d} {100 * m:6.1f} ± {100 * ci:4.1f}   {delta:>34s}   "
              + (f"{spd:.2f}" if spd else ""))


if __name__ == "__main__":
    main()