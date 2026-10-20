"""Step 4: our house bot vs a Metamon agent, from the façade's results log.

    python -m bridge.eval_metamon ~/rc_vs_kakuna.jsonl --house RareCandy

Scores the house bot per format (win 1, tie 0.5, loss 0) with a 95% interval. Games played with
--teams mirror are also scored by pair: a pair's two games use the same two teams with sides swapped,
so team strength cancels; only complete pairs count, and that interval is over pairs.
"""
from __future__ import annotations

import argparse
import collections
import json
import math


def _summary(values):
    n = len(values)
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return n, m, 1.96 * math.sqrt(var / n)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--house", default="RareCandy")
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(args.results, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if args.house in (r["p1"], r["p2"])]
    errors = sum(bool(r.get("error")) for r in rows)
    by_fmt, pairs = collections.defaultdict(list), collections.defaultdict(dict)
    for r in rows:
        if r.get("error"):
            continue
        s = 0.5 if r["winner"] is None else float(r["winner"] == args.house)
        by_fmt[r["format"]].append(s)
        if r.get("assignment"):
            pairs[(r["format"], r["assignment"]["pair"])][r["assignment"]["swap"]] = s
    print(f"{len(rows)} games with {args.house} ({errors} with engine errors, excluded)")
    for fmt in sorted(by_fmt):
        n, m, ci = _summary(by_fmt[fmt])
        line = f"{fmt}: {args.house} scores {100 * m:.1f}% ± {100 * ci:.1f} over {n} games"
        full = [sum(p.values()) / 2 for (f, _), p in pairs.items() if f == fmt and len(p) == 2]
        if full:
            k, mp, cip = _summary(full)
            line += f"; by mirrored pair: {100 * mp:.1f}% ± {100 * cip:.1f} over {k} pairs"
        print(line)
    
    timed = [r for r in rows if r.get("house_decisions")]
    if timed:
        d = sum(r["house_decisions"] for r in timed)
        s = sum(r["house_seconds"] for r in timed)
        print(f"{args.house} thinking: {s / d:.2f} s per decision, {s / len(timed):.0f} s per game "
              f"({d / len(timed):.0f} decisions per game)")


if __name__ == "__main__":
    main()