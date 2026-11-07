"""Paired comparison of two engine head-to-head runs (battle_bot.h2h JSON files) on the same battles.

Each run stores one row per battle seed with the bot's result in both seats. Rows are paired by seed, so two runs with the
same --seed, --pairs and opponent are compared on identical battles. Output: each run's score with its 95% interval, and
the paired difference (A minus B, in points) with its interval.

    python scripts/engine_paired.py runs/phase4/engine_frozen_greedy_fixed.json runs/phase4/engine_final_greedy_fixed.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load(path: str) -> dict[int, float]:
    d = json.loads(Path(path).read_text())
    out = {}
    for r in d["pairs"]:
        out[int(r["seed"])] = (float(r["a_seat0"]) + float(r["a_seat1"])) / 2.0
    return out


def mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else math.nan
    return m, 1.96 * sd / math.sqrt(n)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", help="the run whose score is compared (e.g. the frozen bot)")
    ap.add_argument("b", help="the reference run (e.g. the split-spec bot)")
    args = ap.parse_args(argv)

    a, b = load(args.a), load(args.b)
    seeds = sorted(set(a) & set(b))
    if not seeds:
        raise SystemExit("no battles in common: the runs need the same --seed and --pairs")
    ma, ca = mean_ci([a[s] for s in seeds])
    mb, cb = mean_ci([b[s] for s in seeds])
    md, cd = mean_ci([a[s] - b[s] for s in seeds])
    print(f"A: {args.a}\n   {100 * ma:.1f}% ± {100 * ca:.1f} over {len(seeds)} pairs")
    print(f"B: {args.b}\n   {100 * mb:.1f}% ± {100 * cb:.1f} over {len(seeds)} pairs")
    print(f"A - B (paired on the same battles): {100 * md:+.1f} ± {100 * cd:.1f} points")


if __name__ == "__main__":
    main()
