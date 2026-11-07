#!/usr/bin/env python3
"""Greedy regression ladder: each rung's score against Greedy, and the paired step between rungs.

Rungs (pace/greedy_ablation.slurm explains each one): original -> forced -> belief -> human -> final.
Reads the engine JSONs written by battle_bot.h2h in runs/phase4 (engine_<rung>_greedy_<rules>.json). A pair's score is
the mean of its two games (1 win, 0.5 tie, 0 loss, from the bot's side). Steps are paired by seed, with a 95% interval
(1.96 x sd / sqrt(n) over the pair differences).

    python scripts/greedy_ablation_report.py [--phase4 runs/phase4]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNGS = [("original", "orig"), ("forced", "abl_forced"), ("belief", "abl_belief"), ("human", "abl_human"),
         ("final", "final")]
RULES = ["fixed", "v1", "v2"]


def load(path: Path) -> dict[int, float]:
    """seed -> pair score for the bot (a), from one engine JSON."""
    d = json.loads(path.read_text(encoding="utf-8"))
    return {p["seed"]: (p["a_seat0"] + p["a_seat1"]) / 2 for p in d["pairs"]}


def mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def paired(a: dict[int, float], b: dict[int, float]) -> tuple[float, float, int]:
    """a minus b over the seeds both have: (mean, 95% half-width, n)."""
    seeds = sorted(set(a) & set(b))
    m, ci = mean_ci([a[s] - b[s] for s in seeds])
    return m, ci, len(seeds)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase4", default=str(ROOT / "runs" / "phase4"))
    a = ap.parse_args()
    d = Path(a.phase4)

    for rules in RULES:
        print(f"== {rules} rules, Greedy, pairs in brackets")
        scores: dict[str, dict[int, float]] = {}
        for label, key in RUNGS:
            path = d / f"engine_{key}_greedy_{rules}.json"
            if not path.exists():
                print(f"  {label:<9} MISSING ({path.name})")
                continue
            scores[label] = load(path)
            m, ci = mean_ci(list(scores[label].values()))
            print(f"  {label:<9} {100 * m:5.1f}% ± {100 * ci:.1f} [{len(scores[label])}]")
        present = [label for label, _ in RUNGS if label in scores]
        for prev, cur in zip(present, present[1:]):
            m, ci, n = paired(scores[cur], scores[prev])
            print(f"  step {prev} -> {cur:<9} {100 * m:+6.1f} ± {100 * ci:.1f} points over {n} pairs")
        if "original" in scores and "final" in scores:
            m, ci, n = paired(scores["final"], scores["original"])
            print(f"  total original -> final {100 * m:+6.1f} ± {100 * ci:.1f} points over {n} pairs")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
