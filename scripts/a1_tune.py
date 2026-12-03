#!/usr/bin/env python3
"""A1 tuning round (README section 16, Nov 9): a small grid over the four constants that drive the largest changes
in greedy_lt's choices (Substitute, Spikes, Curse; Rapid Spin is left at its default), scored head-to-head against plain
Greedy on a TUNING seed block (9,500,000), which is not the A1 evaluation block. The chosen values are then frozen into
heuristics/score.py and the override removed; the evaluation block is run again after that.

    python scripts/a1_tune.py --pairs 300 --workers 8

Each configuration is a separate battle_bot.h2h run with RC_A1_TUNE set to its JSON dict (workers inherit the environment).
The winner is the highest score for greedy_lt against greedy (ties go to the smaller constants). The full table is
written to runs/recheck/a1_tune.json. Only this round uses the override.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = {"W_SUBST": [20.0, 40.0], "W_HAZARD": [15.0, 25.0], "W_CURSE": [20.0, 40.0]}
TUNE_SEED = 9_500_000
OUT = ROOT / "runs/recheck/a1_tune"


def configs() -> list[dict[str, float]]:
    names = list(GRID)
    return [dict(zip(names, values)) for values in itertools.product(*(GRID[n] for n in names))]


def run_one(cfg: dict[str, float], pairs: int, workers: int) -> dict:
    tag = "_".join(f"{k.lower()}{int(v)}" for k, v in cfg.items())
    out = OUT / f"{tag}.json"
    if not out.exists():
        env = {**os.environ, "RC_A1_TUNE": json.dumps(cfg)}
        argv = [sys.executable, "-m", "battle_bot.h2h", "--a", "greedy_lt", "--b", "greedy", "--pairs", str(pairs),
                "--rule-set", "v2", "--random-rules-share", "0.5", "--workers", str(workers),
                "--seed", str(TUNE_SEED), "--json", str(out)]
        subprocess.run(argv, cwd=ROOT, env=env, check=True)
    summ = json.loads(out.read_text(encoding="utf-8"))["summary"]
    return {"config": cfg, "score": summ["score"], "ci": summ["ci"], "pairs": summ["pairs"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [run_one(c, a.pairs, a.workers) for c in configs()]
    rows.sort(key=lambda r: (-r["score"], sum(r["config"].values())))
    for r in rows:
        print(f"{100 * r['score']:5.1f}% +- {100 * r['ci']:.1f}   {r['config']}")
    best = rows[0]
    (ROOT / "runs/recheck/a1_tune.json").write_text(json.dumps({"best": best, "table": rows}, indent=1), encoding="utf-8")
    print(f"best: {best['config']}  (written to runs/recheck/a1_tune.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
