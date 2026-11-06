"""Paired comparison of one team arm between two team_eval runs (same seeds), with the decision rule.

Each team_eval run stores, per seed, the score of every arm. This compares the ``model`` arm of run A (the candidate)
with run B (the reference) on the seeds they share, and applies the project's rule: the screen (the first 200 seeds)
must be at least +3 points, the confirmation (the next 200) must be positive, and the pooled interval must be above 0.

    python scripts/compare_team_evals.py --candidate runs/team/eval_v2_search.json \\
        --reference runs/team/eval_v1_search.json --arm model
    python scripts/compare_team_evals.py --candidate runs/team/eval_v2_main_v2.json --reference runs/team/eval_v2_main_v2.json \\
        --arm model --reference-arm heuristic
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _rows(path: str, arm: str) -> dict[int, float]:
    data = json.loads(Path(path).read_text())
    return {int(r["seed"]): float(r[arm]) for r in data["rows"] if arm in r}


def _mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / max(1, n - 1)) ** 0.5
    return m, 1.96 * sd / math.sqrt(n)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--arm", default="model", help="the candidate's arm")
    ap.add_argument("--reference-arm", help="the reference's arm (default: the same as --arm)")
    ap.add_argument("--screen", type=int, default=200, help="seeds in the screen (the first ones)")
    ap.add_argument("--bar", type=float, default=3.0, help="screen bar, percentage points")
    a = ap.parse_args(argv)

    ref_arm = a.reference_arm or a.arm
    cand, ref = _rows(a.candidate, a.arm), _rows(a.reference, ref_arm)
    seeds = sorted(set(cand) & set(ref))
    if not seeds:
        raise SystemExit("no shared seeds between the two runs")
    diff = {s: cand[s] - ref[s] for s in seeds}
    first = seeds[0]
    screen = [diff[s] for s in seeds if s < first + a.screen]
    confirm = [diff[s] for s in seeds if s >= first + a.screen]

    def line(name, xs):
        if not xs:
            return f"  {name}: no seeds"
        m, c = _mean_ci(xs)
        return f"  {name}: {len(xs)} seeds, {100 * m:+.1f} +- {100 * c:.1f} points"

    print(f"candidate {a.candidate} ({a.arm}) vs reference {a.reference} ({ref_arm}): {len(seeds)} shared seeds")
    print(line("screen", screen))
    print(line("confirmation", confirm))
    pm, pc = _mean_ci([diff[s] for s in seeds])
    print(line("pooled", [diff[s] for s in seeds]))
    ok_screen = bool(screen) and _mean_ci(screen)[0] * 100 >= a.bar
    ok_confirm = bool(confirm) and _mean_ci(confirm)[0] > 0
    ok_pool = pm - pc > 0
    verdict = "ADOPT" if (ok_screen and ok_confirm and ok_pool) else "DO NOT ADOPT"
    print(f"  screen >= +{a.bar:g}: {ok_screen}; confirmation > 0: {ok_confirm}; pooled interval > 0: {ok_pool}")
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
