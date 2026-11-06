"""Decision for the replay prior and value (idea 1), with the project's rule.

The candidate (the frozen bot with the replay prior and value) and the frozen bot each play Kakuna on the same pairs:
the screen (pairs 0-199) and the confirmation (pairs 200-399). Adopt only if the screen gains at least +3 points, the
confirmation is positive, and the pooled 400-pair interval is above zero.

    python scripts/replay_prior_decision.py --cand-screen runs/bench/kakuna_vs_b_rp1_cand_scr_kall.jsonl \\
        --cand-confirm runs/bench/kakuna_vs_b_rp1_cand_con_kall.jsonl \\
        --frozen-screen runs/bench/kakuna_vs_b_rp1_frz_scr_kall.jsonl \\
        --frozen-confirm runs/bench/kakuna_vs_b_rp1_frz_con_kall.jsonl
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_compare import compare, load  # noqa: E402


def _points(res: dict) -> str:
    return f"{100 * res['diff']:+.1f} +- {100 * res['ci']:.1f} points over {res['pairs']} pairs"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cand-screen", required=True)
    ap.add_argument("--cand-confirm", required=True)
    ap.add_argument("--frozen-screen", required=True)
    ap.add_argument("--frozen-confirm", required=True)
    ap.add_argument("--bar", type=float, default=3.0, help="screen bar in points")
    a = ap.parse_args(argv)

    cand_s, cand_c = load(a.cand_screen), load(a.cand_confirm)
    frz_s, frz_c = load(a.frozen_screen), load(a.frozen_confirm)
    screen = compare(cand_s, frz_s)
    confirm = compare(cand_c, frz_c)
    pooled = compare({**cand_s, **cand_c}, {**frz_s, **frz_c})

    ok_screen = screen["pairs"] > 0 and 100 * screen["diff"] >= a.bar
    ok_confirm = confirm["pairs"] > 0 and confirm["diff"] > 0
    ok_pool = pooled["pairs"] > 0 and not math.isnan(pooled["ci"]) and pooled["diff"] - pooled["ci"] > 0
    print(f"screen (pairs 0-199):      candidate {_points(screen)}")
    print(f"confirmation (200-399):    candidate {_points(confirm)}")
    print(f"pooled:                    candidate {_points(pooled)}")
    print(f"screen >= +{a.bar:g}: {ok_screen}; confirmation > 0: {ok_confirm}; pooled interval > 0: {ok_pool}")
    print("verdict: " + ("ADOPT" if ok_screen and ok_confirm and ok_pool else "DO NOT ADOPT"))


if __name__ == "__main__":
    main()
