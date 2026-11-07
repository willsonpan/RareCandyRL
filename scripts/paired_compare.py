"""Paired comparison of two runs that played the same games (same pair, swap and rule setting).

    python scripts/paired_compare.py runs/bench/kakuna_vs_b_p1_base_k0.jsonl runs/bench/kakuna_vs_b_p1_l2_k0.jsonl
    python scripts/paired_compare.py --our-seat p1 engine_new.jsonl engine_old.jsonl   # RareCandy in seat p1

"Ours" is the bot in seat p2 by default (Kakuna runs: Kakuna is p1, our bot is p2). Engine files from
bridge.rule_sweep local put RareCandy in p1 when run with --names RareCandy,Greedy, so use --our-seat p1 there.
Pairs complete in both files are compared pair by pair (the mean of the pair's two games), with a 95% interval.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repo root, for battle_bot / engine (--cv)


def load(path: str, seat: str = "p2") -> dict[tuple[str, int, int], float]:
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
            if r.get("error") or "pair" not in a or seat not in r:
                continue
            out[(str(a.get("k", "0")), int(a["pair"]), int(a["swap"]))] = \
                0.5 if r.get("winner") is None else float(r["winner"] == r[seat])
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


def load_pregame_gap(path: str, dex) -> dict[tuple[str, int], float]:
    """(k, pair) -> pre-game team-strength gap, from the swap-0 record of each pair (the two teams of a pair are the
    same in both swaps, so one record per pair is enough). Records without a species list are skipped."""
    from battle_bot.control_variate import pregame_gap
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
            if r.get("error") or "pair" not in a or int(a.get("swap", -1)) != 0 or "species" not in r:
                continue
            out[(str(a.get("k", "0")), int(a["pair"]))] = pregame_gap(r, dex)
    return out


def compare_cv(new_path: str, old_path: str, seat: str) -> dict | None:
    """Regression-adjusted comparison with the pre-game team-strength covariate (battle_bot/control_variate.py)."""
    from battle_bot.control_variate import control_variate
    from engine import Dex
    dex = Dex.load()
    new, old = load(new_path, seat), load(old_path, seat)
    gap = load_pregame_gap(new_path, dex)
    pairs = sorted({(k, p) for (k, p, _s) in new} & {(k, p) for (k, p, _s) in old} & set(gap))
    pairs = [kp for kp in pairs if all((kp[0], kp[1], s) in new and (kp[0], kp[1], s) in old for s in (0, 1))]
    if len(pairs) < 3:
        return None
    diffs = [((new[(k, p, 0)] + new[(k, p, 1)]) - (old[(k, p, 0)] + old[(k, p, 1)])) / 2 for k, p in pairs]
    xs = [gap[kp] for kp in pairs]
    return control_variate(diffs, xs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("--our-seat", choices=("p1", "p2"), default="p2",
                    help="the seat whose score is reported (default p2: Kakuna runs)")
    ap.add_argument("--cv", action="store_true",
                    help="also print the control-variate estimate (pre-game team-strength covariate)")
    a = ap.parse_args(argv)
    for p in (a.new, a.old):
        if not os.path.exists(os.path.expanduser(p)):
            print(f"not found: {p}")
            return 1
    r = compare(load(a.new, a.our_seat), load(a.old, a.our_seat))
    if not r["pairs"]:
        print("no common complete pairs")
        return 1
    verdict = ("better" if r["diff"] - r["ci"] > 0 else "worse" if r["diff"] + r["ci"] < 0
               else "no clear difference")
    print(f"{os.path.basename(a.new)} vs {os.path.basename(a.old)}: {r['pairs']} common pairs; "
          f"{100 * r['new']:.1f}% vs {100 * r['old']:.1f}%; paired difference {100 * r['diff']:+.1f} ± "
          f"{100 * r['ci']:.1f} points -> {verdict}")
    if a.cv:
        c = compare_cv(a.new, a.old, a.our_seat)
        if c is None:
            print("control variate: not enough pairs with a species list (needs swap-0 records)")
        else:
            print(f"  control variate (pre-game team-strength gap): {c['pairs']} pairs; adjusted difference "
                  f"{100 * c['adj_diff']:+.1f} ± {100 * c['adj_ci95']:.1f} (unadjusted ± {100 * c['ci95']:.1f}); "
                  f"covariate explains {100 * c['r2']:.1f}% of the pair variance")
    return 0


if __name__ == "__main__":
    sys.exit(main())