"""Summarise the adaptive bot's belief logs (RARECANDY_BELIEF_LOG): which player type it settled on, and how fast.

    python scripts/belief_report.py runs/step2_greedy/belief.jsonl runs/step2_maxdamage/belief.jsonl
Each argument is a belief log: a merged belief.jsonl, or the path given to RARECANDY_BELIEF_LOG whose per-process
files <path>.<pid> are read together.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict


def load(prefix: str) -> dict[str, list[dict]]:
    games: dict[str, list[dict]] = defaultdict(list)
    # the merged file (if any) and the per-process shards <prefix>.<pid> (what RARECANDY_BELIEF_LOG writes)
    paths = ([prefix] if os.path.isfile(prefix) else []) + sorted(glob.glob(glob.escape(prefix) + ".*"))
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                games[r["game"]].append(r)
    return games


def summarize(prefix: str) -> None:
    games = load(prefix)
    if not games:
        print(f"\n{prefix}: no belief rows (was RARECANDY_BELIEF_LOG set to this path?)")
        return
    rows_by_game = list(games.values())
    types = rows_by_game[0][0]["types"]
    final = [rows[-1]["w"] for rows in rows_by_game]
    top = [max(range(len(types)), key=lambda i: w[i]) for w in final]
    decisions = sum(rows[-1]["decisions"] for rows in rows_by_game)
    v_share = sum(rows[-1]["v_decisions"] for rows in rows_by_game) / max(1, decisions)
    updates = statistics.mean(len(rows) for rows in rows_by_game)
    print(f"\n{prefix}: {len(rows_by_game)} games, {updates:.1f} belief updates per game, "
          f"V leaf on {v_share:.0%} of decisions")
    print(f"  {'type':10s} {'mean final w':>12s} {'top in':>8s} {'reached 0.8':>12s} {'median updates':>15s}")
    for i, t in enumerate(types):
        mine = [rows for rows, k in zip(rows_by_game, top) if k == i]
        reach = [next((j + 1 for j, r in enumerate(rows) if r["w"][i] >= 0.8), None) for rows in mine]
        hit = [x for x in reach if x is not None]
        med = f"{statistics.median(hit):.0f}" if hit else "-"
        share = f"{len(hit) / len(mine):.0%}" if mine else "-"
        print(f"  {t:10s} {statistics.mean(w[i] for w in final):12.2f} {len(mine) / len(final):8.0%} "
              f"{share:>12s} {med:>15s}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="RARECANDY_BELIEF_LOG paths")
    for prefix in ap.parse_args(argv).logs:
        summarize(prefix)


if __name__ == "__main__":
    main()