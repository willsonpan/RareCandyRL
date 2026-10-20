"""Candidate coverage: how much of the best action's value does Greedy's top-N list keep?

The search only plays Greedy's top ``candidates`` actions (search.py). For each QBench position (oracle values of
every legal action, Greedy continuation) this asks, for each N:
  * coverage_N   the share of positions whose best action is in Greedy's top N;
  * loss_N       the mean oracle value lost by restricting to the top N (best overall - best inside the top N).
Read-only: it uses the existing QBench shards and needs no games.

    python scripts/candidate_coverage.py --bench data/qbench/v1 --json runs/2_search/candidate_coverage_v1.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battle_bot.records import action_from_list, read_shard, replay, shard_paths
from engine import observe
from heuristics.score import score_legal_actions

NS = (1, 2, 3, 4, 6, 8, 10, 15)


def position_rows(bench: str, max_shards: int = 0):
    """One row per labelled position: (best action's rank in Greedy's order, oracle loss of each top-N cut)."""
    shards = shard_paths(bench)
    if max_shards:
        shards = shards[:max_shards]
    for path in shards:
        for rec in read_shard(path):
            wanted = {lab["step"]: lab for lab in rec.labels}
            last = max(wanted, default=-1)
            for step, battle in replay(rec):
                if step > last:
                    break
                if step not in wanted:
                    continue
                for lab in (x for x in rec.labels if x["step"] == step):
                    side = lab["side"]
                    actions = [action_from_list(x) for x in lab["actions"]]
                    q = np.asarray(lab["q"], dtype=np.float64)
                    req = battle.request(side)
                    scored = score_legal_actions(observe(battle, side), req, battle.dex, mode="greedy",
                                                 rules=battle.rules)
                    order = [a for a, _ in sorted(scored, key=lambda t: -t[1])]
                    if any(a not in actions for a in order[:max(NS)]):
                        continue                              # labels and request disagree: skip, do not guess
                    ranked = [actions.index(a) for a in order]
                    best = int(q.argmax())
                    rank = ranked.index(best) + 1
                    loss = {n: float(q.max() - max(q[i] for i in ranked[:n])) for n in NS}
                    yield rank, loss


def _mean_ci(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return float(x.mean()) if len(x) else math.nan, 0.0
    return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="data/qbench/v1")
    ap.add_argument("--max-shards", type=int, default=0, help="0 = all shards")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    ranks, losses = [], {n: [] for n in NS}
    for rank, loss in position_rows(a.bench, a.max_shards):
        ranks.append(rank)
        for n in NS:
            losses[n].append(loss[n])
    if not ranks:
        raise SystemExit("no positions read")
    ranks = np.asarray(ranks)
    summary = {"positions": len(ranks), "best_rank_median": float(np.median(ranks)), "rows": {}}
    print(f"{len(ranks)} positions; the best action is ranked by Greedy at a median of {np.median(ranks):.0f}")
    print(f"{'top N':>6s} {'best in top N':>15s} {'oracle value lost':>22s}")
    for n in NS:
        cov = float(np.mean(ranks <= n))
        m, ci = _mean_ci(np.asarray(losses[n]))
        summary["rows"][n] = {"coverage": cov, "loss": m, "loss_ci": ci}
        print(f"{n:6d} {100 * cov:14.1f}% {m:12.4f} ± {ci:.4f}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
