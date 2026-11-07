"""Step-6 kill switch: do the oracle's action values change when OUR continuation is played by the search?

    python -m battle_bot.continuation_check --bench data/qbench/v1 --shards 15 --policy fast --workers 10 --json runs/cc_fast.json
    python -m battle_bot.continuation_check --bench data/qbench/v1 --shards 15 --policy greedy --workers 10 --json runs/cc_greedy.json

QBench's labels are "this action, then Greedy for both sides" (32 rollouts). Here every action of each position is
played out again on 2 x --rollouts common seeds, our side continuing with --policy (a search spec such as fast or
sharp:checkpoints/vq100k.pt; "greedy" gives the noise floor), the opponent still Greedy. The seeds are split into two
independent halves: half A picks the best action under the new continuation, half B measures it, so the regret is not
inflated by picking a lucky maximum.
    changed   share of positions where half A's best action differs from the stored label's best
    regret    mean of q_B(best_A) - q_B(best_label): what acting on Greedy-continuation values costs once our
              continuation improves
If the fast numbers are within noise of the greedy ones, V^Greedy is already what step 6 would learn: skip step 6.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np

from .oracle import oracle_q
from .records import action_from_list, read_shard, replay, shard_paths
from .search import config_from_spec, search_action


def _job(job: tuple) -> list[dict]:
    path, spec, rollouts = job
    cfg = None if spec == "greedy" else config_from_spec(spec)
    out = []
    for rec in read_shard(path):
        wanted = {lab["step"] for lab in rec.labels}
        positions = {}
        for step, b in replay(rec):
            if step in wanted:
                positions[step] = b.clone()
            if len(positions) == len(wanted):
                break
        for lab in rec.labels:
            b, side = positions[lab["step"]], lab["side"]
            actions = [action_from_list(x) for x in lab["actions"]]
            prng = random.Random(rec.seed * 31 + lab["step"])
            policy = None
            if cfg is not None:
                def policy(battle, s, cfg=cfg, prng=prng):
                    return search_action(battle, s, cfg, seed=prng.randrange(2 ** 31), rng=prng)[0]
            t0 = time.perf_counter()
            res = oracle_q(b, side, actions, rollouts=2 * rollouts, seed=rec.seed * 17 + lab["step"],
                           our_policy=policy)
            vals = np.asarray(res.values, dtype=np.float64)
            qa, qb = vals[:, :rollouts].mean(1), vals[:, rollouts:].mean(1)
            old, new = int(np.argmax(lab["q"])), int(np.argmax(qa))
            out.append({"key": rec.seed, "step": lab["step"], "actions": len(actions), "changed": bool(old != new),
                        "regret": float(qb[new] - qb[old]), "capped": res.capped,
                        "seconds": time.perf_counter() - t0,
                        "label_q": [float(x) for x in lab["q"]], "new_q": [float(x) for x in vals.mean(1)],})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Step-6 kill switch: Greedy-continuation labels vs an improved continuation")
    p.add_argument("--bench", default="data/qbench/v1")
    p.add_argument("--shards", type=int, default=15, help="first N shards (QBench shards hold 20 positions)")
    p.add_argument("--policy", default="fast", help="our continuation: a search spec, or greedy for the noise floor")
    p.add_argument("--rollouts", type=int, default=4, help="rollouts per half (twice as many in total)")
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    if a.policy != "greedy":
        config_from_spec(a.policy)                       # fail early on a typo
    jobs = [(str(s), a.policy, a.rollouts) for s in shard_paths(a.bench)[: a.shards]]
    t0, results = time.time(), []
    if a.workers <= 1:
        for job in jobs:
            results += _job(job)
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for k, part in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
                results += part
                print(f"{k}/{len(jobs)} shards, {len(results)} positions, {time.time() - t0:.0f}s", flush=True)
    if not results:
        raise SystemExit("no positions")
    ch = np.array([r["changed"] for r in results], dtype=np.float64)
    rg = np.array([r["regret"] for r in results])
    n = len(results)
    ci = (lambda x: float(1.96 * x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0)
    s = {"policy": a.policy, "positions": n, "rollouts_per_half": a.rollouts, "changed": float(ch.mean()),
         "changed_ci95": ci(ch), "regret": float(rg.mean()), "regret_ci95": ci(rg),
         "seconds_per_position": float(np.mean([r["seconds"] for r in results]))}
    print(f"continuation {a.policy}: best action changed on {s['changed']:.1%} +- {s['changed_ci95']:.1%} of {n} "
          f"positions; regret of the Greedy-label choice {s['regret']:+.4f} +- {s['regret_ci95']:.4f}; "
          f"{s['seconds_per_position']:.1f} s per position")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({**s, "per_position": results}, indent=1))


if __name__ == "__main__":
    main()