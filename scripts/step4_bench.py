"""Step 4 speed check: the opponent model called the way the search would call it, one CPU thread (like a worker).

    python scripts/step4_bench.py --ckpt runs/step4/opp_v1/opp_model.pt \\
        --old-student /home/huyic/probe/phase2/learn_v4_seed4/student_v1.pt

Prints time per batch and per position (features vs network), the old student's time per call, and what one `sharp`
decision would cost: rollouts x (1 + candidates x depth) = 104 opponent calls, one at a time, or in lockstep batches
(8 root replies, then 48 positions per rollout step).
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def positions(n: int):
    from battle_bot.search import base_action
    from bridge.rule_sweep import RuleSweep
    sweep, rng, out, p = RuleSweep("0", 8_500_000), random.Random(0), [], 0
    while len(out) < n:
        b, _ = sweep.build(p, 0, battle_seed=8_590_000 + p, max_turns=1000)
        for _ in range(rng.randint(0, 25)):
            if b.ended:
                break
            b.step({s: x for s in (0, 1) if (x := base_action(b, s, "greedy", rng)) is not None})
        p += 1
        for side in (1, 0):
            req = b.request(side)
            if not b.ended and req.kind not in ("wait", "end") and len(req.actions) > 1:
                out.append((b, side))
                break
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--old-student", default=None)
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from battle_bot.opp_model import OpponentModel
    items = positions(48)
    model = OpponentModel(a.ckpt)
    rng = random.Random(1)
    model.distributions(items[:4], rng)                       # warm-up
    per_pos = {}
    print(f"{'batch':>5s} {'ms/batch':>9s} {'ms/position':>11s} {'features':>9s} {'network':>8s}")
    for size in (1, 8, 48):
        model.feature_seconds = model.forward_seconds = 0.0
        t0 = time.perf_counter()
        for r in range(a.reps):
            model.distributions(items[:size] if size < 48 else items, rng)
        total = (time.perf_counter() - t0) / a.reps
        per_pos[size] = total / size
        print(f"{size:5d} {total * 1000:9.1f} {total / size * 1000:11.2f} "
              f"{model.feature_seconds / a.reps * 1000:9.1f} {model.forward_seconds / a.reps * 1000:8.1f}")
    one_by_one = 104 * per_pos[1]
    lockstep = 8 * per_pos[8] + 2 * 48 * per_pos[48]
    print(f"\none sharp decision (104 opponent calls): one at a time {one_by_one:.2f} s, "
          f"lockstep batches {lockstep:.2f} s")
    if a.old_student:
        from battle_bot.student_policy import StudentPolicy
        st = StudentPolicy(a.old_student, fallback=None)
        t0 = time.perf_counter()
        for _ in range(a.reps):
            for b, side in items:
                st.option_distribution(b, side)
        call = (time.perf_counter() - t0) / (a.reps * len(items))
        print(f"old student: {call * 1000:.2f} ms per call -> {104 * call:.2f} s per decision (step 2 bot measured "
              f"1.39 s/decision vs Kakuna, with search and threads)")


if __name__ == "__main__":
    main()