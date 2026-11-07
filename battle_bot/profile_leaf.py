"""Time per cost unit (costs.py) and per encoder variant: turns QBench's counts into time.

    python -m battle_bot.profile_leaf --positions 100 --checkpoint checkpoints/vq100k.pt

Absolute numbers need an idle machine; with other jobs running, read only the ratios.
"""

from __future__ import annotations

import argparse
import random
import time

from .behavior import make_policy
from .costs import since, snapshot
from .determinize import determinize
from .oracle import decision_actions
from .records import play_game, replay
from .rulesets import setup_game
from .search import base_action, make_config, search_action
from .state_features import encode_state


def positions(n: int, seed: int) -> list:
    """(battle, a side with a real choice) at a random step of n Greedy-vs-Greedy games under random rules."""
    out = []
    for k in range(n):
        key = seed + k
        rules, dex, teams = setup_game("gen3_ou", 1.0, key * 1_000_003, key)
        rec = play_game(rules, teams, key, [make_policy("greedy", dex, rules, 2 * key),
                                            make_policy("greedy", dex, rules, 2 * key + 1)], ["greedy", "greedy"])
        target = random.Random(key).randrange(max(1, len(rec.steps)))
        for step, b in replay(rec):
            if step == target:
                break
        sides = [s for s in (0, 1) if len(decision_actions(b, s)) > 1]
        if sides:
            out.append((b.clone(), sides[0]))
    return out


def per_call_us(fn, items) -> float:
    t0 = time.perf_counter()
    for x in items:
        fn(x)
    return 1e6 * (time.perf_counter() - t0) / max(1, len(items))


def step_us(items) -> float:
    """One Battle.step, without the Greedy choices made before it."""
    total = 0.0
    for b, _ in items:
        c = b.clone()
        c.log_enabled = False
        rng = random.Random(1)
        choices = {s: a for s in (0, 1) if (a := base_action(c, s, "greedy", rng)) is not None}
        t0 = time.perf_counter()
        c.step(choices)
        total += time.perf_counter() - t0
    return 1e6 * total / max(1, len(items))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Time per cost unit and per encoder variant")
    p.add_argument("--positions", type=int, default=100)
    p.add_argument("--checkpoint", default="", help="V network: also time its forward pass")
    p.add_argument("--seed", type=int, default=900_000_000)
    a = p.parse_args(argv)
    pos = positions(a.positions, a.seed)
    g = per_call_us(lambda x: base_action(x[0], x[1], "greedy", random.Random(0)), pos)
    st = step_us(pos)
    cl = per_call_us(lambda x: x[0].clone(), pos)
    wd = per_call_us(lambda x: determinize(x[0], x[1], random.Random(0)), pos)
    enc = {m: per_call_us(lambda x, m=m: encode_state(x[0], x[1], mech=m), pos) for m in ("full", "nobench", "none")}
    rows = [("Greedy evaluation", g), ("engine step (without its Greedy choices)", st), ("battle copy", cl),
            ("guessed world (determinize)", wd)] + [(f"encode, mech={m}", v) for m, v in enc.items()]
    if a.checkpoint:
        from .vq_net import VQEvaluator
        ev = VQEvaluator(a.checkpoint)
        batch = pos[:48]
        ev.values(batch[:2])                                     # warm-up
        t0 = time.perf_counter()
        ev.values(batch)
        total = 1e6 * (time.perf_counter() - t0)
        rows.append((f"V forward, batch of {len(batch)}, encoding excluded (mech={ev.mech})",
                     total - len(batch) * enc[ev.mech]))
    print(f"{len(pos)} positions; microseconds per call")
    for name, us in rows:
        print(f"  {name:<62} {us:>9.0f}")
    rstep = 2 * g + st
    print(f"one rollout step ~ 2 Greedy evaluations + 1 engine step = {rstep:.0f} us; "
          + ", ".join(f"encode {m} = {enc[m] / rstep:.2f} rollout steps" for m in enc))
    cfg = make_config("sharp")
    secs, used = 0.0, {}
    for i, (b, s) in enumerate(pos):
        before = snapshot()
        t0 = time.perf_counter()
        search_action(b, s, cfg, seed=i)
        secs += time.perf_counter() - t0
        for k, v in since(before).items():
            used[k] = used.get(k, 0) + v
    n = max(1, len(pos))
    rollouts = used.get("step", 0) / (cfg.depth + 1)
    model = (used.get("greedy", 0) * g + used.get("step", 0) * st + rollouts * cl + used.get("world", 0) * wd) / n
    print(f"sharp: {1000 * secs / n:.0f} ms per decision measured, {model / 1000:.0f} ms from the unit costs; "
          "per decision: " + ", ".join(f"{k} {v / n:.0f}" for k, v in sorted(used.items())))


if __name__ == "__main__":
    main()