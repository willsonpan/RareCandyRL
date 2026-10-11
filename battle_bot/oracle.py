"""Privileged oracle values: how good each action is in the REAL battle (hidden information known), measured by
playing the rest of the game out. No PyTorch needed.

    python -m battle_bot.oracle --positions 30 --rollouts 8      # time it on random positions (sizes the label budget)

Q(s, a) = mean result over ``rollouts`` copies of the battle: play ``a`` (the opponent plays Greedy's choice from its
own view), then Greedy plays both sides to the end of the game: +1 win, -1 loss, 0 tie, from ``side``'s point of view.
Every action is played with the same seeds (common random numbers). A rollout still running after ``max_steps`` steps
is scored by the HP rule and counted in ``capped``. ``our_policy`` (optional) plays ``side``'s continuation instead of
Greedy (continuation_check.py: the step-6 kill switch).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass, field

from engine import Battle
from engine.actions import Action
from engine.rng import BattleRNG

from .search import Policy, base_action, leaf_value


@dataclass
class OracleResult:
    actions: list[Action]
    q: list[float]               # mean result per action, in [-1, 1]
    se: list[float]              # standard error of each q
    n: int                       # rollouts per action
    capped: int                  # rollouts cut off at max_steps (scored by the HP rule)
    values: list = field(default_factory=list)   # per action, the result of every rollout (same seed order)


def decision_actions(battle: Battle, side: int) -> list[Action]:
    """The legal actions of ``side`` now (empty when it has nothing to decide)."""
    req = battle.request(side)
    return [] if req.kind in ("wait", "end") else list(req.actions)


def oracle_q(battle: Battle, side: int, actions: list[Action] | None = None, rollouts: int = 16, seed: int = 0,
             max_steps: int = 400, mode: str = "greedy", our_policy: Policy | None = None) -> OracleResult | None:
    """Oracle values of ``actions`` (default: every legal action of ``side``); None when there is nothing to decide.
    The battle itself is not changed (every rollout plays on a copy)."""
    acts = list(actions) if actions is not None else decision_actions(battle, side)
    if not acts:
        return None
    seed_rng = random.Random(seed)
    seeds = [seed_rng.randrange(2 ** 31) for _ in range(max(1, rollouts))]
    values: list[list[float]] = [[] for _ in acts]
    capped = 0
    for s in seeds:
        foe = base_action(battle, 1 - side, mode, random.Random(s))   # the opponent's choice from its own view
        for i, a in enumerate(acts):
            v, cut = playout(battle, side, a, foe, s, max_steps, mode, our_policy)
            values[i].append(v)
            capped += cut
    return OracleResult(acts, [sum(v) / len(v) for v in values], [_se(v) for v in values], len(seeds), capped, values)


def playout(battle: Battle, side: int, action: Action, foe_action: Action | None, seed: int, max_steps: int,
            mode: str = "greedy", our_policy: Policy | None = None) -> tuple[float, int]:
    """(result from ``side``'s view, 1 if cut off at max_steps) of one copy: ``action`` now, then ``mode`` for both
    sides (or ``our_policy`` for ``side``)."""
    c = battle.clone()
    c.rng = BattleRNG(seed)
    c.log_enabled = False
    rng = random.Random(seed)
    fixed = {side: action}
    if foe_action is not None:
        fixed[1 - side] = foe_action
    c.step(fixed)
    steps = 0
    while not c.ended and steps < max_steps:
        choices = {}
        for s in (0, 1):
            if s == side and our_policy is not None:
                req = c.request(s)
                a = our_policy(c, s) if req.kind not in ("wait", "end") and req.actions else None
            else:
                a = base_action(c, s, mode, rng)
            if a is not None:
                choices[s] = a
        c.step(choices)
        steps += 1
    return leaf_value(c, side), int(not c.ended)


def _se(v: list[float]) -> float:
    n = len(v)
    if n < 2:
        return 0.0
    m = sum(v) / n
    return math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)


def main(argv: list[str] | None = None) -> None:
    from .behavior import make_policy
    from .records import play_game, replay
    from .rulesets import setup_game
    p = argparse.ArgumentParser(description="Time the oracle on random positions (sizes the label budget)")
    p.add_argument("--positions", type=int, default=30)
    p.add_argument("--rollouts", type=int, default=8)
    p.add_argument("--preset", default="gen3_ou")
    p.add_argument("--random-rules-share", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=10, help="only for the projection printed at the end")
    p.add_argument("--seed", type=int, default=900_000_000)
    a = p.parse_args(argv)
    rng = random.Random(a.seed)
    times, widths, capped, rollouts, skipped = [], [], 0, 0, 0
    for k in range(a.positions):
        key = a.seed + k
        rules, dex, teams = setup_game(a.preset, a.random_rules_share, key * 1_000_003, key)
        rec = play_game(rules, teams, key, [make_policy("greedy", dex, rules, 2 * key),
                                            make_policy("greedy", dex, rules, 2 * key + 1)], ["greedy", "greedy"])
        target = rng.randrange(max(1, len(rec.steps)))
        for step, battle in replay(rec):
            if step == target:
                break
        sides = [s for s in (0, 1) if len(decision_actions(battle, s)) > 1]
        if not sides:
            skipped += 1
            continue
        t0 = time.perf_counter()
        res = oracle_q(battle, rng.choice(sides), rollouts=a.rollouts, seed=key)
        times.append(time.perf_counter() - t0)
        widths.append(len(res.actions))
        capped += res.capped
        rollouts += res.n * len(res.actions)
    if not times:
        print("no position with a real choice")
        return
    mean = sum(times) / len(times)
    print(f"{len(times)} positions ({skipped} skipped: no real choice), {a.rollouts} rollouts per action: "
          f"{mean:.2f} s per position on one core (max {max(times):.2f}), {sum(widths) / len(widths):.1f} actions "
          f"on average, {capped / max(1, rollouts):.1%} of rollouts capped")
    print(f"10,000 labelled positions = {10_000 * mean / 3600:.1f} core-hours "
          f"({10_000 * mean / 3600 / a.workers:.1f} h on {a.workers} workers)")


if __name__ == "__main__":
    main()