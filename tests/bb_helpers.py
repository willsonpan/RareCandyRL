"""Shared helpers for the battle_bot tests (tests/test_bb_*.py).

Every battle_bot function that is still a skeleton raises NotImplementedError; ``needs`` turns that into a
skip ("not implemented yet") so the suite reports exactly which steps are done.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Iterator

import pytest

from engine import Battle, Dex, Rules, observe, random_team

# rule sets the feature / rollout tests run on: (preset, extra rule values, max_bag_item_kinds)
RULE_SETS = [
    ("gen3_ou", {}, None),
    ("gen2_ou", {}, None),
    ("gen1_ou", {}, None),
    ("gen3_ou", {"team_preview": True, "open_info": ["pokemon"], "team_size": 4}, None),
    ("gen3_ou", {"bag_items": True}, 99),
]


def needs(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """Call ``fn``; skip the test (instead of failing) while ``fn`` is still a NotImplementedError skeleton."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")


def make_rules(preset: str, extra: dict | None = None) -> Rules:
    base = Rules(preset=preset)
    return Rules(preset=preset, values={**base.values, **extra}) if extra else base


def decisions(preset: str = "gen3_ou", extra: dict | None = None, *, games: int = 4,
              seed: int = 0) -> Iterator[tuple[Battle, int, dict, Any, Dex, Rules]]:
    """Every decision (battle, side, obs, request, dex, rules) of a few random-move games, using the engine only."""
    rng = random.Random(seed)
    rules = make_rules(preset, extra)
    dex = Dex.load(rules.gen, rules.chart)
    for g in range(games):
        b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules),
                   seed=seed * 1000 + g, rules=rules)
        b.start()
        while not b.ended:
            choices = {}
            for side in (0, 1):
                req = b.request(side)
                if req.kind in ("wait", "end"):
                    continue
                yield b, side, observe(b, side), req, dex, rules
                choices[side] = rng.choice(req.actions)
            b.step(choices)


def fixed_rules(preset: str = "gen3_ou") -> Callable[[], Rules]:
    """A rules sampler that always returns the same preset."""
    return lambda: Rules(preset=preset)
