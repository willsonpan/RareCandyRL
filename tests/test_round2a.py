"""Round 2a: cheaper rollouts (search.py rollout_switches / base_action moves_only)."""
from __future__ import annotations

import random

import pytest

pytest.importorskip("engine")

from battle_bot.search import base_action, config_from_spec, search, search_action   # noqa: E402
from bridge.rule_sweep import RuleSweep                                               # noqa: E402


def _battle(p: int = 0):
    battle, _ = RuleSweep("0", 9_000_000).build(p, 0, battle_seed=9_099_000 + p, max_turns=1000)
    return battle


def test_default_is_unchanged():
    b = _battle(0)
    a = search(b, 0, config_from_spec("fast"), seed=4)
    c = search(b, 0, config_from_spec("fast@rollout_switches=all"), seed=4)
    assert (a is None) == (c is None) and (a is None or (a.q == c.q and a.best == c.best))


def test_moves_only_skips_voluntary_switches():
    b = _battle(1)
    req = b.request(0)
    assert req.kind == "move" and any(a.kind == "switch" for a in req.actions)
    for i in range(10):
        assert base_action(b, 0, "greedy", random.Random(i), moves_only=True).kind != "switch"


def test_forced_replacements_still_switch():
    b, rng = _battle(2), random.Random(0)
    for _ in range(600):
        if b.ended:
            break
        for s in (0, 1):
            if b.request(s).kind == "switch":
                assert base_action(b, s, "greedy", random.Random(1), moves_only=True).kind == "switch"
                return
        b.step({s: a for s in (0, 1) if (a := base_action(b, s, "greedy", rng)) is not None})
    pytest.skip("no forced replacement in this game")


def test_bad_value_is_refused():
    with pytest.raises(ValueError):
        config_from_spec("fast@rollout_switches=never")


def test_search_with_cheap_rollouts_plays_legal_moves():
    b = _battle(3)
    action, _ = search_action(b, 0, config_from_spec("fast@rollout_switches=forced"), seed=7)
    assert action in b.request(0).actions