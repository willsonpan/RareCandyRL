"""opp_mode (battle_bot/search.py): which heuristic the search's opponent model plays."""
from __future__ import annotations

import random

import pytest

pytest.importorskip("engine")

from battle_bot.search import (SearchConfig, base_action, config_from_spec, opponent_action,  # noqa: E402
                               search, search_action)
from bridge.rule_sweep import RuleSweep                                                          # noqa: E402


def _positions(n: int = 3):
    sweep = RuleSweep("0")
    for p in range(n):
        battle, _ = sweep.build(p, 0, battle_seed=7_799_200 + p, max_turns=1000)
        yield battle


def test_default_and_explicit_greedy_give_the_same_search():
    for battle in _positions():
        for side in (0, 1):
            a = search(battle, side, config_from_spec("fast"), seed=3)
            b = search(battle, side, config_from_spec("fast@opp_mode=greedy"), seed=3)
            assert (a is None) == (b is None)
            if a is not None:
                assert a.q == b.q and a.best == b.best


def test_maxdamage_model_plays_the_maxdamage_policy():
    cfg = config_from_spec("fast@opp_mode=maxdamage")
    for battle in _positions():
        for i in range(20):
            assert opponent_action(battle, 1, cfg, random.Random(i)) == \
                base_action(battle, 1, "maxdamage", random.Random(i))


def test_the_two_models_disagree_somewhere():
    greedy, maxdmg = config_from_spec("fast"), config_from_spec("fast@opp_mode=maxdamage")
    battle, rng, differ = next(_positions(1)), random.Random(0), 0
    for step in range(40):
        if battle.ended:
            break
        req = battle.request(1)
        if req.kind not in ("wait", "end") and len(req.actions) > 1:
            differ += opponent_action(battle, 1, greedy, random.Random(step)) != \
                opponent_action(battle, 1, maxdmg, random.Random(step))
        battle.step({s: a for s in (0, 1) if (a := base_action(battle, s, "greedy", rng)) is not None})
    assert differ > 0


def test_search_with_the_maxdamage_model_plays_legal_moves():
    cfg = config_from_spec("fast@opp_mode=maxdamage")
    for battle in _positions(2):
        action, _ = search_action(battle, 0, cfg, seed=5)
        assert action in battle.request(0).actions


def test_bad_opp_mode_is_refused():
    with pytest.raises(ValueError):
        config_from_spec("fast@opp_mode=random")
    with pytest.raises(ValueError):
        SearchConfig(opp_mode="nope")