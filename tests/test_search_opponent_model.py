"""The search's opponent model (battle_bot/search.py: opp_eps, opp_top): off by default and then exactly the old
search; on, the modeled opponent deviates at the set rate, among the allowed actions, and the search still plays."""
from __future__ import annotations

import random

import pytest

pytest.importorskip("engine")

from battle_bot.search import (base_action, config_from_spec, observe, opponent_action,   # noqa: E402
                               score_legal_actions, search_action)
from bridge.rule_sweep import RuleSweep                                                     # noqa: E402


def _positions(n: int = 4):
    sweep = RuleSweep("0")
    for p in range(n):
        battle, _ = sweep.build(p, 0, battle_seed=7_799_100 + p, max_turns=1000)
        yield battle


def test_opp_eps_zero_is_the_old_search():
    old, new = config_from_spec("sharp"), config_from_spec("sharp@opp_eps=0")
    assert (old.opp_eps, old.opp_top) == (0.0, 0)
    for battle in _positions():
        for side in (0, 1):
            a_old, r_old = search_action(battle, side, old, seed=11)
            a_new, r_new = search_action(battle, side, new, seed=11)
            assert a_old == a_new
            if r_old is not None:
                assert r_old.q == r_new.q


def test_opponent_deviates_at_the_set_rate():
    cfg = config_from_spec("sharp@opp_eps=0.5")
    battle = next(_positions(1))
    deviated = 0
    for i in range(400):
        base = base_action(battle, 1, cfg.base_mode, random.Random(i))
        deviated += opponent_action(battle, 1, cfg, random.Random(i)) != base
    assert 0.38 < deviated / 400 < 0.62


def test_opp_top_limits_the_alternatives():
    cfg = config_from_spec("sharp@opp_eps=1.0,opp_top=2")
    battle = next(_positions(1))
    for i in range(50):
        base = base_action(battle, 1, cfg.base_mode, random.Random(i))
        req = battle.request(1)
        scored = score_legal_actions(observe(battle, 1), req, battle.dex, mode=cfg.base_mode, rules=battle.rules)
        allowed = [x for x, _ in sorted(scored, key=lambda t: -t[1]) if x != base][:2]
        pick = opponent_action(battle, 1, cfg, random.Random(i))
        assert pick != base and pick in allowed


def test_search_plays_with_an_unpredictable_opponent():
    cfg = config_from_spec("sharp@opp_eps=0.5,opp_top=3")
    for battle in _positions(2):
        action, _ = search_action(battle, 0, cfg, seed=5)
        assert action in battle.request(0).actions