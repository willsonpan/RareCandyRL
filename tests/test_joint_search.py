"""Joint search (idea 3, SearchConfig.joint_k): off by default, the expansion over our second move, and the guard against
combining it with the Nash root."""

import pytest

from conftest import make_battle, mk
from engine import Rules
from battle_bot.search import SearchConfig, _own_options, _ply, search


def _battle(dex, seed=5):
    t0 = [mk(dex, "tyranitar", ["crunch", "earthquake", "dragondance", "pursuit"], item="leftovers"),
          mk(dex, "snorlax", ["bodyslam", "rest", "curse", "crunch"], item="leftovers")]
    t1 = [mk(dex, "blissey", ["softboiled", "seismictoss", "thunderwave", "toxic"]),
          mk(dex, "zapdos", ["thunderbolt", "drillpeck", "agility", "thunderwave"])]
    return make_battle(dex, t0, t1, rules=Rules(preset="gen3_ou"), seed=seed)


def _cfg(**kw):
    base = dict(rollouts=2, depth=1, candidates=2, skip_gap=0, stop_z=0, fair=False)
    base.update(kw)
    return SearchConfig(**base)


def test_off_by_default():
    assert SearchConfig().joint_k == 0


def test_own_options_are_our_legal_moves(dex):
    b = _battle(dex)
    opts = _own_options(b, 0, _cfg(joint_k=2))
    legal = set(b.request(0).actions)
    assert 1 <= len(opts) <= 2 and set(opts) <= legal
    assert _own_options(b, 0, _cfg(joint_k=0)) == []


def test_joint_search_returns_a_legal_action_with_finite_values(dex):
    b = _battle(dex)
    res = search(b, 0, _cfg(joint_k=2), seed=3)
    assert res is not None
    assert res.best in b.request(0).actions
    assert all(v == v and abs(v) <= 1.0 + 1e-9 for v in res.q)   # HP-rule values lie in [-1, 1]


def test_one_ply_advances_the_turn_and_leaves_the_root_untouched(dex):
    """_ply plays exactly one step: the turn advances by one and the root battle is not modified."""
    b = _battle(dex, seed=9)
    turn_before = b.turn
    a = b.request(0).actions[0]
    o = b.request(1).actions[0]
    one = _ply(b, 0, a, o, seed=17, cfg=_cfg())
    assert b.turn == turn_before                         # the root is not modified
    assert one.ended or one.turn == turn_before + 1


def test_joint_cannot_combine_with_the_nash_root(dex):
    b = _battle(dex)
    with pytest.raises(ValueError):
        search(b, 0, _cfg(joint_k=2, root_game="nash"), seed=3)
