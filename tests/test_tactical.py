"""heuristics.score.tactical_view: the damage / KO / speed numbers the learned bot gets as inputs.

Runs without PyTorch (the neural bot's feature tests are in tests/test_bb_features.py).
"""

import copy
import math

import pytest

from engine import observe
from heuristics.score import tactical_view

from conftest import make_battle, mk


def _starmie_vs_gyarados(dex, bench=False):
    mine = [mk(dex, "starmie", ["surf", "thunderbolt", "recover", "bodyslam"])]
    if bench:
        mine.append(mk(dex, "snorlax", ["bodyslam", "earthquake"]))
    b = make_battle(dex, mine, [mk(dex, "gyarados", ["earthquake"])])
    return b, observe(b, 0)


def test_super_effective_move_deals_more_than_a_resisted_one(dex):
    _, obs = _starmie_vs_gyarados(dex)
    v = tactical_view(obs, dex)
    surf, bolt, recover, bodyslam = v["moves"]
    assert bolt["dmg"] > 2 * surf["dmg"] > 0                 # Electric is 4x on Water / Flying, Water is 0.5x
    assert recover["dmg"] == 0.0 and recover["p_ko"] == 0.0  # status move
    assert all(0.0 <= m["p_ko"] <= 1.0 and 0.0 <= m["first"] <= 1.0 for m in v["moves"])


def test_move_order_follows_speed_and_priority(dex):
    _, obs = _starmie_vs_gyarados(dex)
    v = tactical_view(obs, dex)
    assert v["ctx"]["first"] > 0.5                           # base 115 Speed against base 81
    assert all(m["first"] > 0.5 for m in v["moves"])


def test_immune_move_does_nothing(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam", "earthquake"])], [mk(dex, "gengar", ["thunderbolt"])])
    v = tactical_view(observe(b, 0), dex)
    assert v["moves"][0]["dmg"] == 0.0 and v["moves"][0]["p_ko"] == 0.0     # Normal into Ghost


def test_context_numbers_are_bounded(dex):
    _, obs = _starmie_vs_gyarados(dex)
    ctx = tactical_view(obs, dex)["ctx"]
    assert set(ctx) == {"threat", "p_die", "our_hit", "first", "margin", "chip_me", "chip_foe", "foe_act"}
    assert all(math.isfinite(x) for x in ctx.values())
    assert 0.0 <= ctx["threat"] <= 1.0 and 0.0 <= ctx["p_die"] <= 1.0 and -1.0 <= ctx["margin"] <= 1.0
    assert ctx["our_hit"] > 0 and ctx["foe_act"] == 1.0


def test_bench_has_only_healthy_benched_pokemon_by_position(dex):
    _, obs = _starmie_vs_gyarados(dex, bench=True)
    v = tactical_view(obs, dex)
    assert list(v["bench"]) == [1]                           # position 0 is the active Starmie
    b = v["bench"][1]
    assert set(b) == {"threat", "p_die", "our_hit", "first", "margin", "spike"}
    assert 0.0 <= b["threat"] <= 1.0 and -1.0 <= b["margin"] <= 1.0 and b["spike"] == 0.0
    obs2 = copy.deepcopy(obs)
    for p in obs2["me"]["team"]:
        if not p["isActive"]:
            p["fainted"] = True
    assert tactical_view(obs2, dex)["bench"] == {}           # a fainted Pokemon is not a switch target


def test_no_matchup_without_a_revealed_foe(dex):
    _, obs = _starmie_vs_gyarados(dex)
    hidden = copy.deepcopy(obs)
    for p in hidden["opp"]["team"]:
        p["revealed"] = False
    assert tactical_view(hidden, dex) is None


def test_view_does_not_modify_the_observation(dex):
    _, obs = _starmie_vs_gyarados(dex, bench=True)
    before = copy.deepcopy(obs)
    tactical_view(obs, dex)
    assert obs == before
