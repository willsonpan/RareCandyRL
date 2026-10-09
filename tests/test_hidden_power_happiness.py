"""Hidden Power from IVs / DVs and happiness clamping, checked against Showdown (pinned 3661ce4).

Reported cases: an all-zero-IV Jolteon's untyped Hidden Power is Fighting / physical / 30 power (114 damage to a
neutral-nature Blissey in Showdown); a Timid HP Fire Jolteon has a 30 Speed IV (393 Speed); happiness 1000 is
clamped to 255 (Return 102 power, 35 damage to Regirock).
"""

import pytest

from conftest import make_battle, mk
from engine import Action, Dex, PokemonSet, Rules, validate_team
from engine.battle import ActiveMove
from engine.effects import MOVES
from engine.hidden_power import hidden_power, hp_ivs_for, HP_IVS

ALL = ("hp", "atk", "def", "spa", "spd", "spe")


def test_formula_matches_showdown_examples():
    assert hidden_power({s: 0 for s in ALL}, False) == ("Fighting", 30)
    assert hidden_power({s: 31 for s in ALL}, False) == ("Dark", 70)
    assert hidden_power({"hp": 31, "atk": 2, "def": 17, "spa": 30, "spd": 5, "spe": 31}, False) == ("Grass", 47)
    for t in HP_IVS:                                     # Showdown's standard IVs / DVs give the type at 70 power
        assert hidden_power(hp_ivs_for(t, False), False) == (t, 70)
        assert hidden_power(hp_ivs_for(t, True), True) == (t, 70)


def test_untyped_hidden_power_uses_the_ivs(dex):
    j = mk(dex, "jolteon", ["hiddenpower"], ability="voltabsorb")
    j.ivs = {s: 0 for s in ALL}
    b = make_battle(dex, [j], [mk(dex, "blissey", ["seismictoss"])])
    move = ActiveMove(dex.move("hiddenpower"))
    MOVES["hiddenpower"]["on_modify_move"](b, b.sides[0].active, move)
    assert (move.type, move.category, move.base_power) == ("Fighting", "Physical", 30)


def test_typed_hidden_power_gets_standard_ivs_without_touching_the_callers_set(dex):
    j = mk(dex, "jolteon", ["hiddenpowerfire"], nature="timid", evs={"hp": 4, "spa": 252, "spe": 252},
           ability="voltabsorb")
    b = make_battle(dex, [j], [mk(dex, "skarmory", ["spikes"])])
    a = b.sides[0].active
    assert a.stats["spe"] == 393 and a.set.ivs["spe"] == 30 and (a.hp_type, a.hp_power) == ("Fire", 70)
    assert j.ivs["spe"] == 31                                                    # caller's set unchanged


def test_typed_hidden_power_with_mismatched_custom_ivs_is_illegal(dex):
    j = mk(dex, "jolteon", ["hiddenpowerfire"], ability="voltabsorb")
    j.ivs = {**j.ivs, "spe": 30}                                                 # these IVs give Ice
    with pytest.raises(Exception, match="Hidden Power Fire needs matching IVs"):
        validate_team(dex, [j], Rules(preset="gen3_ou"))


def test_gen2_hidden_power_uses_dvs():
    d2 = Dex.load(2)
    p = mk(d2, "zapdos", ["hiddenpowerice"])
    b = make_battle(d2, [p], [mk(d2, "snorlax", ["rest"])], rules=Rules(preset="gen2_ou"))
    a = b.sides[0].active
    assert (a.hp_type, a.hp_power) == ("Ice", 70) and a.set.ivs["def"] == 26          # Ice DVs: Def 13


@pytest.mark.parametrize("given, expected", [(1000, 255), (-5, 0), (100, 100), (None, 255), ("x", 255)])
def test_happiness_is_clamped(dex, given, expected):
    s = mk(dex, "snorlax", ["return"], ability="thickfat")
    s.happiness = given
    b = make_battle(dex, [s], [mk(dex, "regirock", ["rest"])])
    assert b.sides[0].active.happiness == expected


def test_return_power_caps_at_102(dex):
    s = mk(dex, "snorlax", ["return"], ability="thickfat")
    s.happiness = 1000
    b = make_battle(dex, [s], [mk(dex, "regirock", ["rest"])])
    assert MOVES["return"]["base_power"](b, b.sides[0].active, b.sides[1].active, None) == 102


def test_own_observation_shows_the_real_hidden_power(dex):
    from engine import observe
    j = mk(dex, "jolteon", ["hiddenpower"], ability="voltabsorb")
    j.ivs = {s: 0 for s in ALL}
    b = make_battle(dex, [j], [mk(dex, "blissey", ["seismictoss"])])
    mv = observe(b, 0)["me"]["team"][0]["moves"][0]
    assert (mv["type"], mv["category"], mv["basePower"]) == ("Fighting", "Physical", 30)
