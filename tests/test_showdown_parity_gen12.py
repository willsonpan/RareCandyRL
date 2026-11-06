"""Regression tests for the gen 1 / gen 2 presets against Showdown's gen1 / gen2 mods (pinned 3661ce4).

Found with ``tests/showdown_differential --format gen1ou / gen2ou``; each test pins one behaviour in a small,
deterministic position (the tests do not use the full battle flow where a direct call is clearer).
"""

import pytest

from conftest import NoLuckRNG, make_battle, mk, turn
from engine import Dex, Rules
from engine.battle import ActiveMove
from engine.effects import MOVES


class Recorder(NoLuckRNG):
    def __init__(self):
        super().__init__(0)
        self.calls = []

    def chance(self, numerator, denominator=1):
        self.calls.append((numerator, denominator))
        return super().chance(numerator, denominator)


@pytest.fixture(scope="session")
def dex1():
    return Dex.load(1)


@pytest.fixture(scope="session")
def dex2():
    return Dex.load(2)


def g2(dex2, t0, t1):
    return make_battle(dex2, t0, t1, rules=Rules(preset="gen2_ou"))


def g1(dex1, t0, t1):
    return make_battle(dex1, t0, t1, rules=Rules(preset="gen1_ou"))


# ================================================================== gen 2
def test_gen2_toxic_counter_outlasts_the_status(dex2):
    # Showdown gen 2 residualdmg: the counter survives Heal Bell / Rest and powers later poison (harness case 53)
    b = g2(dex2, [mk(dex2, "snorlax", ["rest"])], [mk(dex2, "skarmory", ["toxic"])])
    lax = b.sides[0].active
    assert b.set_status(lax, "tox", source=b.sides[1].active, effect=ActiveMove(dex2.move("toxic")))
    assert lax.volatiles["residualdmg"]["counter"] == 0
    hp = lax.hp
    b._after_move_status_damage(lax)
    assert hp - lax.hp == lax.maxhp // 16 and lax.volatiles["residualdmg"]["counter"] == 1
    b.cure_status(lax)
    b.set_status(lax, "psn", source=b.sides[1].active)
    hp = lax.hp
    b._after_move_status_damage(lax)
    assert hp - lax.hp == 2 * (lax.maxhp // 16)        # regular poison now uses the retained counter


def test_gen2_type_items_boost_the_damage_step(dex2):
    b = g2(dex2, [mk(dex2, "zapdos", ["thunderbolt"])], [mk(dex2, "snorlax", ["rest"])])
    z, lax = b.sides[0].active, b.sides[1].active
    plain = b.get_damage(z, lax, ActiveMove(dex2.move("thunderbolt")))
    z.item = "magnet"
    boosted = b.get_damage(z, lax, ActiveMove(dex2.move("thunderbolt")))
    assert boosted > plain and abs(boosted / plain - 1.1) < 0.03     # x1.1 at ModifyDamage, floored


def test_gen2_substitute_rules(dex2):
    b = g2(dex2, [mk(dex2, "snorlax", ["swagger"])], [mk(dex2, "skarmory", ["protect", "thunderwave"])])
    lax, sk = b.sides[0].active, b.sides[1].active
    sk.volatiles["substitute"] = {"hp": 80}
    b.use_move(lax, dex2.move("swagger"))
    assert sk.boosts["atk"] == 2 and "confusion" not in sk.volatiles     # the boost gets through, confusion not
    assert b.use_move(lax, dex2.move("thunderwave")) is False and sk.status is None
    b.queue = [object()]                                                  # Protect needs a later action
    assert b.use_move(sk, dex2.move("protect")) is False                  # stalling moves fail behind a doll


def test_gen2_protect_chain_odds(dex2):
    b = g2(dex2, [mk(dex2, "skarmory", ["protect"])], [mk(dex2, "snorlax", ["rest"])])
    sk = b.sides[0].active
    rec = Recorder()
    b.rng = rec
    b.queue = [object()]
    assert b.use_move(sk, dex2.move("protect")) is not False
    sk.volatiles.pop("protect", None)
    b.use_move(sk, dex2.move("protect"))
    assert (127, 255) in rec.calls                                        # second use: 127/255, then halving


def test_gen2_weather_moves_restart_their_weather(dex2, dex):
    b = g2(dex2, [mk(dex2, "snorlax", ["rest"])], [mk(dex2, "skarmory", ["rest"])])
    b.set_weather("sunnyday")
    b.field.weather_turns = 2
    assert b.set_weather("sunnyday") and b.field.weather_turns == 5
    b3 = make_battle(dex, [mk(dex, "snorlax", ["rest"], ability="thickfat")], [mk(dex, "skarmory", ["rest"])])
    b3.set_weather("sandstorm")
    assert b3.set_weather("sandstorm", indefinite=True) and b3.field.weather_turns is None   # gen 3 Sand Stream


def test_gen2_nightmare_ends_on_waking(dex2):
    b = g2(dex2, [mk(dex2, "snorlax", ["rest"])], [mk(dex2, "gengar", ["nightmare"])])
    lax = b.sides[0].active
    lax.status, lax.status_state = "slp", {"time": 2}
    lax.volatiles["nightmare"] = {}
    b.cure_status(lax)
    assert "nightmare" not in lax.volatiles


def test_gen2_perish_faint_ends_the_battle_before_other_residuals(dex2):
    # harness case 871: the next end-of-turn handler (the fainted Pokemon's own Leftovers) resolves the faint
    b = g2(dex2, [mk(dex2, "misdreavus", ["perishsong"], item="leftovers")],
           [mk(dex2, "tyranitar", ["rest"], item="leftovers")])
    mis, ttar = b.sides[0].active, b.sides[1].active
    mis.volatiles["perishsong"] = {"duration": 1}
    ttar.hp = ttar.maxhp - 50
    b._residual()
    assert b.ended and b.winner == 1 and ttar.hp == ttar.maxhp - 50


# ================================================================== gen 1
def test_gen1_stored_stats_glitch(dex1):
    b = g1(dex1, [mk(dex1, "jolteon", ["agility"])], [mk(dex1, "starmie", ["thunderwave"])])
    jolt, star = b.sides[0].active, b.sides[1].active
    b.set_status(jolt, "par", source=star, effect=ActiveMove(dex1.move("thunderwave")))
    assert jolt.mod_stats["spe"] == jolt.stats["spe"] // 4
    b.boost(jolt, {"spe": 2}, source=jolt)
    assert jolt.mod_stats["spe"] == jolt.stats["spe"] * 2               # Agility wipes the paralysis drop
    b._gen1_reapply_foe_drop(star)                                        # any stat move by the foe re-applies it
    assert jolt.mod_stats["spe"] == jolt.stats["spe"] * 2 // 4


def test_gen1_counter_uses_the_last_damage_in_battle(dex1):
    b = g1(dex1, [mk(dex1, "chansey", ["counter"])], [mk(dex1, "tauros", ["bodyslam"])])
    ch, ta = b.sides[0].active, b.sides[1].active
    hook = MOVES["counter"]["damage"]
    b.sides[1].last_used_move, b.sides[1].last_enemy_selected, b.last_damage = "bodyslam", "bodyslam", 120
    assert hook(b, ch, ta, ActiveMove(dex1.move("counter"))) == 240
    b.sides[1].last_used_move = "thunderbolt"                             # not Normal / Fighting
    assert hook(b, ch, ta, ActiveMove(dex1.move("counter"))) is False


def test_gen1_trap_outlasts_the_trapper_and_explosion_spares_a_doll_breaker(dex1):
    b = g1(dex1, [mk(dex1, "golem", ["explosion"])], [mk(dex1, "rhydon", ["bodyslam"]), mk(dex1, "chansey", ["counter"])])
    golem, rhy = b.sides[0].active, b.sides[1].active
    rhy.volatiles["partiallytrapped"] = {"source": None, "duration": 2}
    assert b._before_move(rhy, dex1.move("bodyslam")) is False            # no move while the volatile lasts
    rhy.volatiles["substitute"] = {"hp": 5}
    b.use_move(golem, dex1.move("explosion"))
    assert not golem.fainted and "substitute" not in rhy.volatiles       # breaking a Substitute: the user lives


def test_gen1_sleep_move_overrides_status_of_a_recharging_target(dex1):
    b = g1(dex1, [mk(dex1, "exeggutor", ["sleeppowder"])], [mk(dex1, "tauros", ["hyperbeam"])])
    ex, ta = b.sides[0].active, b.sides[1].active
    ta.status, ta.status_state = "par", {}
    ta.volatiles["mustrecharge"] = {}
    b.use_move(ex, dex1.move("sleeppowder"))
    assert ta.status == "slp" and "mustrecharge" not in ta.volatiles


def test_gen1_preset_selects_the_gen1_calculations():
    r = Rules(preset="gen1_ou")
    assert (r["damage_formula"], r["accuracy_rule"], r["substitute_rule"], r["counter_rule"], r["faint_handling"]) == \
        ("gen1", "gen1", "gen1", "gen1", "gen1")
    r2 = Rules(preset="gen2_ou")
    assert (r2["substitute_rule"], r2["protect_rule"], r2["phazing_last_only"]) == ("gen2", "gen2", True)


class LuckyRNG(NoLuckRNG):
    """Every chance succeeds: moves hit, and every secondary effect triggers."""

    def chance(self, numerator, denominator=1):
        return True


@pytest.mark.parametrize("gen, preset, boosted", [(2, "gen2_ou", False), (3, "gen3_ou", True)])
def test_self_boost_secondary_needs_a_live_target_before_gen3(gen, preset, boosted):
    """Showdown gen 2 moveHit: 'Secondary effects don't happen if the target faints', not even Ancient Power's
    self boost. From gen 3 the boost still applies after a KO (differential case gen2ou 147, seed 31102026)."""
    dex = Dex.load(gen)
    b = make_battle(dex, [mk(dex, "marowak", ["ancientpower"])],
                    [mk(dex, "jynx", ["thunderwave"]), mk(dex, "jynx", ["thunderwave"])], rules=Rules(preset=preset))
    b.rng = LuckyRNG(0)
    b.sides[1].active.hp = 1
    turn(b, "ancientpower", "thunderwave")       # Thunder Wave cannot touch Marowak (Ground)
    assert b.sides[1].team[0].fainted
    assert (b.sides[0].active.boosts["atk"] == 1) is boosted
