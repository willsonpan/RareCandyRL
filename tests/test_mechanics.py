"""Scenario tests for individual gen 3 mechanics.

Under the deterministic NoLuckRNG (see conftest) events with probability <= 1/2
never happen, so `zapcannon` (50% accuracy) is used as a harmless no-op move.
Registeel / Regirock / Snorlax serve as bulky dummies; Blissey is only a
special-defence dummy (its physical Defense is paper).
"""

import pytest

from conftest import Action, make_battle, mk, move_action, turn

NOOP = "zapcannon"


def dummy(dex, species="registeel", extra=()):
    return mk(dex, species, [NOOP, *extra])


# ------------------------------------------------------------------ switching / hazards / weather
def test_spikes_layers_and_immunities(dex):
    fort = mk(dex, "forretress", ["spikes"])
    team1 = [dummy(dex, "snorlax"), dummy(dex, "blissey"), dummy(dex, "skarmory"), dummy(dex, "gengar")]
    b = make_battle(dex, [fort], team1)
    for expected_layers in (1, 2, 3):
        turn(b, "spikes", NOOP)
        assert b.sides[1].conditions["spikes"]["layers"] == expected_layers
    turn(b, "spikes", NOOP)                              # 4th Spikes fails
    assert b.sides[1].conditions["spikes"]["layers"] == 3
    turn(b, "spikes", Action.switch(1))                  # Blissey: 3 layers = 1/4 max HP
    bliss = b.sides[1].active
    assert bliss.maxhp - bliss.hp == bliss.maxhp // 4
    turn(b, "spikes", Action.switch(2))                  # Skarmory (Flying) immune
    assert b.sides[1].active.hp == b.sides[1].active.maxhp
    turn(b, "spikes", Action.switch(3))                  # Gengar (Levitate) immune
    assert b.sides[1].active.hp == b.sides[1].active.maxhp


def test_sand_stream_and_sandstorm_chip(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", [NOOP])], [mk(dex, "zapdos", [NOOP])])
    assert b.field.weather == "sandstorm" and b.field.weather_turns is None
    zap = b.sides[1].active
    turn(b, NOOP, NOOP)
    assert zap.hp == zap.maxhp - zap.maxhp // 16
    assert not any("Tyranitar is buffeted" in line for line in b.log_lines)


def test_move_weather_lasts_five_turns(dex):
    b = make_battle(dex, [mk(dex, "kingdra", ["raindance", NOOP])], [dummy(dex)])
    turn(b, "raindance", NOOP)
    assert b.field.weather == "raindance" and b.field.weather_turns == 4
    for _ in range(3):
        turn(b, NOOP, NOOP)
    assert b.field.weather == "raindance"
    turn(b, NOOP, NOOP)
    assert b.field.weather is None


def test_swift_swim_and_rain_damage(dex):
    b = make_battle(dex, [mk(dex, "kingdra", ["raindance", "surf"])], [dummy(dex, "snorlax")])
    kingdra, lax = b.sides[0].active, b.sides[1].active
    base_spe = b.action_speed(kingdra)
    turn(b, "surf", NOOP)
    dry = lax.maxhp - lax.hp
    lax.hp = lax.maxhp
    turn(b, "raindance", NOOP)
    assert b.action_speed(kingdra) == base_spe * 2
    turn(b, "surf", NOOP)
    assert abs((lax.maxhp - lax.hp) - dry * 1.5) <= 2


# ------------------------------------------------------------------ statuses and clauses
def test_toxic_escalates_and_resets_on_switch(dex):
    b = make_battle(dex, [mk(dex, "blissey", ["toxic", NOOP])],
                    [mk(dex, "snorlax", [NOOP], ability="thickfat"), dummy(dex, "swampert")])
    lax = b.sides[1].active
    turn(b, "toxic", NOOP)
    assert lax.status == "tox"
    d1 = lax.maxhp - lax.hp
    assert d1 == lax.maxhp // 16
    turn(b, NOOP, NOOP)
    assert lax.maxhp - lax.hp - d1 == 2 * (lax.maxhp // 16)
    turn(b, NOOP, Action.switch(1))
    hp_before = lax.hp
    turn(b, NOOP, Action.switch(0))                   # back in: counter restarts at stage 1
    assert hp_before - lax.hp == lax.maxhp // 16
    turn(b, NOOP, NOOP)
    assert hp_before - lax.hp == 3 * (lax.maxhp // 16)


def test_sleep_clause_blocks_second_sleep(dex):
    b = make_battle(dex, [mk(dex, "breloom", ["spore"])], [dummy(dex, "snorlax"), dummy(dex, "blissey")])
    turn(b, "spore", NOOP)
    assert b.sides[1].active.status == "slp"
    turn(b, "spore", Action.switch(1))
    turn(b, "spore", NOOP)
    assert b.sides[1].active.status is None
    assert "Sleep Clause Mod activated." in b.log_lines


def test_rest_sleeps_two_turns_and_chesto_wakes(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["rest", "bodyslam"])], [mk(dex, "swampert", ["surf"])])
    lax = b.sides[0].active
    turn(b, "bodyslam", "surf")
    assert lax.hp < lax.maxhp
    turn(b, "rest", "surf")
    assert lax.status == "slp" and lax.status_state["time"] == 3
    turn(b, "bodyslam", "surf")   # asleep
    turn(b, "bodyslam", "surf")   # asleep
    assert lax.status == "slp"
    turn(b, "bodyslam", "surf")   # wakes and attacks
    assert lax.status is None and "Snorlax woke up!" in b.log_lines
    b2 = make_battle(dex, [mk(dex, "snorlax", ["rest", "bodyslam"], item="chestoberry")], [mk(dex, "swampert", ["surf", NOOP])])
    lax2 = b2.sides[0].active
    turn(b2, "bodyslam", "surf")
    turn(b2, "rest", NOOP)
    assert lax2.status is None and lax2.item is None and lax2.hp == lax2.maxhp


def test_paralysis_quarters_speed(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderwave"])], [mk(dex, "starmie", [NOOP])])
    star = b.sides[1].active
    spe0 = b.action_speed(star)
    turn(b, "thunderwave", NOOP)
    assert star.status == "par"
    assert b.action_speed(star) == (spe0 * 1024 + 2047) // 4096


def test_status_type_immunities(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderwave", "toxic", "willowisp"])], [dummy(dex, "swampert")])
    turn(b, "thunderwave", NOOP)
    assert b.sides[1].active.status is None                  # Ground immune to Thunder Wave
    b2 = make_battle(dex, [mk(dex, "jolteon", ["toxic"])], [dummy(dex, "skarmory")])
    turn(b2, "toxic", NOOP)
    assert b2.sides[1].active.status is None                 # Steel immune to poison
    b3 = make_battle(dex, [mk(dex, "gengar", ["willowisp"])], [dummy(dex, "charizard")])
    turn(b3, "willowisp", NOOP)
    assert b3.sides[1].active.status is None                 # Fire immune to burn


def test_synchronize_passes_status_back(dex):
    b = make_battle(dex, [mk(dex, "blissey", ["thunderwave"])], [mk(dex, "umbreon", [NOOP], ability="synchronize")])
    turn(b, "thunderwave", NOOP)
    assert b.sides[1].active.status == "par"
    assert b.sides[0].active.status == "par"


# ------------------------------------------------------------------ abilities
def test_intimidate_and_clear_body(dex):
    b = make_battle(dex, [mk(dex, "gyarados", [NOOP])], [mk(dex, "metagross", [NOOP])])
    assert b.sides[1].active.boosts["atk"] == 0          # Clear Body blocks
    b2 = make_battle(dex, [mk(dex, "gyarados", [NOOP])], [dummy(dex, "snorlax")])
    assert b2.sides[1].active.boosts["atk"] == -1
    # Showdown: each switch resolves completely before the next one, so the faster switcher's Gyarados
    # Intimidates the Snorlax that is about to leave; Milotic then comes in untouched
    b3 = make_battle(dex, [dummy(dex, "swampert"), mk(dex, "gyarados", [NOOP])],
                     [dummy(dex, "snorlax"), dummy(dex, "milotic")])
    turn(b3, Action.switch(1), Action.switch(1))
    assert b3.sides[1].active.species.id == "milotic" and b3.sides[1].active.boosts["atk"] == 0
    assert any("Intimidate cuts Snorlax" in line for line in b3.log_lines)
    assert b3.log_lines.index("P1 sent out Gyarados!") < b3.log_lines.index("P2 sent out Milotic!")


def test_trace_copies_and_activates(dex):
    b = make_battle(dex, [mk(dex, "porygon2", [NOOP])], [mk(dex, "tyranitar", [NOOP])])
    assert b.sides[0].active.ability == "sandstream"
    assert b.field.weather == "sandstorm"


def test_truant_alternates(dex):
    b = make_battle(dex, [mk(dex, "slaking", ["return"])], [dummy(dex)])
    steel = b.sides[1].active
    turn(b, "return", NOOP)
    hp1 = steel.hp
    assert hp1 < steel.maxhp
    turn(b, "return", NOOP)
    assert steel.hp == hp1 and b.log_lines.count("Slaking is loafing around!") == 1
    turn(b, "return", NOOP)
    assert steel.hp < hp1


def test_volt_absorb_heals_and_flash_fire_boosts(dex):
    b = make_battle(dex, [mk(dex, "zapdos", ["thunderbolt"])], [mk(dex, "jolteon", [NOOP])])
    jolt = b.sides[1].active
    jolt.hp = jolt.maxhp // 2
    turn(b, "thunderbolt", NOOP)
    assert jolt.hp == jolt.maxhp // 2 + jolt.maxhp // 4
    b2 = make_battle(dex, [mk(dex, "charizard", ["flamethrower"])], [mk(dex, "houndoom", ["flamethrower"], ability="flashfire")])
    b3 = make_battle(dex, [mk(dex, "charizard", ["flamethrower"])], [mk(dex, "houndoom", ["flamethrower"], ability="earlybird")])
    turn(b3, "flamethrower", "flamethrower")
    unboosted = b3.sides[0].active.maxhp - b3.sides[0].active.hp
    hound, zard = b2.sides[1].active, b2.sides[0].active
    turn(b2, "flamethrower", "flamethrower")
    assert hound.hp == hound.maxhp and "flashfire" in hound.volatiles
    assert zard.maxhp - zard.hp > unboosted


def test_pressure_deducts_extra_pp(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["crunch"])], [mk(dex, "zapdos", [NOOP])])
    turn(b, "crunch", NOOP)
    ttar, zap = b.sides[0].active, b.sides[1].active
    assert ttar.moves[0].pp == ttar.moves[0].maxpp - 2
    assert zap.moves[0].pp == zap.moves[0].maxpp - 1


def test_arena_trap_and_magnet_pull_trapping(dex):
    b = make_battle(dex, [mk(dex, "dugtrio", [NOOP], ability="arenatrap")], [dummy(dex, "tyranitar"), dummy(dex, "zapdos")])
    assert not any(a.kind == "switch" for a in b.legal_actions(1))       # grounded: trapped
    b2 = make_battle(dex, [mk(dex, "magneton", [NOOP], ability="magnetpull")], [dummy(dex, "skarmory"), dummy(dex, "zapdos")])
    assert not any(a.kind == "switch" for a in b2.legal_actions(1))      # Steel: trapped
    b3 = make_battle(dex, [mk(dex, "dugtrio", [NOOP], ability="arenatrap")], [dummy(dex, "zapdos"), dummy(dex, "tyranitar")])
    assert any(a.kind == "switch" for a in b3.legal_actions(1))          # Flying: free


def test_natural_cure_on_switch(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderwave"])], [mk(dex, "celebi", [NOOP]), dummy(dex)])
    celebi = b.sides[1].active
    turn(b, "thunderwave", NOOP)
    assert celebi.status == "par"
    turn(b, "thunderwave", Action.switch(1))
    assert celebi.status is None


def test_thick_fat_halves_fire_and_ice(dex):
    b = make_battle(dex, [mk(dex, "charizard", ["flamethrower"])], [mk(dex, "snorlax", [NOOP], ability="thickfat")])
    b2 = make_battle(dex, [mk(dex, "charizard", ["flamethrower"])], [mk(dex, "snorlax", [NOOP], ability="immunity")])
    turn(b, "flamethrower", NOOP)
    turn(b2, "flamethrower", NOOP)
    thick = b.sides[1].active.maxhp - b.sides[1].active.hp
    normal = b2.sides[1].active.maxhp - b2.sides[1].active.hp
    assert abs(thick * 2 - normal) <= 4


# ------------------------------------------------------------------ items
def test_leftovers_and_pinch_berry(dex):
    b = make_battle(dex, [dummy(dex, "blissey")], [mk(dex, "tyranitar", [NOOP], item="leftovers")])
    ttar = b.sides[1].active
    ttar.hp = 200
    turn(b, NOOP, NOOP)
    assert ttar.hp == 200 + ttar.maxhp // 16
    b2 = make_battle(dex, [dummy(dex, "blissey")], [mk(dex, "tyranitar", [NOOP], item="salacberry")])
    t2 = b2.sides[1].active
    t2.hp = t2.maxhp // 4
    turn(b2, NOOP, NOOP)
    assert t2.item is None and t2.boosts["spe"] == 1


def test_choice_band_locks_moves(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["rockslide", "earthquake"], item="choiceband")], [dummy(dex), dummy(dex, "snorlax")])
    turn(b, "rockslide", NOOP)
    assert [a.move_id for a in b.legal_actions(0) if a.kind == "move"] == ["rockslide"]
    b2 = make_battle(dex, [mk(dex, "tyranitar", ["rockslide", "earthquake"], item="choiceband")], [mk(dex, "gengar", ["knockoff"])])
    turn(b2, "rockslide", "knockoff")
    assert b2.sides[0].active.item is None
    assert len([a for a in b2.legal_actions(0) if a.kind == "move"]) == 2


def test_lum_berry_cures_immediately(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderwave"])], [mk(dex, "tyranitar", [NOOP], item="lumberry")])
    turn(b, "thunderwave", NOOP)
    t = b.sides[1].active
    assert t.status is None and t.item is None


def test_focus_band_does_not_trigger_without_luck(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["earthquake"], evs={"atk": 252})], [mk(dex, "jolteon", [NOOP], item="focusband")])
    turn(b, "earthquake", NOOP)
    assert b.sides[1].active.fainted and b.ended


# ------------------------------------------------------------------ moves
def test_protect_blocks_then_fails_on_repeat(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["protect", NOOP])], [mk(dex, "tyranitar", ["earthquake"])])
    pert = b.sides[0].active
    turn(b, "protect", "earthquake")
    assert pert.hp == pert.maxhp and "Swampert protected itself!" in b.log_lines
    turn(b, "protect", "earthquake")      # second consecutive use: 1/2 chance -> fails
    assert pert.hp < pert.maxhp


def test_substitute_blocks_status_and_absorbs_damage(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["substitute", NOOP])], [mk(dex, "blissey", ["thunderwave", "seismictoss"])])
    jolt = b.sides[0].active
    turn(b, "substitute", "thunderwave")
    assert jolt.hp == jolt.maxhp - jolt.maxhp // 4 and jolt.status is None
    assert jolt.volatiles["substitute"]["hp"] == jolt.maxhp // 4
    turn(b, NOOP, "seismictoss")            # 100 dmg to a 68 HP sub: sub fades, Jolteon untouched
    assert "substitute" not in jolt.volatiles and jolt.hp == jolt.maxhp - jolt.maxhp // 4


def test_explosion_faints_user_and_damp_blocks(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["selfdestruct"]), dummy(dex)], [dummy(dex), dummy(dex, "regirock")])
    turn(b, "selfdestruct", NOOP)
    assert b.sides[0].team[0].fainted
    assert b.phase == "switch" and b.request(0).kind == "switch" and b.request(1).kind == "wait"
    b2 = make_battle(dex, [mk(dex, "snorlax", ["selfdestruct"])], [mk(dex, "swampert", [NOOP], ability="damp")])
    turn(b2, "selfdestruct", NOOP)
    assert not b2.sides[0].active.fainted and b2.sides[1].active.hp == b2.sides[1].active.maxhp


def test_roar_forces_random_switch_and_fails_alone(dex):
    b = make_battle(dex, [mk(dex, "skarmory", ["roar"])], [dummy(dex, "tyranitar"), dummy(dex, "zapdos")])
    turn(b, "roar", NOOP)
    assert b.sides[1].active.species.id == "zapdos"
    b2 = make_battle(dex, [mk(dex, "skarmory", ["roar"])], [dummy(dex, "tyranitar")])
    turn(b2, "roar", NOOP)
    assert "But it failed!" in b2.log_lines


def test_baton_pass_midturn_request_and_boost_transfer(dex):
    b = make_battle(dex, [mk(dex, "celebi", ["calmmind", "batonpass"]), dummy(dex, "suicune")], [dummy(dex)])
    turn(b, "calmmind", NOOP)
    turn(b, "batonpass", NOOP)
    assert b.phase == "midturn_switch"
    assert b.request(0).kind == "switch" and b.request(1).kind == "wait"
    b.step({0: Action.switch(1)})
    cune = b.sides[0].active
    assert cune.species.id == "suicune" and cune.boosts["spa"] == 1 and cune.boosts["spd"] == 1
    assert b.phase == "move" and b.turn == 2


def test_pursuit_doubles_on_switch(dex):
    t = mk(dex, "houndoom", ["pursuit"])          # Dark is Special in gen 3; no Sand Stream noise
    b = make_battle(dex, [t], [dummy(dex, "regice"), dummy(dex)])
    gengar = b.sides[1].active
    hp0 = gengar.hp
    turn(b, "pursuit", NOOP)
    normal = hp0 - gengar.hp
    b2 = make_battle(dex, [t], [dummy(dex, "regice"), dummy(dex)])
    g2 = b2.sides[1].active
    hp0 = g2.hp
    turn(b2, "pursuit", Action.switch(1))
    boosted = hp0 - g2.hp
    assert normal > 0 and boosted > normal * 1.8
    assert b2.sides[1].active.species.id == "registeel"   # the switch still happens


def test_counter_returns_double_physical_only(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["counter"])], [mk(dex, "aerodactyl", ["rockslide", "crunch"])])
    lax, ttar = b.sides[0].active, b.sides[1].active
    hp0 = lax.hp
    turn(b, "counter", "rockslide")
    taken = hp0 - lax.hp
    assert taken > 0 and ttar.maxhp - ttar.hp == 2 * taken
    ttar.hp = ttar.maxhp
    turn(b, "counter", "crunch")        # Crunch is Special in gen 3 -> Counter fails
    assert ttar.hp == ttar.maxhp


def test_focus_punch_loses_focus_when_hit(dex):
    b = make_battle(dex, [mk(dex, "machamp", ["focuspunch"])], [mk(dex, "blissey", ["seismictoss", NOOP])])
    bliss = b.sides[1].active
    turn(b, "focuspunch", "seismictoss")
    assert bliss.hp == bliss.maxhp and any("lost its focus" in line for line in b.log_lines)
    turn(b, "focuspunch", NOOP)
    assert bliss.hp < bliss.maxhp


def test_hyper_beam_recharge_and_struggle(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["hyperbeam"])], [dummy(dex)])
    turn(b, "hyperbeam", NOOP)
    assert b.legal_actions(0) == [Action.recharge()]
    turn(b, Action.recharge(), NOOP)
    assert b.legal_actions(0)[0].move_id == "hyperbeam"
    b.sides[0].active.moves[0].pp = 0
    assert b.legal_actions(0) == [Action.struggle()]
    hp0 = b.sides[0].active.hp
    turn(b, Action.struggle(), NOOP)
    assert b.sides[0].active.hp < hp0                # recoil


def test_struggle_is_typeless_and_ignores_rock_head(dex):
    # typeless: hits a Ghost (Normal would be immune); recoil applies even with Rock Head
    b = make_battle(dex, [mk(dex, "aerodactyl", ["rockslide"], ability="rockhead")], [dummy(dex, "gengar")])
    aero, gengar = b.sides[0].active, b.sides[1].active
    aero.moves[0].pp = 0
    assert b.legal_actions(0) == [Action.struggle()]
    turn(b, Action.struggle(), NOOP)
    assert gengar.hp < gengar.maxhp
    assert aero.hp < aero.maxhp
    # ordinary recoil (Double-Edge) is blocked by Rock Head
    b2 = make_battle(dex, [mk(dex, "aerodactyl", ["doubleedge"], ability="rockhead")], [dummy(dex)])
    turn(b2, "doubleedge", NOOP)
    assert b2.sides[0].active.hp == b2.sides[0].active.maxhp


def test_solar_beam_charges_unless_sunny(dex):
    b = make_battle(dex, [mk(dex, "venusaur", ["solarbeam", "sunnyday"])], [dummy(dex, "swampert")])
    pert = b.sides[1].active
    turn(b, "solarbeam", NOOP)
    assert pert.hp == pert.maxhp and "twoturnmove" in b.sides[0].active.volatiles
    assert [a.move_id for a in b.legal_actions(0)] == ["solarbeam"]
    turn(b, "solarbeam", NOOP)
    assert pert.hp < pert.maxhp
    b2 = make_battle(dex, [mk(dex, "venusaur", ["solarbeam", "sunnyday"])], [dummy(dex, "swampert")])
    turn(b2, "sunnyday", NOOP)
    hp0 = b2.sides[1].active.hp
    turn(b2, "solarbeam", NOOP)
    assert b2.sides[1].active.hp < hp0


def test_taunt_torment_encore_restrictions(dex):
    b = make_battle(dex, [mk(dex, "gengar", ["taunt", "torment", NOOP])], [mk(dex, "blissey", ["softboiled", "seismictoss", "toxic"])])
    turn(b, "taunt", "seismictoss")
    assert [a.move_id for a in b.legal_actions(1) if a.kind == "move"] == ["seismictoss"]
    turn(b, "torment", "seismictoss")
    assert "seismictoss" not in [a.move_id for a in b.legal_actions(1)]
    b2 = make_battle(dex, [mk(dex, "gengar", ["encore", NOOP])], [mk(dex, "blissey", ["softboiled", "seismictoss"])])
    turn(b2, NOOP, "seismictoss")
    turn(b2, "encore", "softboiled")            # Blissey's last move was Seismic Toss
    assert [a.move_id for a in b2.legal_actions(1) if a.kind == "move"] == ["seismictoss"]


def test_perish_song_and_destiny_bond(dex):
    b = make_battle(dex, [mk(dex, "celebi", ["perishsong", NOOP])], [dummy(dex), dummy(dex, "snorlax")])
    turn(b, "perishsong", NOOP)
    assert b.sides[1].active.volatiles["perishsong"]["duration"] == 3
    turn(b, NOOP, NOOP)
    turn(b, NOOP, NOOP)
    assert not b.sides[1].active.fainted
    turn(b, NOOP, NOOP)
    # the faster Celebi's count reaches 0 first; it was P1's last Pokemon, so P2 wins on the spot and
    # Registeel's own Perish Song never resolves (Showdown checks for a winner after every end-of-turn effect)
    assert b.sides[0].active.fainted and b.ended and b.winner == 1 and not b.sides[1].team[0].fainted
    b2 = make_battle(dex, [mk(dex, "gengar", ["destinybond"])], [mk(dex, "tyranitar", ["crunch"])])
    b2.sides[0].active.hp = 1
    turn(b2, "destinybond", "crunch")
    assert b2.sides[0].active.fainted and b2.sides[1].active.fainted


def test_leech_seed_drains_and_rapid_spin_clears(dex):
    b = make_battle(dex, [mk(dex, "celebi", ["leechseed", NOOP])], [mk(dex, "starmie", ["rapidspin", NOOP])])
    star, cel = b.sides[1].active, b.sides[0].active
    cel.hp = 100
    turn(b, "leechseed", NOOP)
    assert "leechseed" in star.volatiles
    assert star.hp == star.maxhp - star.maxhp // 8 and cel.hp == 100 + star.maxhp // 8
    turn(b, NOOP, "rapidspin")
    assert "leechseed" not in star.volatiles


def test_heal_moves_fail_at_full_hp_and_wish(dex):
    b = make_battle(dex, [mk(dex, "blissey", ["softboiled", "wish", NOOP])], [dummy(dex, "snorlax")])
    turn(b, "softboiled", NOOP)
    assert any("HP is full" in line for line in b.log_lines)
    bliss = b.sides[0].active
    bliss.hp = 100
    turn(b, "wish", NOOP)
    assert bliss.hp == 100                          # Wish lands next turn
    turn(b, NOOP, NOOP)
    assert bliss.hp == 100 + bliss.maxhp // 2 and any("wish came true" in line for line in b.log_lines)


def test_haze_and_psych_up(dex):
    b = make_battle(dex, [mk(dex, "suicune", ["calmmind", "haze"])], [mk(dex, "snorlax", ["curse", "psychup", NOOP])])
    turn(b, "calmmind", "curse")
    cune, lax = b.sides[0].active, b.sides[1].active
    assert cune.boosts["spa"] == 1 and lax.boosts["atk"] == 1 and lax.boosts["spe"] == -1
    turn(b, "calmmind", "psychup")
    assert lax.boosts == cune.boosts
    turn(b, "haze", NOOP)
    assert all(v == 0 for v in cune.boosts.values()) and all(v == 0 for v in lax.boosts.values())


# ------------------------------------------------------------------ protocol / determinism
def test_faint_replacement_flow(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["earthquake"], evs={"atk": 252})], [mk(dex, "jolteon", [NOOP]), dummy(dex)])
    turn(b, "earthquake", NOOP)
    assert b.phase == "switch"
    assert b.request(1).kind == "switch" and b.request(0).kind == "wait"
    with pytest.raises(ValueError):
        b.step({})
    b.step({1: Action.switch(1)})
    assert b.phase == "move" and b.sides[1].active.species.id == "registeel"


def test_illegal_action_rejected(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["earthquake"])], [mk(dex, "jolteon", [NOOP])])
    with pytest.raises(ValueError):
        b.step({0: Action.move(3), 1: Action.move(0)})


def test_determinism_and_clone(dex):
    import random

    from engine import random_team
    t0, t1 = random_team(dex, seed=5), random_team(dex, seed=6)

    def play(b, rng):
        while not b.ended:
            ch = {}
            for s in (0, 1):
                r = b.request(s)
                if r.kind not in ("wait", "end"):
                    ch[s] = rng.choice(r.actions)
            b.step(ch)
        return b.log_lines

    a = play(make_battle(dex, t0, t1, luck=True, seed=42), random.Random(0))
    bb = play(make_battle(dex, t0, t1, luck=True, seed=42), random.Random(0))
    assert a == bb
    b = make_battle(dex, t0, t1, luck=True, seed=42)
    c = b.clone()
    play(c, random.Random(1))
    assert not b.ended and b.turn == 0 and c.ended
