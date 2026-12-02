"""Rules schema: validity, conflicts, presets; and the engine honouring each rule."""

import pytest

from conftest import Action, make_battle, mk, turn
from engine import PRESETS, Rules, random_team, validate_team
from engine.rules import FIELD_MAP, schema
from engine.team import TeamValidationError

NOOP = "zapcannon"


def rules(preset="gen3_ou", **values):
    return Rules(values=values, preset=preset)


def battle(dex, t0, t1, r, seed=1):
    return make_battle(dex, t0, t1, seed=seed, rules=r)


# ------------------------------------------------------------------ schema
def test_presets_are_complete_and_valid():
    for name, values in PRESETS.items():
        assert set(values) == set(FIELD_MAP), name
        Rules(preset=name)                       # must not raise
    assert len(Rules().vector()) == Rules.vector_size()
    assert schema()["fields"] and len(schema()["presets"]) == 6


def test_enum_prevents_contradictions_and_rejects_unknown_values():
    with pytest.raises(ValueError):
        rules(struggle="banana")
    with pytest.raises(ValueError):
        rules(not_a_rule=True)
    with pytest.raises(ValueError):
        rules(level=0)
    # dependent options are normalised (derived) when their prerequisite is missing
    r = rules(special_stat="single")                       # needs the DV formula
    assert r["special_stat"] == "split" and r.derived == ["special_stat"]
    assert rules(special_stat="single", stat_formula="dv_statexp")["special_stat"] == "single"
    r = rules(held_items=False, item_clause=True)
    assert r["item_clause"] is False and r["evasion_items_clause"] is False
    assert set(r.derived) == {"item_clause", "evasion_items_clause"}
    r = rules(weather="none", sandstorm_damage="eighth")
    assert r["sandstorm_damage"] == "sixteenth"
    # not-yet-available options are rejected unless left at their default
    with pytest.raises(ValueError):
        rules(type_chart="gen6_plus")                        # option reserved, data not built
    assert rules(team_preview=True)["team_preview"] is True
    r = rules(open_info=["pokemon", "moves", "abilities", "items"])
    assert r["open_info"] == ["pokemon", "moves", "abilities", "items"] and r.reveals("moves")
    r = rules(abilities=False, held_items=False, open_info=["pokemon", "abilities", "items"])
    assert r["open_info"] == ["pokemon"] and "open_info" in r.derived
    with pytest.raises(ValueError):
        rules(open_info=["banana"])
    assert rules(species_pool="gen1").gen == 1 and Rules(preset="gen2_ou").gen == 2
    assert Rules(preset="gen1_ou").chart == "gen1" and rules().chart == "gen2_5"
    assert rules(species_pool="gen3", type_chart="gen1").chart == "gen1"   # pool and chart are independent


def test_sample_always_valid_and_engine_available():
    import random
    rng = random.Random(0)
    gens = set()
    bag = set()
    sizes = set()
    far = 0
    for _ in range(80):
        r = Rules.sample(rng)
        r.validate()
        gens.add(r.gen)
        bag.add(r["bag_items"])
        sizes.add(r["team_size"])
        diffs = sum(1 for k, v in r.values.items() if PRESETS[r.preset].get(k) != v)
        if diffs >= 8:
            far += 1
        assert r.chart != "gen6_plus"
        assert r["category_rule"] == "by_type"
    assert gens <= {1, 2, 3} and len(gens) >= 2
    assert True in bag and False in bag
    assert len(sizes) >= 3
    assert far >= 20          # independent draws, not a handful of flips off a preset


def test_round_trip_and_summary():
    r = Rules(values={"sleep_clause": False}, preset="gen2_ou", banned_moves=["explosion"])
    d = r.to_dict()
    r2 = Rules.from_dict(d)
    assert r2.values == r.values and r2.banned_moves == ["explosion"]
    assert r2.summary() == "[Gen 2] OU (modified)"
    assert Rules(preset="gen1_ou").summary() == "[Gen 1] OU"
    assert Rules(preset="gen1_ou").generation_mechanics == "gen1"
    assert Rules(preset="gen3_ou").generation_mechanics == "gen3"
    # Removed UU / NU presets still load (redirected to OU) so old saves do not break.
    assert Rules(preset="gen3_uu").preset == "gen3_ou"
    assert Rules(values={"tier": "nu"}).values["tier"] == "ou"


# ------------------------------------------------------------------ team validation under rules
def test_tier_banlists_and_clauses(dex):
    ou = Rules(preset="gen3_ou")
    ttar = mk(dex, "tyranitar", ["rockslide"])
    validate_team(dex, [ttar], ou)
    # Custom bans replace the old UU ladder for narrowing the pool.
    with pytest.raises(TeamValidationError):
        validate_team(dex, [ttar], Rules(values={"tier": "custom"}, banned_species=["tyranitar"]))
    validate_team(dex, [ttar], Rules(preset="gen3_ubers"))
    # Species Clause off allows duplicates
    with pytest.raises(TeamValidationError):
        validate_team(dex, [ttar, ttar], ou)
    validate_team(dex, [ttar, ttar], rules(species_clause=False))
    # Item Clause
    two = [mk(dex, "tyranitar", ["rockslide"], item="leftovers"), mk(dex, "blissey", ["softboiled"], item="leftovers")]
    validate_team(dex, two, ou)
    with pytest.raises(TeamValidationError):
        validate_team(dex, two, rules(item_clause=True))
    # Sleep Moves Clause
    with pytest.raises(TeamValidationError):
        validate_team(dex, [mk(dex, "breloom", ["spore"])], rules(sleep_moves_clause=True))
    # Speed Pass Clause (gen 3 OU) vs Ubers (off)
    passer = mk(dex, "jolteon", ["batonpass", "agility"])
    with pytest.raises(TeamValidationError):
        validate_team(dex, [passer], ou)
    validate_team(dex, [passer], rules(speed_pass_clause=False))
    with pytest.raises(TeamValidationError):        # Showdown's [Gen 3] Ubers bans Baton Pass outright
        validate_team(dex, [passer], Rules(preset="gen3_ubers"))
    # Baton Pass + Mean Look combo ban toggles with the clause
    trapper = mk(dex, "umbreon", ["batonpass", "meanlook"])
    with pytest.raises(TeamValidationError):
        validate_team(dex, [trapper], ou)
    validate_team(dex, [trapper], rules(baton_pass_trap_clause=False))
    # EV limits are not checked under the DV formula (EVs are ignored)
    heavy = mk(dex, "snorlax", ["bodyslam"], evs={"hp": 252, "atk": 252, "def": 252})
    with pytest.raises(TeamValidationError):
        validate_team(dex, [heavy], ou)
    validate_team(dex, [heavy], Rules(preset="gen2_ou"))


def test_random_teams_are_legal_under_every_preset(dex):
    import random
    for name in PRESETS:
        r = Rules(preset=name)
        team = random_team(dex, rng=random.Random(7), rules=r)
        validate_team(dex, team, r)


# ------------------------------------------------------------------ engine behaviour per rule
def test_stat_formula_and_single_special(dex):
    # Gen 1-2 DV formula, maxed stat exp (+63, sqrt capped at 255): Tyranitar Atk = (134+15)*2 + 63 + 5 = 366;
    # HP = (100+15)*2 + 63 + 110 = 403 (Showdown's [Gen 2] values)
    b = battle(dex, [mk(dex, "tyranitar", [NOOP], evs={"atk": 252}, nature="adamant")], [mk(dex, "gengar", [NOOP])], Rules(preset="gen2_ou"))
    t = b.sides[0].active
    assert t.stats["atk"] == 366 and t.stats["hp"] == 403          # nature and EVs ignored
    b1 = battle(dex, [mk(dex, "tyranitar", [NOOP])], [mk(dex, "gengar", [NOOP])], Rules(preset="gen1_ou"))
    t1 = b1.sides[0].active
    assert t1.stats["spd"] == t1.stats["spa"]                       # single Special stat
    assert t1.ability == "" and b1.field.weather is None            # no abilities: no Sand Stream


def test_items_and_abilities_switches(dex):
    r = rules(held_items=False, abilities=False)
    b = battle(dex, [mk(dex, "tyranitar", [NOOP], item="leftovers")], [mk(dex, "gyarados", [NOOP])], r)
    t = b.sides[0].active
    assert t.item is None and t.ability == ""
    assert t.boosts["atk"] == 0                                     # Gyarados' Intimidate is off
    assert b.field.weather is None


def test_sleep_rules(dex):
    # gen 2 (Showdown gen 2 mod): 1-6 turns, and the Pokemon acts on the turn it wakes up
    b = battle(dex, [mk(dex, "breloom", ["spore", NOOP])], [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], Rules(preset="gen2_ou"))
    lax, bre = b.sides[1].active, b.sides[0].active
    turn(b, "spore", "bodyslam")                                   # Spore lands; Snorlax's sleep turn: timer 2 -> 1
    assert lax.status == "slp" and lax.status_state["time"] == 1
    turn(b, NOOP, "bodyslam")                                      # timer hits 0: wakes and attacks (gen 2)
    assert lax.status is None and bre.hp < bre.maxhp
    # gen 3: acts on the turn it wakes
    b3 = battle(dex, [mk(dex, "breloom", ["spore", NOOP])], [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], Rules(preset="gen3_ou"))
    bre3 = b3.sides[0].active
    turn(b3, "spore", "bodyslam")
    turn(b3, NOOP, "bodyslam")                                     # wakes and attacks
    assert b3.sides[1].active.status is None and bre3.hp < bre3.maxhp


def test_freeze_rules(dex):
    for preset, expect_frozen in (("gen1_ou", True), ("gen3_ou", True)):
        b = battle(dex, [mk(dex, "jynx", [NOOP])], [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], Rules(preset=preset))
        lax = b.sides[1].active
        lax.status = "frz"
        lax.status_state = {}
        turn(b, NOOP, "bodyslam")
        assert (lax.status == "frz") == expect_frozen               # NoLuckRNG never thaws (20% and 10% < 50%)
    # permanent freeze: only a Fire move thaws
    b = battle(dex, [mk(dex, "charizard", ["flamethrower"])], [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], Rules(preset="gen1_ou"))
    lax = b.sides[1].active
    lax.status = "frz"
    turn(b, "flamethrower", "bodyslam")
    assert lax.status is None


def test_toxic_switch_and_leech_seed_counter(dex):
    # gen 2 (Showdown gen 2 mod): status and Leech Seed damage land right after Snorlax's own move; Leech Seed
    # is a flat 1/8 and does not touch the Toxic counter
    r = Rules(preset="gen2_ou")
    b = battle(dex, [mk(dex, "celebi", ["toxic", "leechseed", NOOP])], [mk(dex, "snorlax", [NOOP], ability="thickfat"), mk(dex, "swampert", [NOOP])], r)
    lax = b.sides[1].active
    turn(b, "toxic", NOOP)
    assert lax.status == "tox"
    d1 = lax.maxhp - lax.hp
    assert d1 == lax.maxhp // 16
    turn(b, "leechseed", NOOP)                 # toxic 2/16 then leech seed 1/8
    d2 = lax.maxhp - lax.hp - d1
    assert d2 == 2 * (lax.maxhp // 16) + lax.maxhp // 8
    turn(b, NOOP, Action.switch(1))
    # Showdown master 567c1ce tox.onSwitchOut. data/raw/showdown is still pinned at 2ddfa04, which predates this rule
    # (its gen 2 tox only converts on switch-in), so this test follows the parity commit, not the pinned copy.
    assert lax.status == "psn"                 # regular poison from the switch-out
    turn(b, NOOP, Action.switch(0))
    assert lax.status == "psn"                 # and still regular poison once it switches back in
    # gen 1: 1/16 poison, and Leech Seed shares (and advances) the Toxic counter
    r1 = Rules(preset="gen1_ou")
    b1 = battle(dex, [mk(dex, "celebi", ["toxic", "leechseed", NOOP])], [mk(dex, "snorlax", [NOOP], ability="thickfat")], r1)
    lax1 = b1.sides[1].active
    turn(b1, "toxic", NOOP)
    assert lax1.maxhp - lax1.hp == lax1.maxhp // 16
    hp = lax1.hp
    turn(b1, "leechseed", NOOP)                # toxic 2/16 then leech seed 3/16
    assert hp - lax1.hp == 2 * (lax1.maxhp // 16) + 3 * (lax1.maxhp // 16)


def test_struggle_gen1_is_normal_type_with_half_recoil(dex):
    b = battle(dex, [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], [mk(dex, "gengar", [NOOP])], Rules(preset="gen1_ou"))
    lax, gengar = b.sides[0].active, b.sides[1].active
    lax.moves[0].pp = 0
    turn(b, Action.struggle(), NOOP)
    assert gengar.hp == gengar.maxhp           # Ghost is immune to Normal-type Struggle
    assert lax.hp == lax.maxhp                 # no damage dealt -> no recoil
    b3 = battle(dex, [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], [mk(dex, "regirock", [NOOP])], Rules(preset="gen1_ou"))
    lax3, rock = b3.sides[0].active, b3.sides[1].active
    lax3.moves[0].pp = 0
    turn(b3, Action.struggle(), NOOP)
    dealt = rock.maxhp - rock.hp
    assert dealt > 0 and abs((lax3.maxhp - lax3.hp) - dealt / 2) <= 1


def test_weather_rules(dex):
    # gen 2: Sand Stream does nothing, Rain Dance works, sand from a move would chip 1/8
    b = battle(dex, [mk(dex, "tyranitar", ["raindance"])], [mk(dex, "kingdra", [NOOP])], Rules(preset="gen2_ou"))
    assert b.field.weather is None
    turn(b, "raindance", NOOP)
    assert b.field.weather == "raindance"
    # gen 1: weather moves fail
    b1 = battle(dex, [mk(dex, "tyranitar", ["raindance"])], [mk(dex, "kingdra", [NOOP])], Rules(preset="gen1_ou"))
    turn(b1, "raindance", NOOP)
    assert b1.field.weather is None and "But it failed!" in b1.log_lines


def test_spikes_layers_rule(dex):
    b = battle(dex, [mk(dex, "forretress", ["spikes"])], [mk(dex, "snorlax", [NOOP], ability="thickfat")], Rules(preset="gen2_ou"))
    turn(b, "spikes", NOOP)
    turn(b, "spikes", NOOP)
    assert b.sides[1].conditions["spikes"]["layers"] == 1
    b1 = battle(dex, [mk(dex, "forretress", ["spikes"])], [mk(dex, "snorlax", [NOOP], ability="thickfat")], Rules(preset="gen1_ou"))
    turn(b1, "spikes", NOOP)
    assert "spikes" not in b1.sides[1].conditions


def test_crit_rules_change_damage(dex):
    # crit / non-crit damage ratio: gen 3 x2, gen 1 (2L+5)/(L+5) = 1.952 at level 100
    def damage(preset, crit):
        b = battle(dex, [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], [mk(dex, "regirock", [NOOP])], Rules(preset=preset))
        # crit rolls only: 1/16 in gen 3, Snorlax's 15/256 in gen 1 (other x/256 rolls are gen 1 accuracy)
        b.rng.chance = lambda n, d=1: (crit if (n, d) in ((1, 16), (15, 256)) else n / d > 0.5)
        rock = b.sides[1].active
        turn(b, "bodyslam", NOOP)
        assert ("A critical hit!" in b.log_lines) == crit
        return rock.maxhp - rock.hp
    r3 = damage("gen3_ou", True) / damage("gen3_ou", False)
    r1 = damage("gen1_ou", True) / damage("gen1_ou", False)
    assert 1.9 <= r3 <= 2.05 and 1.85 <= r1 <= 1.99 and r1 < r3


def test_hyper_beam_no_recharge_after_ko_in_gen1(dex):
    b = battle(dex, [mk(dex, "snorlax", ["hyperbeam"], ability="thickfat")], [mk(dex, "jynx", [NOOP]), mk(dex, "regirock", [NOOP])], Rules(preset="gen1_ou"))
    b.sides[1].active.hp = 60
    turn(b, "hyperbeam", NOOP)
    assert b.sides[1].team[0].fainted
    b.step({1: Action.switch(1)})
    assert "mustrecharge" not in b.sides[0].active.volatiles


def test_switch_priority_clause_off_means_player_one_first(dex):
    r = rules(switch_priority_clause=False)
    b = battle(dex, [mk(dex, "snorlax", [NOOP], ability="thickfat"), mk(dex, "regirock", [NOOP])],
               [mk(dex, "jolteon", [NOOP]), mk(dex, "gengar", [NOOP])], r)
    turn(b, Action.switch(1), Action.switch(1))
    i_p1 = b.log_lines.index("P1 sent out Regirock!")
    i_p2 = b.log_lines.index("P2 sent out Gengar!")
    assert i_p1 < i_p2                          # slower player 1 still switches first


def test_self_ko_clause(dex):
    r = rules(self_ko_clause=True)
    b = battle(dex, [mk(dex, "snorlax", ["selfdestruct"], ability="thickfat", evs={"atk": 252})], [mk(dex, "jolteon", [NOOP])], r)
    turn(b, "selfdestruct", NOOP)
    assert b.ended and b.winner == 1            # the exploder loses instead of a tie
    b2 = battle(dex, [mk(dex, "snorlax", ["selfdestruct"], ability="thickfat", evs={"atk": 252})], [mk(dex, "jolteon", [NOOP])], rules(self_ko_clause=False))
    turn(b2, "selfdestruct", NOOP)
    assert b2.ended and b2.winner is None


def test_status_stat_glitch(dex):
    r = Rules(preset="gen1_ou")
    b = battle(dex, [mk(dex, "jolteon", ["thunderwave"])], [mk(dex, "starmie", ["agility"])], r)
    star = b.sides[1].active
    turn(b, "thunderwave", "agility")           # Jolteon faster: paralysis lands, then Agility recalculates stats
    assert star.status == "par"
    assert b.action_speed(star) == star.stage_stat("spe")   # paralysis Speed drop undone by the stat change
