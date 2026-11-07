"""Regression tests for the Gen 3 OU Showdown differential audit (10,000 samples, Showdown 3661ce4).

Each test reproduces one reviewed finding (audit case ids in the comments) in a minimal, deterministic
position and asserts Showdown's behaviour; the rule tests check that the rule presets and options match
Showdown's formats and per-generation mods.
"""

from types import SimpleNamespace

import pytest

from conftest import NoLuckRNG, make_battle, mk, turn
from engine import Action, Dex, Rules, validate_team
from engine.battle import ActiveMove
from engine.stats import apply_modifier, chain_modifiers, modifier_4096
from engine.team import lowers_accuracy_surely

NOOP = "zapcannon"   # 50% accuracy: never hits under NoLuckRNG


class ForceRNG(NoLuckRNG):
    """NoLuckRNG in which the listed (numerator, denominator) chances always succeed."""

    def __init__(self, seed, force=()):
        super().__init__(seed)
        self.force = set(force)

    def chance(self, numerator, denominator=1):
        return (numerator, denominator) in self.force or super().chance(numerator, denominator)


def forced(b, *force):
    b.rng = ForceRNG(1, force)
    return b


def logged(b, text):
    return any(text in line for line in b.log_lines)


# ------------------------------------------------------------------ Explosion / Self-Destruct (cases 240, 41)
def _selfdestruct_damage(dex, atk_stage):
    b = make_battle(dex, [mk(dex, "snorlax", ["selfdestruct"], ability="thickfat"), mk(dex, "blissey", [NOOP])],
                    [mk(dex, "registeel", [NOOP]), mk(dex, "celebi", [NOOP])])
    b.sides[0].active.boosts["atk"] = atk_stage
    steel = b.sides[1].team[0]
    turn(b, "selfdestruct", NOOP)
    assert b.sides[0].team[0].fainted and b.sides[0].team[0].boosts["atk"] == 0   # reset once the move is over
    return steel.maxhp - steel.hp


def test_self_destruct_keeps_the_users_attack_stages(dex):
    dropped, neutral, boosted = (_selfdestruct_damage(dex, s) for s in (-1, 0, 2))
    assert dropped < neutral < boosted


# ------------------------------------------------------------------ Beat Up (cases 1130, 637, 410, 885)
def _beat_up(dex, screen=False, crit=False):
    team = [mk(dex, "umbreon", ["beatup"]), mk(dex, "snorlax", [NOOP]), mk(dex, "gengar", [NOOP])]
    b = make_battle(dex, team, [mk(dex, "blissey", [NOOP])])
    if screen:
        b.sides[1].conditions["lightscreen"] = {"duration": 5}
    if crit:
        forced(b, (1, 16))
    bliss = b.sides[1].active
    turn(b, "beatup", NOOP)
    return b, bliss.maxhp - bliss.hp


def test_beat_up_is_blocked_by_protect(dex):
    b = make_battle(dex, [mk(dex, "umbreon", ["beatup"]), mk(dex, "snorlax", [NOOP])], [mk(dex, "blissey", ["protect"])])
    bliss = b.sides[1].active
    turn(b, "beatup", "protect")
    assert bliss.hp == bliss.maxhp and logged(b, "protected itself")


def test_beat_up_hits_per_member_and_respects_crits_and_light_screen(dex):
    b, plain = _beat_up(dex)
    assert logged(b, "Hit 3 time(s)!")
    _, screened = _beat_up(dex, screen=True)
    _, crit = _beat_up(dex, crit=True)
    assert screened < plain < crit            # special: Light Screen halves it; each hit can crit (x2)


def test_beat_up_hits_in_showdown_slot_order(dex):
    b = make_battle(dex, [mk(dex, "snorlax", [NOOP]), mk(dex, "umbreon", ["beatup"]), mk(dex, "gengar", [NOOP])],
                    [mk(dex, "blissey", [NOOP])])
    turn(b, Action.switch(1), NOOP)             # Umbreon swaps places with Snorlax in the slot order
    assert [p.species.id for p in b.sides[0].slot_order] == ["umbreon", "snorlax", "gengar"]
    turn(b, "beatup", NOOP)
    attackers = [line.split("'s attack")[0] for line in b.log_lines if line.endswith("'s attack!")]
    assert attackers == ["Umbreon", "Snorlax", "Gengar"]


# ------------------------------------------------------------------ multi-hit vs Substitute (case 5062)
def test_rock_blast_hits_a_substitute_with_every_hit(dex):
    b = make_battle(dex, [mk(dex, "registeel", ["rockblast"])], [mk(dex, "blissey", [NOOP])])
    bliss = b.sides[1].active
    bliss.volatiles["substitute"] = {"hp": 500}
    turn(b, "rockblast", NOOP)
    assert sum("substitute took damage" in line for line in b.log_lines) == 2 and bliss.hp == bliss.maxhp
    # a hit that breaks the Substitute lets the next one reach the Pokemon
    b2 = make_battle(dex, [mk(dex, "registeel", ["rockblast"])], [mk(dex, "blissey", [NOOP])])
    bliss2 = b2.sides[1].active
    bliss2.volatiles["substitute"] = {"hp": 1}
    turn(b2, "rockblast", NOOP)
    assert "substitute" not in bliss2.volatiles and bliss2.hp < bliss2.maxhp


# ------------------------------------------------------------------ Trace (cases 230, 121, 4226)
def test_trace_does_not_start_the_copied_ability_and_reverts_on_switch(dex):
    b = make_battle(dex, [mk(dex, "gardevoir", [NOOP], ability="trace"), mk(dex, "snorlax", [NOOP])],
                    [mk(dex, "gyarados", [NOOP], ability="intimidate")])
    gard, gyara = b.sides[0].team[0], b.sides[1].active
    assert gard.ability == "intimidate" and gyara.boosts["atk"] == 0     # traced Intimidate did not activate
    turn(b, Action.switch(1), NOOP)
    assert gard.ability == "trace"


# ------------------------------------------------------------------ Wish (cases 976, 1)
def test_wish_heals_half_of_the_recipients_max_hp(dex):
    b = make_battle(dex, [mk(dex, "blissey", ["wish", NOOP]), mk(dex, "dugtrio", [NOOP], ability="arenatrap")],
                    [mk(dex, "registeel", [NOOP])])
    dug = b.sides[0].team[1]
    dug.hp = 25
    turn(b, "wish", NOOP)
    turn(b, Action.switch(1), NOOP)
    assert dug.hp == 25 + dug.maxhp // 2


# ------------------------------------------------------------------ Memento (case 709)
def test_memento_faints_its_user_even_when_clear_body_blocks_the_drops(dex):
    b = make_battle(dex, [mk(dex, "gardevoir", ["memento"]), mk(dex, "snorlax", [NOOP])],
                    [mk(dex, "metagross", [NOOP], ability="clearbody")])
    turn(b, "memento", NOOP)
    assert b.sides[0].team[0].fainted and b.sides[1].active.boosts["atk"] == 0
    assert b.phase == "switch"                  # gen 3: the faint cancels the rest of the turn


# ------------------------------------------------------------------ Destiny Bond (case 2331)
def test_destiny_bond_ends_when_paralysis_stops_the_next_move(dex):
    b = make_battle(dex, [mk(dex, "gengar", ["destinybond", "shadowball"])],
                    [mk(dex, "snorlax", ["nightshade"], ability="thickfat")])
    gengar, lax = b.sides[0].active, b.sides[1].active
    turn(b, "destinybond", "nightshade")        # bond set; 100 damage
    gengar.status = "par"
    forced(b, (1, 4))
    turn(b, "shadowball", "nightshade")         # Snorlax first (paralysis), then Gengar is fully paralyzed
    assert "destinybond" not in gengar.volatiles and not gengar.fainted
    turn(b, "shadowball", "nightshade")         # Snorlax KOs Gengar: no bond any more
    assert gengar.fainted and not lax.fainted


# ------------------------------------------------------------------ Perish Song (cases 325, 397)
def test_perish_song_faints_both_last_pokemon_for_a_tie(dex):
    b = make_battle(dex, [mk(dex, "celebi", ["perishsong", NOOP])], [mk(dex, "registeel", [NOOP])])
    turn(b, "perishsong", NOOP)
    for _ in range(3):
        turn(b, NOOP, NOOP)
    assert b.ended and b.winner is None and b.sides[0].active.fainted and b.sides[1].active.fainted


# ------------------------------------------------------------------ Sleep Clause Mod (cases 415, 1295)
def test_rest_does_not_count_for_sleep_clause(dex):
    b = make_battle(dex, [mk(dex, "breloom", ["spore", NOOP], ability="effectspore")],
                    [mk(dex, "snorlax", ["rest", NOOP], ability="thickfat"), mk(dex, "blissey", [NOOP])])
    lax = b.sides[1].active
    lax.hp = 100
    turn(b, NOOP, "rest")
    assert lax.status == "slp"
    turn(b, "spore", Action.switch(1))
    assert b.sides[1].active.species.id == "blissey" and b.sides[1].active.status == "slp"


def test_effect_spore_sleep_is_blocked_by_sleep_clause(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"], ability="thickfat"), mk(dex, "blissey", [NOOP])],
                    [mk(dex, "breloom", [NOOP], ability="effectspore")])
    bliss = b.sides[0].team[1]
    bliss.status, bliss.status_state = "slp", {"time": 3, "self_inflicted": False}
    forced(b, (1, 10))                           # Effect Spore activates and rolls sleep
    turn(b, "bodyslam", NOOP)
    assert b.sides[0].active.status != "slp" and logged(b, "Sleep Clause Mod activated")


# ------------------------------------------------------------------ Sleep Talk and switching (cases 1008, 3113)
def test_sleep_talk_turns_are_added_back_on_switch_in(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["sleeptalk", "bodyslam"], ability="thickfat"), mk(dex, "blissey", [NOOP])],
                    [mk(dex, "registeel", [NOOP])])
    lax = b.sides[0].active
    lax.status, lax.status_state = "slp", {"time": 4, "self_inflicted": False, "skipped": 0}
    turn(b, "sleeptalk", NOOP)
    turn(b, "sleeptalk", NOOP)
    assert lax.status_state["time"] == 2 and lax.status_state["skipped"] == 2
    turn(b, Action.switch(1), NOOP)
    turn(b, Action.switch(0), NOOP)
    assert lax.status == "slp" and lax.status_state["time"] == 4 and lax.status_state["skipped"] == 0


# ------------------------------------------------------------------ Pursuit (cases 1128, 316) and Baton Pass
@pytest.mark.parametrize("rule, hits", [("direct", True), ("full_move", False)])
def test_pursuit_interception_and_full_paralysis(dex, rule, hits):
    b = make_battle(dex, [mk(dex, "snorlax", ["pursuit"], ability="thickfat")],
                    [mk(dex, "blissey", [NOOP]), mk(dex, "registeel", [NOOP])], rules=Rules(values={"pursuit_rule": rule}))
    b.sides[0].active.status = "par"
    forced(b, (1, 4))                            # would be fully paralyzed if the checks ran
    bliss = b.sides[1].active
    turn(b, "pursuit", Action.switch(1))
    assert (bliss.hp < bliss.maxhp) is hits      # gen 3 direct: hits anyway; gen 2 ordinary move: stopped


def test_pursuit_does_not_intercept_baton_pass(dex):
    # Showdown (3661ce4) Baton Pass sets skipBeforeSwitchOutEventFlag: Pursuit is not triggered by the pass and
    # hits the incoming Pokemon later in the turn at normal power (harness case 26)
    b = make_battle(dex, [mk(dex, "jolteon", ["batonpass"]), mk(dex, "snorlax", [NOOP], ability="thickfat")],
                    [mk(dex, "registeel", ["pursuit"])])
    jolt = b.sides[0].active
    turn(b, "batonpass", "pursuit")
    assert jolt.hp == jolt.maxhp and b.phase == "midturn_switch"
    b.step({0: Action.switch(1)})
    lax = b.sides[0].active
    assert lax.species.id == "snorlax" and lax.hp < lax.maxhp
    assert sum("used Pursuit" in line for line in b.log_lines) == 1 and b.phase == "move"


# ------------------------------------------------------------------ Baton Pass into Spikes (cases 327, 1827)
def test_baton_pass_into_a_spikes_ko_waits_for_the_replacement(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["batonpass"]), mk(dex, "snorlax", [NOOP], ability="thickfat"),
                          mk(dex, "blissey", [NOOP])],
                    [mk(dex, "gengar", ["shadowball"])])
    b.sides[0].conditions["spikes"] = {"layers": 3, "source": None}
    b.sides[0].team[1].hp = 1
    gengar = b.sides[1].active
    turn(b, "batonpass", "shadowball")
    b.step({0: Action.switch(1)})                # Snorlax faints to Spikes on entry
    assert b.sides[0].team[1].fainted and b.phase == "switch" and b.request(0).kind == "switch"
    assert gengar.moves[0].pp == gengar.moves[0].maxpp and not logged(b, "Gengar used Shadow Ball")


# ------------------------------------------------------------------ Mean Look (case 530)
def test_mean_look_ends_for_good_when_its_user_leaves(dex):
    b = make_battle(dex, [mk(dex, "umbreon", ["meanlook", NOOP]), mk(dex, "snorlax", [NOOP], ability="thickfat")],
                    [mk(dex, "registeel", [NOOP]), mk(dex, "blissey", [NOOP])])
    steel = b.sides[1].active
    turn(b, "meanlook", NOOP)
    assert "trapped" in steel.volatiles and not any(a.kind == "switch" for a in b.legal_actions(1))
    b.sides[0].conditions["spikes"] = {"layers": 3, "source": None}
    b.sides[0].team[1].hp = 1
    turn(b, Action.switch(1), NOOP)              # Snorlax faints to Spikes on entry...
    b.step({0: Action.switch(0)})                # ...and Umbreon comes straight back the same turn
    assert "trapped" not in steel.volatiles and any(a.kind == "switch" for a in b.legal_actions(1))


# ------------------------------------------------------------------ Meteor Mash into a Substitute (case 56)
def test_meteor_mash_self_boost_applies_through_a_substitute(dex):
    b = make_battle(dex, [mk(dex, "metagross", ["meteormash"])], [mk(dex, "blissey", [NOOP])])
    forced(b, (20, 100))
    b.sides[1].active.volatiles["substitute"] = {"hp": 500}
    turn(b, "meteormash", NOOP)
    assert b.sides[0].active.boosts["atk"] == 1


# ------------------------------------------------------------------ drain / recoil rounding (cases 179, 9, 308)
def test_drain_and_recoil_round_like_gen_3(dex):
    foes = [mk(dex, "dugtrio", [NOOP], ability="arenatrap"), mk(dex, "blissey", [NOOP])]   # Grass hits it hard
    b = make_battle(dex, [mk(dex, "celebi", ["gigadrain"])], foes)
    cel = b.sides[0].active
    cel.hp, b.sides[1].active.hp = 1, 83         # the audit's numbers: 83 damage dealt
    turn(b, "gigadrain", NOOP)
    assert cel.hp == 1 + 41                      # direct hit: rounded down (was 42)
    b2 = make_battle(dex, [mk(dex, "celebi", ["gigadrain"])], foes)
    cel2 = b2.sides[0].active
    cel2.hp = 1
    b2.sides[1].active.volatiles["substitute"] = {"hp": 83}
    turn(b2, "gigadrain", NOOP)
    assert cel2.hp == 1 + 42                     # into a Substitute: Showdown rounds up
    assert dex.move("doubleedge").recoil == (1, 3)
    b3 = make_battle(dex, [mk(dex, "snorlax", ["doubleedge"], ability="thickfat")],
                     [mk(dex, "blissey", [NOOP]), mk(dex, "celebi", [NOOP])])
    user = b3.sides[0].active
    b3.sides[1].active.hp = 77                   # 77 damage dealt
    turn(b3, "doubleedge", NOOP)
    assert user.maxhp - user.hp == 25            # rounded down (was 26)


# ------------------------------------------------------------------ Pressure (cases 1102, 116, 2762)
def _pressure_pp_used(dex, move):
    b = make_battle(dex, [mk(dex, "snorlax", [move], ability="thickfat")], [mk(dex, "zapdos", [NOOP])])
    slot = b.sides[0].active.moves[0]
    turn(b, move, NOOP)
    return slot.maxpp - slot.pp


@pytest.mark.parametrize("move, used", [("curse", 1), ("sunnyday", 2), ("haze", 2), ("spikes", 2),
                                        ("lightscreen", 1), ("bodyslam", 2)])
def test_pressure_follows_showdown_pressure_targets(dex, move, used):
    assert _pressure_pp_used(dex, move) == used


def test_pressure_on_a_sleep_talk_call_is_charged_to_sleep_talk(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["sleeptalk", "bodyslam"], ability="thickfat")], [mk(dex, "zapdos", [NOOP])])
    lax = b.sides[0].active
    lax.status, lax.status_state = "slp", {"time": 4, "self_inflicted": False}
    turn(b, "sleeptalk", NOOP)
    talk, slam = lax.moves
    assert talk.maxpp - talk.pp == 2 and slam.pp == slam.maxpp


# ------------------------------------------------------------------ Focus Punch (cases 1477, 5391)
def test_focus_punch_user_cannot_flinch_and_still_pays_pp_and_locks(dex):
    b = make_battle(dex, [mk(dex, "heracross", ["focuspunch", "megahorn"], ability="guts", item="choiceband")],
                    [mk(dex, "registeel", ["rockslide"])])
    forced(b, (30, 100))                         # Rock Slide's flinch chance
    hera = b.sides[0].active
    turn(b, "focuspunch", "rockslide")
    slot = hera.moves[0]
    assert not logged(b, "flinched") and logged(b, "lost its focus")
    assert slot.pp == slot.maxpp - 1 and hera.volatiles["choicelock"]["move"] == "focuspunch"


# ------------------------------------------------------------------ fixed-point modifiers (cases 120, 4972)
def test_modifiers_truncate_and_chain_like_showdown(dex):
    assert modifier_4096(1.1) == 4505 and modifier_4096((3277, 4096)) == 3277
    assert chain_modifiers(6144, 6144) == 9216
    b = make_battle(dex, [mk(dex, "heracross", ["brickbreak"], ability="guts", item="choiceband")],
                    [mk(dex, "blissey", [NOOP])])
    hera, bliss = b.sides[0].active, b.sides[1].active
    hera.status = "brn"
    atk = hera.stage_stat("atk")
    assert b.run_modify(hera, "on_modify_atk", atk, ActiveMove(dex.move("brickbreak")), bliss) == apply_modifier(atk, 9216)
    b2 = make_battle(dex, [mk(dex, "magneton", ["thunderbolt"], item="magnet")], [mk(dex, "blissey", [NOOP])])
    mag = b2.sides[0].active
    spa = mag.stage_stat("spa")
    assert b2.run_modify(mag, "on_modify_spa", spa, ActiveMove(dex.move("thunderbolt")), bliss) == apply_modifier(spa, 4505)


def test_paralysis_speed_is_chained_or_floored_by_rule(dex):
    swimmer = next(s for s in sorted(dex.species) if "swiftswim" in dex.species[s].abilities)
    b = make_battle(dex, [mk(dex, swimmer, [NOOP], ability="swiftswim")], [mk(dex, "blissey", [NOOP])])
    p = b.sides[0].active
    p.status, p.stats["spe"], b.field.weather = "par", 334, "raindance"
    assert b.action_speed(p) == 167              # one chained x0.5 (x1/4 * x2); rounding twice gave 168
    b2 = make_battle(dex, [mk(dex, "jolteon", [NOOP])], [mk(dex, "blissey", [NOOP])],
                     rules=Rules(values={"paralysis_speed": "half"}))
    jolt2 = b2.sides[0].active
    jolt2.status = "par"
    assert b2.action_speed(jolt2) == jolt2.stage_stat("spe") * 50 // 100


# ------------------------------------------------------------------ Thief after Knock Off (case 5130)
def test_thief_after_knock_off_works_but_the_item_is_lost_on_switch_in(dex):
    """Showdown master (Gens 3-4 knocked-off item fix): a knocked-off Pokemon can steal an item with Thief in gen 3,
    but loses it again the next time it switches in, silently (wide differential gen3ou case 478)."""
    b = make_battle(dex, [mk(dex, "umbreon", ["thief"]), mk(dex, "snorlax", [NOOP], ability="thickfat")],
                    [mk(dex, "snorlax", [NOOP], ability="thickfat", item="leftovers")])
    umb = b.sides[0].active
    umb.item_knocked_off = True
    turn(b, "thief", NOOP)
    assert umb.item == "leftovers"
    turn(b, Action.switch(1), NOOP)
    turn(b, Action.switch(0), NOOP)
    assert umb.item is None and umb.stale_item == "leftovers"



# ------------------------------------------------------------------ Encore (case 6614)
def test_encore_can_lock_sleep_talk(dex):
    b = make_battle(dex, [mk(dex, "gengar", ["encore", NOOP])], [mk(dex, "suicune", ["sleeptalk", "icebeam"])])
    sui = b.sides[1].active
    sui.status, sui.status_state = "slp", {"time": 3, "self_inflicted": False}
    turn(b, NOOP, "sleeptalk")
    turn(b, "encore", "sleeptalk")
    assert sui.volatiles.get("encore", {}).get("move") == "sleeptalk"


# ------------------------------------------------------------------ Imprison request visibility (case 2857)
def test_imprison_keeps_sealed_moves_selectable_but_they_fail(dex):
    b = make_battle(dex, [mk(dex, "gardevoir", ["imprison", "psychic"], ability="synchronize")],
                    [mk(dex, "starmie", ["psychic", "surf"])])
    turn(b, "imprison", "surf")
    assert "imprison" in b.sides[0].active.volatiles
    assert [a.move_id for a in b.legal_actions(1) if a.kind == "move"] == ["psychic", "surf"]   # nothing revealed
    turn(b, "psychic", "psychic")
    assert logged(b, "can't use the sealed Psychic")
    b2 = make_battle(dex, [mk(dex, "gardevoir", ["imprison", "psychic"], ability="synchronize")],
                     [mk(dex, "starmie", ["psychic"])])
    turn(b2, "imprison", "psychic")
    # Showdown master getMoves (restrictData): a hidden disable counts as usable, so the request still offers the
    # sealed move; choosing it finds no usable move and becomes Struggle (wide differential gen3ou case 1501199)
    assert [a.move_id for a in b2.legal_actions(1) if a.kind == "move"] == ["psychic"]
    turn(b2, "imprison", "psychic")
    assert logged(b2, "Starmie used Struggle")


def test_imprison_treats_every_hidden_power_as_one_move(dex):
    """Showdown compares move ids, and every typed Hidden Power is the move hiddenpower: Imprison succeeds against a
    foe whose Hidden Power has another type, and seals it (wide differential gen3ou case 1501339)."""
    b = make_battle(dex, [mk(dex, "gardevoir", ["imprison", "hiddenpowerfire"], ability="synchronize")],
                    [mk(dex, "starmie", ["hiddenpowerice", "surf"])])
    turn(b, "imprison", "surf")
    assert "imprison" in b.sides[0].active.volatiles
    turn(b, "hiddenpowerfire", "hiddenpowerice")
    assert logged(b, "can't use the sealed")


def test_imprison_fails_without_a_shared_move(dex):
    b = make_battle(dex, [mk(dex, "gardevoir", ["imprison"], ability="synchronize")], [mk(dex, "starmie", ["surf"])])
    turn(b, "imprison", "surf")
    assert "imprison" not in b.sides[0].active.volatiles


# ------------------------------------------------------------------ rules vs Showdown formats and mods
def test_presets_match_showdown_formats():
    ou, ubers = Rules(preset="gen3_ou"), Rules(preset="gen3_ubers")
    assert ou["accuracy_trap_clause"] and ou["freeze_clause"] and ou["one_boost_passer_clause"]
    assert not ubers["freeze_clause"] and ubers["one_baton_pass_clause"] and not ubers["accuracy_trap_clause"]
    bl = ubers.banlist()
    assert "batonpass" in bl["moves"] and "sandveil" not in bl["abilities"] and ["wobbuffet", "leftovers"] in bl["combos"]
    assert "swagger" in ou.banlist()["moves"] and ["batonpass", "meanlook"] in ou.banlist()["combos"]
    g2 = Rules(preset="gen2_ou")
    assert g2["full_paralysis"] == "63_256" and g2["pursuit_rule"] == "full_move" and g2["sleep_rule"] == "gen2"
    assert ["batonpass", "meanlook"] not in Rules(preset="gen2_ubers").banlist()["combos"]
    assert ["sleeppowder", "spiderweb"] in Rules(preset="gen2_ubers").banlist()["combos"]   # Standard banlist
    assert "dig" in Rules(preset="gen1_ubers").banlist()["moves"]
    assert not Rules(preset="gen1_ubers")["one_baton_pass_clause"]


def test_removed_rule_field_is_accepted_and_dropped():
    assert "rest_full_heal" not in Rules(values={"rest_full_heal": True}).values


def test_accuracy_trap_clause_detection(dex):
    lowers = SimpleNamespace(boosts=None, secondary={"chance": 100, "boosts": {"accuracy": -1}}, secondaries=None)
    sometimes = SimpleNamespace(boosts=None, secondary={"chance": 30, "boosts": {"accuracy": -1}}, secondaries=None)
    assert lowers_accuracy_surely(lowers) and not lowers_accuracy_surely(sometimes)
    validate_team(dex, [mk(dex, "umbreon", ["meanlook", "toxic"])], Rules(preset="gen3_ou"))


def test_self_ko_clause_follows_showdown(dex):
    r = Rules(values={"self_ko_clause": True})
    b = make_battle(dex, [mk(dex, "gengar", ["explosion"])], [mk(dex, "blissey", [NOOP])], rules=r)
    b.sides[1].active.hp = 1
    turn(b, "explosion", NOOP)
    assert b.ended and b.winner == 1               # the exploding side loses
    b2 = make_battle(dex, [mk(dex, "gengar", ["destinybond"])], [mk(dex, "snorlax", ["nightshade"], ability="thickfat")], rules=r)
    b2.sides[0].active.hp = 1
    turn(b2, "destinybond", "nightshade")
    assert b2.ended and b2.winner is None          # a Destiny Bond double KO stays a tie


def test_gen1_sleep_loses_the_waking_turn():
    d1 = Dex.load(1)
    b = make_battle(d1, [mk(d1, "exeggutor", ["sleeppowder", "psychic"])], [mk(d1, "snorlax", ["bodyslam"])],
                    rules=Rules(preset="gen1_ou"))
    egg, lax = b.sides[0].active, b.sides[1].active
    turn(b, "sleeppowder", "bodyslam")             # Showdown gen 1: random(1, 8) -> 1 turn, the waking one
    assert lax.status is None and egg.hp == egg.maxhp
    turn(b, "psychic", "bodyslam")
    assert egg.hp < egg.maxhp
