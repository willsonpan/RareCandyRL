"""Turn structure and end-of-turn ordering, checked against Pokemon Showdown's gen 1-3 behaviour.

Reference: replay gen3ou-2684913004 (turn 13: the replacement of a KO'd Pokemon enters before the
sandstorm damage; turn 16: the slower Pokemon does not move after the faster one exploded; turn 19:
Swampert's Leftovers and Toxic damage resolve before Regice's Leftovers).
"""

from conftest import Action, make_battle, mk, turn
from engine import Rules
from engine.residual import Handler, speed_sort

NOOP = "zapcannon"


def idx(b, text):
    return next(i for i, line in enumerate(b.log_lines) if text in line)


# ------------------------------------------------------------------ finding 1: replacement before end-of-turn effects
def test_replacement_enters_before_residual_and_takes_weather_damage(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["seismictoss"])],
                    [mk(dex, "snorlax", [NOOP], ability="thickfat"), mk(dex, "celebi", [NOOP])])
    lax = b.sides[1].active
    lax.hp = 1
    turn(b, "seismictoss", NOOP)
    assert lax.fainted and b.phase == "switch" and b.request(1).kind == "switch" and b.request(0).kind == "wait"
    assert b.turn == 1 and not any("buffeted" in line for line in b.log_lines)   # end of turn has not happened yet
    b.step({1: Action.switch(1)})
    celebi = b.sides[1].active
    assert celebi.species.id == "celebi" and b.phase == "move" and b.turn == 1
    assert celebi.hp == celebi.maxhp - celebi.maxhp // 16                        # sand hit the newcomer this turn
    assert idx(b, "P2 sent out Celebi!") < idx(b, "Celebi is buffeted by the sandstorm!")


def test_wish_heals_whoever_occupies_the_slot_after_a_midturn_replacement(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["seismictoss", NOOP])],
                    [mk(dex, "blissey", ["wish", NOOP]), mk(dex, "celebi", [NOOP])])
    bliss = b.sides[1].active
    turn(b, NOOP, "wish")
    bliss.hp = 1
    b.sides[1].team[1].hp = 100
    turn(b, "seismictoss", NOOP)                 # Wish is pending when Blissey faints
    b.step({1: Action.switch(1)})
    celebi = b.sides[1].active
    # Wish (order 7) heals the newcomer to full before the sandstorm (order 8) chips it
    assert idx(b, "wish came true") < idx(b, "Celebi is buffeted")
    # gen 3 Wish heals half of the recipient's own max HP (audit case 976), not half of Blissey's
    assert celebi.hp == min(celebi.maxhp, 100 + celebi.maxhp // 2) - celebi.maxhp // 16


# ------------------------------------------------------------------ fainting cancels the rest of the turn (gen 1-3)
def test_faint_cancels_remaining_moves(dex):
    b = make_battle(dex, [mk(dex, "gengar", ["explosion"]), mk(dex, "celebi", [NOOP])],
                    [mk(dex, "registeel", ["earthquake"]), mk(dex, "snorlax", [NOOP], ability="thickfat")])
    steel = b.sides[1].active
    turn(b, "explosion", "earthquake")           # Gengar is faster and faints; Registeel survives
    assert b.sides[0].team[0].fainted and not steel.fainted
    assert not any("Registeel used Earthquake!" in line for line in b.log_lines)
    assert steel.moves[0].pp == steel.moves[0].maxpp                                # never used: no PP spent
    assert b.phase == "switch" and b.request(0).kind == "switch"
    b.step({0: Action.switch(1)})
    assert b.phase == "move" and b.turn == 1 and b.sides[0].active.species.id == "celebi"
    # gen 1-2 rule: the same for moves
    r = Rules(values={"faint_handling": "gen1_2"})
    b2 = make_battle(dex, [mk(dex, "gengar", ["explosion"]), mk(dex, "celebi", [NOOP])],
                     [mk(dex, "registeel", ["earthquake"]), mk(dex, "snorlax", [NOOP], ability="thickfat")], rules=r)
    turn(b2, "explosion", "earthquake")
    assert not any("Registeel used Earthquake!" in line for line in b2.log_lines) and b2.phase == "switch"


def test_replacement_that_faints_to_spikes_is_replaced_again_before_residual(dex):
    b = make_battle(dex, [mk(dex, "forretress", ["spikes", "explosion"]), mk(dex, "swampert", [NOOP])],
                    [mk(dex, "snorlax", [NOOP], ability="thickfat"), mk(dex, "blissey", [NOOP]), mk(dex, "celebi", [NOOP])])
    for _ in range(3):
        turn(b, "spikes", NOOP)
    b.sides[1].active.hp = 1
    b.sides[1].team[1].hp = 1                    # Blissey will die to the three Spikes layers on entry
    turn(b, "explosion", NOOP)                   # Forretress (faster) KOs Snorlax and faints itself
    assert b.phase == "switch" and sorted(b.awaiting) == [0, 1]
    b.step({0: Action.switch(1), 1: Action.switch(1)})
    assert b.sides[1].team[1].fainted            # Spikes KO on entry ...
    assert b.phase == "switch" and b.awaiting == [1] and b.turn == 4   # ... asks P2 again, still inside turn 4
    b.step({1: Action.switch(2)})
    celebi = b.sides[1].active
    assert b.phase == "move" and celebi.species.id == "celebi" and b.turn == 4
    assert celebi.hp == celebi.maxhp - celebi.maxhp // 4


def test_both_faint_simultaneously_both_replace_then_turn_resumes(dex):
    b = make_battle(dex, [mk(dex, "gengar", ["destinybond"]), mk(dex, "celebi", [NOOP])],
                    [mk(dex, "tyranitar", ["crunch"]), mk(dex, "snorlax", [NOOP], ability="thickfat")])
    b.sides[0].active.hp = 1
    turn(b, "destinybond", "crunch")
    assert b.sides[0].team[0].fainted and b.sides[1].team[0].fainted
    assert b.phase == "switch" and sorted(b.awaiting) == [0, 1]
    b.step({0: Action.switch(1), 1: Action.switch(1)})
    assert b.phase == "move" and b.turn == 1
    celebi = b.sides[0].active
    assert celebi.hp == celebi.maxhp - celebi.maxhp // 16       # Tyranitar's sand is still up: end of turn ran with the newcomers


# ------------------------------------------------------------------ finding 2: per-Pokemon end-of-turn blocks in Speed order
def test_leftovers_and_poison_of_the_faster_pokemon_resolve_before_the_slower_leftovers(dex):
    b = make_battle(dex, [mk(dex, "blissey", [NOOP], item="leftovers")],
                    [mk(dex, "snorlax", [NOOP], ability="thickfat", item="leftovers")])
    bliss, lax = b.sides[0].active, b.sides[1].active
    bliss.status = "psn"
    bliss.hp = 300
    lax.hp = 300
    turn(b, NOOP, NOOP)
    i_bl = idx(b, "Blissey restored a little HP using its Leftovers!")
    i_bp = idx(b, "Blissey lost")
    i_ll = idx(b, "Snorlax restored a little HP using its Leftovers!")
    assert i_bl < i_bp < i_ll
    # reversed speeds reverse the blocks: paralysed Blissey is now the slower one
    b2 = make_battle(dex, [mk(dex, "blissey", [NOOP], item="leftovers")],
                     [mk(dex, "snorlax", [NOOP], ability="thickfat", item="leftovers")])
    bliss2, lax2 = b2.sides[0].active, b2.sides[1].active
    bliss2.status = "par"
    lax2.status = "psn"
    bliss2.hp = 300
    lax2.hp = 300
    turn(b2, NOOP, NOOP)
    assert idx(b2, "Snorlax restored") < idx(b2, "Snorlax lost") < idx(b2, "Blissey restored")


def test_weather_precedes_the_per_pokemon_block_and_screens_end_first(dex):
    b = make_battle(dex, [mk(dex, "tyranitar", ["lightscreen", NOOP], item="leftovers")],
                    [mk(dex, "zapdos", [NOOP], item="leftovers")])
    ttar, zap = b.sides[0].active, b.sides[1].active
    ttar.hp = 200
    zap.hp = 200
    turn(b, "lightscreen", NOOP)
    assert idx(b, "Zapdos is buffeted") < idx(b, "Zapdos restored") < idx(b, "Tyranitar restored")   # Zapdos is faster
    for _ in range(4):
        turn(b, NOOP, NOOP)
    assert "lightscreen" not in b.sides[0].conditions
    last = [i for i, line in enumerate(b.log_lines) if line.startswith("--- Turn 5")][0]
    tail = b.log_lines[last:]
    assert next(i for i, l in enumerate(tail) if "Light Screen wore off" in l) < next(i for i, l in enumerate(tail) if "buffeted" in l)


def test_perish_song_resolves_after_the_per_pokemon_block(dex):
    b = make_battle(dex, [mk(dex, "celebi", ["perishsong", NOOP], item="leftovers"), mk(dex, "blissey", [NOOP])],
                    [mk(dex, "registeel", [NOOP], item="leftovers"), mk(dex, "snorlax", [NOOP], ability="thickfat")])
    cel = b.sides[0].active
    cel.hp = 100
    turn(b, "perishsong", NOOP)
    for _ in range(2):
        turn(b, NOOP, NOOP)
    cel.hp = 100
    turn(b, NOOP, NOOP)                          # count hits 0: Leftovers (order 10) heals before Perish Song (order 12) faints
    assert cel.fainted
    assert idx(b, "Celebi restored a little HP") < idx(b, "Celebi's perish count reached 0")


def test_speed_sort_groups_ties_and_shuffles_only_them():
    class RNG:
        def shuffle(self, lst):
            lst.reverse()

    class B:
        rng = RNG()

    h = lambda order, speed, sub, name: Handler(order, sub, speed, "item", name, None, None, None, None)
    handlers = [h(10, 100, 4, "a"), h(10, 100, 4, "b"), h(8, 0, 5, "weather"), h(None, 50, 2, "last"), h(10, 50, 6, "c")]
    out = [x.key for x in speed_sort(B(), handlers)]
    # only the exact tie (a, b) was shuffled.  Showdown's selection sort first swaps "weather" to the front, which
    # moves "a" behind "b"; the reversing RNG then turns [b, a] into [a, b] (a stable sort would have given b, a)
    assert out == ["weather", "a", "b", "c", "last"]


# ------------------------------------------------------------------ gen 1-2: after-move timing and switch order
def test_gen2_status_damage_lands_after_the_pokemons_own_move_and_switch_in(dex):
    r = Rules(preset="gen2_ou")
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam", NOOP], ability="thickfat"), mk(dex, "blissey", [NOOP])],
                    [mk(dex, "zapdos", ["thunderwave", NOOP])], rules=r)
    zap = b.sides[1].active
    zap.status = "brn"
    zap.hp = zap.maxhp
    turn(b, "bodyslam", "thunderwave")            # Zapdos is faster: it moves, then burns, before Snorlax attacks
    i_burn, i_lax = idx(b, "Zapdos lost"), idx(b, "Snorlax used Body Slam!")
    assert i_burn < i_lax
    assert not any("buffeted" in l or "restored" in l for l in b.log_lines)
    # a poisoned Pokemon switching in takes its poison damage at once (its switch was its action)
    b.sides[0].team[1].status = "psn"
    turn(b, Action.switch(1), NOOP)
    bliss = b.sides[0].active
    assert bliss.hp == bliss.maxhp - bliss.maxhp // 8
    assert idx(b, "P1 sent out Blissey!") < idx(b, "Blissey lost")
    zap.hp = zap.maxhp
    bliss.status = "brn"
    hp = bliss.hp
    turn(b, NOOP, NOOP)                          # both miss (Zap Cannon never hits under NoLuckRNG); both tick
    assert bliss.hp == hp - bliss.maxhp // 8 and zap.hp == zap.maxhp - zap.maxhp // 8
    # no status tick on a turn where the foe fainted
    b2 = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")], [mk(dex, "jolteon", [NOOP]), mk(dex, "zapdos", [NOOP])], rules=r)
    lax2 = b2.sides[0].active
    lax2.status = "brn"
    b2.sides[1].active.hp = 1
    turn(b2, "bodyslam", NOOP)                   # Jolteon moves first (harmlessly), then Snorlax KOs it: no burn tick
    assert b2.sides[1].team[0].fainted and lax2.hp == lax2.maxhp


def test_switches_resolve_one_at_a_time_including_entry_effects(dex):
    b = make_battle(dex, [mk(dex, "swampert", [NOOP]), mk(dex, "gyarados", [NOOP])],
                    [mk(dex, "snorlax", [NOOP], ability="thickfat"), mk(dex, "milotic", [NOOP])])
    turn(b, Action.switch(1), Action.switch(1))
    log = b.log_lines
    assert log.index("P1 sent out Gyarados!") < idx(b, "Intimidate cuts Snorlax") < log.index("P2 sent out Milotic!")
    assert b.sides[1].active.boosts["atk"] == 0
