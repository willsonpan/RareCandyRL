"""Regression tests for the follow-up Showdown differential runs (Showdown 3661ce4, then master 567c1ce).

Every case was found with ``tests/showdown_differential`` (case ids in the comments) and checked against the
pinned Showdown source.  Gen 3 tests use the gen 3 pool; the gen 1 / gen 2 tests use those pools and presets.
"""

import pytest

from conftest import NoLuckRNG, make_battle, mk, turn
from engine import Action, Dex, Rules
from engine.battle import ActiveMove
from engine.rng import BattleRNG

NOOP = "zapcannon"   # 50% accuracy: never hits under NoLuckRNG


class FixedRNG(BattleRNG):
    """Every draw uses one fixed 32-bit value, like Showdown's PRNG with a constant source (see run.py)."""

    def __init__(self, q):
        super().__init__(0)
        self.R = int(q * 2 ** 32)

    def _rand(self, n):
        return (self.R * int(n)) >> 32

    def chance(self, numerator, denominator=1):
        return self._rand(denominator) < numerator

    def range(self, lo, hi):
        return lo + self._rand(hi - lo)

    def randint(self, lo, hi):
        return self.range(lo, hi + 1)

    def sample(self, seq):
        return seq[self._rand(len(seq))]

    def shuffle(self, lst):
        start, end = 0, len(lst)
        while start < end - 1:
            j = self.range(start, end)
            lst[start], lst[j] = lst[j], lst[start]
            start += 1

    def damage_roll(self, base):
        return (base * (100 - self._rand(16))) // 100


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


# ================================================================== gen 3
def test_speed_ties_are_shuffled_like_showdown(dex):
    # Showdown speedSort shuffles exact ties (Fisher-Yates): with a fixed draw below 0.5 player 1 moves first,
    # at 0.5 or above player 2 does
    for q, first in ((0.3, "Alpha"), (0.7, "Beta")):
        a = mk(dex, "snorlax", ["seismictoss"], ability="thickfat")
        z = mk(dex, "snorlax", ["seismictoss"], ability="thickfat")
        a.nickname, z.nickname = "Alpha", "Beta"
        b = make_battle(dex, [a], [z])
        b.rng = FixedRNG(q)
        turn(b, "seismictoss", "seismictoss")
        movers = [line.split()[0] for line in b.log_lines if "used Seismic Toss" in line]
        assert movers[0] == first


def test_roar_picks_from_showdown_slot_order(dex):
    # harness: Showdown getRandomSwitchable samples side.pokemon (positions swap on every switch)
    b = make_battle(dex, [mk(dex, "skarmory", ["roar"])],
                    [mk(dex, "snorlax", [NOOP], ability="thickfat"), mk(dex, "blissey", [NOOP]),
                     mk(dex, "zapdos", [NOOP])])
    turn(b, "roar", Action.switch(2))          # Zapdos in: slot order is now Zapdos, Blissey, Snorlax
    # Roar then drags NoLuckRNG's first candidate in slot order: Blissey (team order would give Snorlax)
    assert b.sides[1].active.species.id == "blissey"


def test_encore_lasts_three_to_six_turns_without_a_bonus(dex):
    # harness case 1767: gen 2-3 Encore is random(3, 7); the +1 for a target that already moved is gen 5+
    b2 = make_battle(dex, [mk(dex, "blissey", ["encore", "seismictoss"])], [mk(dex, "gengar", ["seismictoss"])])
    turn(b2, "seismictoss", "seismictoss")
    turn(b2, "encore", "seismictoss")          # Gengar (faster) has already moved when Blissey encores it
    # NoLuckRNG range -> 3; one turn already ticked at the end of the Encore turn
    assert b2.sides[1].active.volatiles["encore"]["duration"] == 2


def test_flash_fire_boosts_damage_not_the_attacking_stat(dex):
    # harness case 2364: gen 3-4 Flash Fire is a ModifyDamagePhase1 x1.5 chained with the screens
    b = make_battle(dex, [mk(dex, "houndoom", ["overheat"], ability="flashfire")],
                    [mk(dex, "salamence", [NOOP], ability="intimidate")])
    hd = b.sides[0].active
    mv = ActiveMove(dex.move("overheat"))
    base = b.get_damage(hd, b.sides[1].active, mv)
    hd.volatiles["flashfire"] = {}
    assert b.run_modify(hd, "on_modify_spa", hd.stats["spa"], mv, None) == hd.stats["spa"]
    boosted = b.get_damage(hd, b.sides[1].active, ActiveMove(dex.move("overheat")))
    assert 1.45 <= boosted / base <= 1.55
    b.sides[1].conditions["lightscreen"] = {"duration": 5}
    both = b.get_damage(hd, b.sides[1].active, ActiveMove(dex.move("overheat")))
    assert abs(both - boosted * 0.5) <= 2       # one chained x0.75 modifier


def test_toxic_counter_resets_on_entry(dex):
    # harness case 9262: Showdown resets the counter in tox.onSwitchIn (skipped if the entry is cancelled)
    b = make_battle(dex, [mk(dex, "snorlax", [NOOP], ability="thickfat"), mk(dex, "blissey", [NOOP])],
                    [mk(dex, "skarmory", [NOOP])])
    lax = b.sides[0].active
    lax.status, lax.status_state = "tox", {"stage": 4}
    turn(b, Action.switch(1), NOOP)
    assert lax.status_state["stage"] == 4       # unchanged on the bench
    turn(b, Action.switch(0), NOOP)
    assert lax.status_state["stage"] == 1       # reset on entry, then one end-of-turn tick


def test_thief_that_steals_a_choice_item_locks_the_user(dex):
    # harness case 8171: gen 3-4 Choice items lock in AfterMove, so a Band stolen with Thief locks into Thief
    b = make_battle(dex, [mk(dex, "poliwrath", ["thief", "brickbreak", "hypnosis"], item=None)],
                    [mk(dex, "gengar", [NOOP], item="choiceband")])
    turn(b, "thief", NOOP)
    assert b.sides[0].active.item == "choiceband"
    assert [a.move_id for a in b.legal_actions(0) if a.kind == "move"] == ["thief"]


# ================================================================== gen 2
def test_gen2_stats_pp_and_rules(dex2):
    r = Rules(preset="gen2_ou")
    assert (r["damage_formula"], r["accuracy_rule"], r["same_type_status"]) == ("gen2", "gen2", "brn_frz")
    b = make_battle(dex2, [mk(dex2, "tyranitar", ["roar"])], [mk(dex2, "snorlax", ["selfdestruct"])], rules=r)
    t = b.sides[0].active
    assert (t.maxhp, t.stats["atk"]) == (403, 366)      # Showdown [Gen 2]: +63 for maxed stat experience
    b2 = make_battle(dex2, [mk(dex2, "zapdos", ["drillpeck"])], [mk(dex2, "snorlax", ["rest"])], rules=r)
    assert b2.sides[1].active.moves[0].pp == 16         # (Rest 10 PP x 8/5)
    pp40 = [m for m in dex2.moves.values() if m.pp == 40 and m.id != "struggle"]
    if pp40:
        b3 = make_battle(dex2, [mk(dex2, "zapdos", ["drillpeck"])], [mk(dex2, "snorlax", ["rest"])], rules=r)
        from engine.state import Pokemon
        p = Pokemon(mk(dex2, "snorlax", [pp40[0].id]), dex2, b3.sides[1], 0, r)
        assert p.moves[0].pp == 61                      # gen 1-2: 40 PP moves top out at 61


def test_gen2_full_accuracy_never_rolls(dex2):
    b = make_battle(dex2, [mk(dex2, "snorlax", ["doubleedge"])], [mk(dex2, "skarmory", ["rest"])],
                    rules=Rules(preset="gen2_ou"))
    rec = Recorder()
    b.rng = rec
    turn(b, "doubleedge", "rest")
    assert (255, 256) not in rec.calls          # 100% accuracy is 255/256 in gen 2 and never misses


def test_gen2_rest_works_while_asleep_and_roar_must_be_last(dex2):
    r = Rules(preset="gen2_ou")
    b = make_battle(dex2, [mk(dex2, "snorlax", ["rest", "sleeptalk"])], [mk(dex2, "skarmory", ["drillpeck"])],
                    rules=r)
    lax = b.sides[0].active
    lax.hp = lax.maxhp - 50
    lax.status, lax.status_state = "slp", {"time": 3, "self_inflicted": True, "skipped": 0}
    b.use_move(lax, dex2.move("rest"))
    assert lax.hp == lax.maxhp and lax.status == "slp"    # Showdown gen 2 rest.onTry only fails at full HP
    b2 = make_battle(dex2, [mk(dex2, "skarmory", ["whirlwind"]), mk(dex2, "snorlax", ["rest"])],
                     [mk(dex2, "zapdos", ["whirlwind"]), mk(dex2, "tyranitar", ["roar"])], rules=r)
    turn(b2, "whirlwind", "whirlwind")
    # Zapdos is faster: its Whirlwind is not the last action and fails; Skarmory's (last) works
    assert b2.sides[0].active.species.id == "skarmory" and b2.sides[1].active.species.id == "tyranitar"


def test_partial_trap_ends_for_good_when_its_user_leaves(dex2):
    # harness case 274 (gen 2): a trapper that comes back does not revive the trap
    r = Rules(preset="gen2_ou")
    b = make_battle(dex2, [mk(dex2, "tyranitar", ["rest"])], [mk(dex2, "cloyster", ["clamp"]), mk(dex2, "snorlax", ["rest"])],
                    rules=r)
    ttar, cloy = b.sides[0].active, b.sides[1].active
    ttar.volatiles["partiallytrapped"] = {"source": cloy, "duration": 4, "move": "clamp"}
    b._place(b.sides[1], b.sides[1].team[1])
    assert "partiallytrapped" not in ttar.volatiles


# ================================================================== gen 1
def test_gen1_crit_chance_matches_showdown(dex1):
    # Tauros (base 110): floor(110/2)*2 = 110, halved = 55/256; Slash: min(255, 110*4)/256
    r = Rules(preset="gen1_ou")
    b = make_battle(dex1, [mk(dex1, "tauros", ["bodyslam"])], [mk(dex1, "chansey", ["softboiled"])], rules=r)
    rec = Recorder()
    b.rng = rec
    b.get_damage(b.sides[0].active, b.sides[1].active, ActiveMove(dex1.move("bodyslam")))
    assert (55, 256) in rec.calls


def test_gen1_recover_and_substitute(dex1):
    r = Rules(preset="gen1_ou")
    b = make_battle(dex1, [mk(dex1, "chansey", ["softboiled", "substitute"])], [mk(dex1, "tauros", ["bodyslam"])],
                    rules=r)
    ch = b.sides[0].active
    ch.hp -= 400
    b.use_move(ch, dex1.move("softboiled"))
    assert ch.hp == ch.maxhp - 400 + ch.maxhp // 2      # the gen 1 data has no declarative heal
    ch.hp = ch.maxhp - 255
    assert b.use_move(ch, dex1.move("softboiled")) is False and ch.hp == ch.maxhp - 255   # 255-below glitch
    ch.hp = ch.maxhp
    b.use_move(ch, dex1.move("substitute"))
    assert ch.volatiles["substitute"]["hp"] == ch.maxhp // 4 + 1


# ================================================================== rules
def test_extra_rules_are_reported_and_legacy_fields_translate():
    assert Rules().extras() == []
    for name in ("gen3_ou", "gen2_ou", "gen1_ou", "gen3_ubers"):
        assert Rules(preset=name).extras() == []
    r = Rules(values={"switch_priority_clause": False, "turn_limit": 200, "team_preview": True,
                      "open_info": ["pokemon", "moves"], "bag_items": True})
    assert set(r.extras()) == {"switch_priority_clause", "turn_limit", "open_info", "bag_items"}
    assert Rules(values={"team_preview": True, "open_info": ["pokemon"]}).extras() == []
    old = Rules(values={"miss_1_256": True, "same_type_status_immunity": True})
    assert old["accuracy_rule"] == "gen1" and old["same_type_status"] == "par_brn_frz"


# ================================================================== speedSort (differential runs, Nov 2026)
def test_speed_sort_is_showdowns_selection_sort():
    """gen3ou case 1984 (seed 20261003): the end-of-turn handlers of two equal-Speed Swampert, as Showdown collected
    them. Showdown's speedSort is a selection sort: moving Leftovers forward pushes p1's Toxic behind p2's before the
    tied Toxic handlers are shuffled, so the pinned draw (q = 0.5) puts p1's Toxic first. A stable sort followed by a
    shuffle permutes [p1, p2] instead and lets p2's Swampert faint first."""
    from engine.residual import LAST
    from engine.rng import speed_sort
    handlers = [("sandstorm", 8, 0, 5), ("tox p1", 10, 156, 6), ("salacberry p1", 10, 156, 4), ("tox p2", 10, 156, 6),
                ("stall p2", LAST, 156, 2), ("leftovers p2", 10, 156, 4)]
    out = speed_sort(handlers, lambda h: (h[1], -h[2], h[3]), FixedRNG(0.5))
    assert [h[0] for h in out] == ["sandstorm", "leftovers p2", "salacberry p1", "tox p1", "tox p2", "stall p2"]


def test_failed_protect_roll_keeps_the_stall_counter(dex):
    """Showdown gen 3-8 stall.onStallMove keeps the volatile on a failed roll (only gen 9 deletes it); it then
    expires at the residual (gen3ou case 227, strict pass)."""
    b = make_battle(dex, [mk(dex, "skarmory", ["protect"])], [mk(dex, "snorlax", ["rest"])])
    sk = b.sides[0].active
    b.queue = [object()]                          # Protect needs a later action this turn
    assert b.use_move(sk, dex.move("protect")) is not False
    assert sk.volatiles["stall"]["counter"] == 2
    sk.volatiles.pop("protect", None)
    assert b.use_move(sk, dex.move("protect")) is False      # 1/2 fails under NoLuckRNG
    assert sk.volatiles["stall"]["counter"] == 2


# ================================================================== what the opponent sees (--observe pass, Nov 2026)
def _foe_view(b, side, species):
    from engine.observe import observe
    return next(p for p in observe(b, side)["opp"]["team"] if p.get("species") == species)


def test_pressure_is_not_revealed_to_the_opponent_in_gen3(dex):
    """Showdown gen 3 announces Pressure to its owner only (addSplit, silent for the foe)."""
    b = make_battle(dex, [mk(dex, "zapdos", ["thunderbolt"], ability="pressure")], [mk(dex, "snorlax", ["curse"])])
    assert "ability" not in _foe_view(b, 1, "zapdos")


def test_sand_stream_is_revealed_only_when_it_sets_the_weather(dex):
    """Mirror Tyranitar: the second Sand Stream finds the sand already up, prints nothing and stays hidden."""
    b = make_battle(dex, [mk(dex, "tyranitar", ["rockslide"], ability="sandstream")],
                    [mk(dex, "tyranitar", ["rockslide"], ability="sandstream")])
    shown = ["ability" in _foe_view(b, s, "tyranitar") for s in (0, 1)]
    assert sorted(shown) == [False, True]


def test_levitate_immunity_does_not_reveal_it_in_gen3(dex):
    """Showdown gen 3 prints a bare '-immune' when Levitate blocks a Ground move."""
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake"])], [mk(dex, "gengar", ["meanlook"], ability="levitate")])
    turn(b, "earthquake", "meanlook")
    assert b.sides[1].active.hp == b.sides[1].active.maxhp       # immune
    assert "ability" not in _foe_view(b, 0, "gengar")


def test_a_move_called_by_sleep_talk_becomes_known(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["sleeptalk", "bodyslam"])], [mk(dex, "skarmory", ["curse"])])
    lax = b.sides[0].active
    lax.status, lax.status_state = "slp", {"time": 4, "skipped": 0, "start": 4}
    turn(b, "sleeptalk", "curse")
    assert "Body Slam" in _foe_view(b, 1, "snorlax")["usedMoves"]


def test_gen3_spikes_ko_in_a_double_replacement_keeps_the_other_switch_queued(dex):
    """Showdown master (2026 SwitchIn overhaul): each replacement meets the entry hazards during its own switch. When
    one dies to Spikes in gen 3, only that side chooses again (checkFainted skips Pokemon with a switch still queued);
    the other side's switch waits, then runs after the new choice (differential gen3ou cases 79 and 101)."""
    b = make_battle(dex, [mk(dex, "snorlax", ["explosion"]), mk(dex, "skarmory", ["spikes"])],
                    [mk(dex, "jolteon", ["thunderwave"]), mk(dex, "blissey", ["softboiled"]), mk(dex, "snorlax", ["curse"])])
    b.sides[1].conditions["spikes"] = {"layers": 3}
    b.sides[1].team[1].hp = 1
    turn(b, "explosion", "thunderwave")          # both faint
    assert b.phase == "switch" and sorted(b.awaiting) == [0, 1]
    b.step({0: Action.switch(1), 1: Action.switch(1)})     # Jolteon (faster) is replaced first: Blissey dies to Spikes
    assert b.sides[1].team[1].fainted and b.awaiting == [1]
    assert b.sides[0].active is b.sides[0].team[0]          # Skarmory's switch is still queued
    assert b.request(0).kind == "wait"
    b.step({1: Action.switch(2)})
    assert b.sides[1].active is b.sides[1].team[2] and b.sides[0].active is b.sides[0].team[1]


@pytest.mark.parametrize("start, revealed", [(-6, False), (-5, True)])
def test_clear_body_sees_the_capped_drop(dex, start, revealed):
    """Showdown boost() caps the change before the TryBoost event: Intimidate on a Clear Body Pokemon already at -6
    Attack is a 0 drop, so Clear Body neither blocks nor shows itself (observe pass, gen3ou case 1701359)."""
    b = make_battle(dex, [mk(dex, "regirock", ["curse"], ability="clearbody")],
                    [mk(dex, "salamence", [NOOP], ability="intimidate")])
    rock, mence = b.sides[0].active, b.sides[1].active
    rock.boosts["atk"] = start
    rock.revealed_ability = False
    b.boost(rock, {"atk": -1}, source=mence, effect="intimidate")
    assert rock.boosts["atk"] == start and rock.revealed_ability is revealed
