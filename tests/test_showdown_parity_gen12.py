"""Regression tests for the gen 1 / gen 2 presets against Showdown's gen1 / gen2 mods (Showdown 3661ce4, then
master 567c1ce).

Found with ``tests/showdown_differential --format gen1ou / gen2ou``; each test pins one behaviour in a small,
deterministic position (the tests do not use the full battle flow where a direct call is clearer).
"""

import pytest

from conftest import Action, NoLuckRNG, make_battle, mk, turn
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


def _asleep(p):
    p.status, p.status_state = "slp", {"time": 3, "skipped": 0, "start": 3}


@pytest.mark.parametrize("sleep_talk", [True, False])
def test_gen2_mirror_coat_fails_against_a_move_called_by_sleep_talk(dex2, sleep_talk):
    """Showdown gen 2 counter / mirrorcoat: the hit must come from the attacker's lastMove. A Surf called by Sleep
    Talk leaves lastMove = Sleep Talk, so Mirror Coat fails (gen2ou case 171, seed 20261003); a plain Surf is
    reflected."""
    b = g2(dex2, [mk(dex2, "suicune", ["sleeptalk", "surf"])], [mk(dex2, "suicune", ["mirrorcoat"])])
    attacker = b.sides[0].active
    if sleep_talk:
        _asleep(attacker)
    turn(b, "sleeptalk" if sleep_talk else "surf", "mirrorcoat")
    assert b.sides[1].active.hp < b.sides[1].active.maxhp                  # Surf hit either way
    assert (attacker.hp == attacker.maxhp) is sleep_talk


def test_gen3_counter_rule_keeps_reflecting_moves_called_by_sleep_talk(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["sleeptalk", "bodyslam"])], [mk(dex, "snorlax", ["counter"])])
    attacker = b.sides[0].active
    _asleep(attacker)
    turn(b, "sleeptalk", "counter")
    assert attacker.hp < attacker.maxhp


@pytest.mark.parametrize("ko", [True, False])
def test_gen2_thief_steals_as_a_secondary_effect(dex2, ko):
    """Showdown gen 2 Thief is a 100% secondary: no steal when Thief knocks the target out (gen2ou case 229, seed
    20261003), and the steal rides on the one 255/256 effect-chance roll."""
    b = g2(dex2, [mk(dex2, "jynx", ["thief"])], [mk(dex2, "venusaur", ["rest"], item="leftovers"),
                                                mk(dex2, "venusaur", ["rest"])])
    rec = Recorder()
    b.rng = rec
    if ko:
        b.sides[1].active.hp = 1
    turn(b, "thief", "rest")                     # Jynx is faster; Rest at full HP fails
    jynx = b.sides[0].active
    assert jynx.item == (None if ko else "leftovers")
    if not ko:
        assert rec.calls.count((255, 256)) == 1


def test_thief_secondary_rule_decides_whatever_the_pool_data(dex, dex2):
    from engine.battle import ActiveMove
    on_hit = lambda m: [s for s in m.secondaries if "onHit" in (s.get("handlers") or [])]
    assert on_hit(ActiveMove(dex2.move("thief"), Rules(preset="gen2_ou")))
    assert not on_hit(ActiveMove(dex2.move("thief"), Rules(preset="gen2_ou", values={"thief_secondary": False})))
    assert on_hit(ActiveMove(dex.move("thief"), Rules(values={"thief_secondary": True})))
    assert not on_hit(ActiveMove(dex.move("thief"), Rules()))


def test_gen3_thief_rule_is_unchanged():
    r3, r2, r1 = Rules(preset="gen3_ou"), Rules(preset="gen2_ou"), Rules(preset="gen1_ou")
    assert (r3["thief_secondary"], r3["counter_last_move"]) == (False, False)
    assert (r2["thief_secondary"], r2["counter_last_move"]) == (True, True)
    assert (r1["thief_secondary"], r1["counter_last_move"]) == (False, False) and not r1.derived


@pytest.mark.parametrize("gen, preset, locked", [(2, "gen2_ou", False), (3, "gen3_ou", True)])
def test_encore_after_sleep_talk(gen, preset, locked):
    """Showdown Pokemon.moveUsed: in gen 2 Sleep Talk leaves lastMove / lastMoveEncore empty, so Encore fails against
    a Pokemon that last used it; in gen 3 Encore locks Sleep Talk (strict differential pass, Nov 2026)."""
    dex = Dex.load(gen)
    b = make_battle(dex, [mk(dex, "snorlax", ["sleeptalk", "rest"])], [mk(dex, "gengar", ["encore", "rest"])],
                    rules=Rules(preset=preset))
    lax = b.sides[0].active
    lax.status, lax.status_state = "slp", {"time": 4, "skipped": 0, "start": 4}
    turn(b, "sleeptalk", "rest")                 # Rest at full HP fails
    turn(b, "sleeptalk", "encore")               # Gengar is faster: Encore reads the Sleep Talk turn
    assert ("encore" in lax.volatiles) is locked


def test_gen1_endless_battle_clause_when_everything_left_is_frozen(dex1):
    """Showdown gen 1 Endless Battle Clause: frozen Pokemon never thaw, so when everything left on both sides is
    frozen the battle is a tie as the next turn opens (labeled differential gen1ou case 1540)."""
    b = g1(dex1, [mk(dex1, "snorlax", ["bodyslam"])], [mk(dex1, "chansey", ["softboiled"])])
    for side in b.sides:
        side.active.status = "frz"
    turn(b, "bodyslam", "softboiled")
    assert b.ended and b.winner is None
    b2 = g1(dex1, [mk(dex1, "snorlax", ["bodyslam"])], [mk(dex1, "chansey", ["softboiled"])])
    b2.sides[0].active.status = "frz"            # one side can still act: no clause
    turn(b2, "bodyslam", "softboiled")
    assert not b2.ended


class OneMissRNG(NoLuckRNG):
    """NoLuckRNG whose next `miss` chance rolls fail."""
    miss = 0

    def chance(self, numerator, denominator=1):
        if self.miss:
            self.miss -= 1
            return False
        return super().chance(numerator, denominator)


def test_gen1_wrap_miss_cancels_the_recharge_and_hyper_beam_runs_again(dex1):
    """Showdown gen 1 wrap.onTryMove removes a pending recharge even when Wrap misses; the queued recharge then runs
    the last selected move slot, Hyper Beam, and pays its PP (labeled differential gen1ou case 179)."""
    b = g1(dex1, [mk(dex1, "snorlax", ["hyperbeam"])], [mk(dex1, "cloyster", ["clamp", "blizzard"])])
    rng = OneMissRNG(0)
    b.rng = rng
    lax, cloy = b.sides[0].active, b.sides[1].active
    turn(b, "hyperbeam", "blizzard")
    assert "mustrecharge" in lax.volatiles and lax.moves[0].pp == lax.moves[0].maxpp - 1
    hp = cloy.hp
    rng.miss = 1                                  # Cloyster (faster) misses Clamp
    turn(b, b.legal_actions(0)[0], "clamp")
    assert lax.moves[0].pp == lax.moves[0].maxpp - 2 and cloy.hp < hp


class LastSampleRNG(NoLuckRNG):
    def sample(self, seq):
        return seq[-1]


def test_gen2_tri_attack_burn_roll_thaws_even_when_the_secondary_fails(dex2):
    """Showdown gen 2 Tri Attack samples statusRoll on the hit; frz.onAfterMoveSecondary thaws on a 'brn' roll
    whether or not the 51/256 secondary succeeds (labeled differential gen2ou case 104)."""
    b = g2(dex2, [mk(dex2, "porygon2", ["triattack"])], [mk(dex2, "snorlax", ["curse"])])
    b.rng = LastSampleRNG(0)                      # statusRoll = brn; the 51/256 roll fails under NoLuckRNG
    lax = b.sides[1].active
    lax.status, lax.status_state = "frz", {}
    turn(b, "triattack", "curse")                 # the thawed Snorlax just uses Curse
    assert lax.status is None


def test_gen2_switch_completes_after_the_pursuer_faints(dex2):
    """The Pursuer faints to its own after-move Toxic damage. Showdown master (2026 SwitchIn overhaul) processes that
    faint without a win check in gen 2, finishes the switch (entry burn damage included) and only then ends the
    battle (gen2ou case 919: the pinned 3661ce4 stopped before the entry damage)."""
    b = g2(dex2, [mk(dex2, "golem", ["earthquake"]), mk(dex2, "raikou", ["thunderbolt"])],
           [mk(dex2, "tyranitar", ["pursuit"])])
    ttar = b.sides[1].active
    assert b.set_status(ttar, "tox", source=b.sides[0].active)
    ttar.hp = 1
    raikou = b.sides[0].team[1]
    raikou.status = "brn"
    turn(b, Action.switch(1), "pursuit")
    assert b.ended and b.winner == 0 and b.sides[0].active is raikou and raikou.hp == raikou.maxhp - raikou.maxhp // 8


def test_gen1_multi_hit_stops_when_the_substitute_breaks(dex1):
    """Showdown gen 1 tryMoveHit: the hit that breaks a Substitute ends a multi-hit move (wide differential gen1ou
    case 200862); gen 2-3 keep hitting the Pokemon."""
    b = g1(dex1, [mk(dex1, "jolteon", ["doublekick"])], [mk(dex1, "rhydon", ["substitute"])])
    rhy = b.sides[1].active
    rhy.volatiles["substitute"] = {"hp": 1}
    b.use_move(b.sides[0].active, dex1.move("doublekick"))
    assert "substitute" not in rhy.volatiles and rhy.hp == rhy.maxhp


def test_gen2_status_cure_berry_waits_for_the_replacement(dex2):
    """Showdown (gen <= 4) runs Update - Miracle Berry curing a new status - at the end of the action, after the
    faint-replacement request: a Pokemon paralysed by a foe that then faints to its own after-move poison is still
    paralysed when the replacement is chosen (long differential gen2ou case 300017)."""
    b = g2(dex2, [mk(dex2, "exeggutor", ["stunspore"]), mk(dex2, "snorlax", ["rest"])],
           [mk(dex2, "jynx", ["rest"], item="miracleberry")])
    egg, jynx = b.sides[0].active, b.sides[1].active
    assert b.set_status(egg, "psn", source=jynx)
    egg.hp = 1
    turn(b, "stunspore", "rest")                 # Jynx moves first: Rest at full HP fails
    assert egg.fainted and b.phase == "switch"
    assert jynx.status == "par" and jynx.item == "miracleberry"
    turn(b, Action.switch(1))
    assert jynx.status is None and jynx.item is None


@pytest.mark.parametrize("gen, preset", [(2, "gen2_ou"), (3, "gen3_ou")])
def test_ghost_curse_fails_against_a_substitute(gen, preset):
    """Showdown gen 2-4 curse.onModifyMove: a Ghost's Curse has no effect on a Substitute, so it fails and the user
    keeps its HP (wide differential gen2ou case 400130)."""
    dex = Dex.load(gen)
    b = make_battle(dex, [mk(dex, "gengar", ["curse"])], [mk(dex, "snorlax", ["curse"])], rules=Rules(preset=preset))
    gengar, lax = b.sides[0].active, b.sides[1].active
    lax.volatiles["substitute"] = {"hp": 100}
    assert b.use_move(gengar, dex.move("curse")) is False
    assert gengar.hp == gengar.maxhp and "curse" not in lax.volatiles


def test_gen1_partial_trap_ends_when_the_trapped_pokemon_comes_back(dex1):
    """Showdown nextTurn (gen 1): the trapper's lock ends once its target no longer holds 'partiallytrapped' (it
    switched out and came back) or either side fainted (wide differential gen1ou case 400004)."""
    b = g1(dex1, [mk(dex1, "jynx", ["blizzard"]), mk(dex1, "alakazam", ["psychic"])],
           [mk(dex1, "cloyster", ["clamp", "blizzard"])])
    jynx, cloy = b.sides[0].active, b.sides[1].active
    cloy.volatiles["partialtrappinglock"] = {"move": "clamp", "duration": 2, "total": 3, "damage": 10, "locked": jynx}
    b._gen1_partial_trap_cleanup()
    assert "partialtrappinglock" not in cloy.volatiles          # Jynx holds no partiallytrapped any more


def test_gen2_rest_via_sleep_talk_keeps_nightmare(dex2):
    """Showdown gen 2 rest.onHit: a sleeping Pokemon that Rests through Sleep Talk only gets a new sleep counter;
    Nightmare goes on (wide differential gen2ou case 700847)."""
    b = g2(dex2, [mk(dex2, "snorlax", ["sleeptalk", "rest"])], [mk(dex2, "gengar", ["nightmare"])])
    lax = b.sides[0].active
    lax.status, lax.status_state = "slp", {"time": 4, "skipped": 0, "start": 4}
    lax.volatiles["nightmare"] = {}
    lax.hp -= 100
    b.use_move(lax, dex2.move("rest"))
    assert lax.status == "slp" and lax.status_state["time"] == 3 and "nightmare" in lax.volatiles
    assert lax.hp == lax.maxhp


def test_gen1_pp_underflows_to_63(dex1):
    """Showdown gen 1 deductPP keeps PP in 6 bits: a move forced at 0 PP (a partial trap renewed on a newcomer)
    underflows to 63 (observe pass, gen1ubers case 1000065)."""
    b = g1(dex1, [mk(dex1, "cloyster", ["clamp"])], [mk(dex1, "chansey", ["softboiled"])])
    slot = b.sides[0].active.moves[0]
    slot.pp = 0
    b._deduct_pp(b.sides[0].active, slot)
    assert slot.pp == 63


@pytest.mark.parametrize("sub", [True, False])
def test_gen2_present_heal_fails_against_a_substitute(dex2, sub):
    """Present's heal only sets move.infiltrates, which the gen 2 Substitute ignores: as a 0 BP physical hit it fails
    silently on the doll (differential gen2ou case 1700620). Without a Substitute it heals."""
    b = g2(dex2, [mk(dex2, "blissey", ["present"])], [mk(dex2, "snorlax", ["substitute"])])
    lax = b.sides[1].active
    lax.hp = 100
    if sub:
        lax.volatiles["substitute"] = {"hp": 90}
    b.use_move(b.sides[0].active, dex2.move("present"))     # NoLuckRNG: random(10) == 0, the heal
    if sub:
        assert lax.hp == 100 and lax.volatiles["substitute"]["hp"] == 90
    else:
        assert lax.hp > 100


def test_gen2_stolen_miracle_berry_waits_for_the_poison_tick(dex2):
    """Showdown gen 2 runs no Update after a single hit: a badly poisoned Thief user that steals a Miracle Berry
    takes its after-move poison damage first and eats the berry at the end of the action (long gen2ou case 1800063)."""
    b = g2(dex2, [mk(dex2, "jynx", ["thief"])], [mk(dex2, "venusaur", ["rest"], item="miracleberry")])
    jynx = b.sides[0].active
    assert b.set_status(jynx, "tox", source=b.sides[1].active, effect=ActiveMove(dex2.move("toxic")))
    turn(b, "thief", "rest")                     # Jynx is faster; Rest at full HP fails
    assert jynx.status is None and jynx.item is None
    assert jynx.hp == jynx.maxhp - jynx.maxhp // 16
