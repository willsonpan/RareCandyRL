"""Track T2: the v2 rule fields R1-R8 (later-generation mechanics as Gen 3 rules).

Every rule defaults to Gen 3 behaviour (the two golden tests guard that); these tests check that each rule, switched on,
changes the outcome the way its description says, that the Greedy heuristic's view of it agrees with the engine, and that
the schema (vector length, V2_FIELD_KEYS, sampling) is as designed.
"""

import random

import pytest

from conftest import NoLuckRNG, make_battle, mk, turn
from helpers import decisions
from engine import Action, Dex, Rules, observe
from engine.battle import ActiveMove, move_hooks
from engine.dex import move_category, move_numbers, move_patch
from engine.effects import MOVES
from engine.rules import FIELD_MAP, FIELDS, PRESETS, V2_FIELD_KEYS
from engine.stats import apply_modifier, modifier_4096, modify
from heuristics import score as S


def rules(**kw) -> Rules:
    return Rules(values=kw)


def calc(bp, atk, dfn, *, stab=False, eff=0, level=100):
    """The gen 3 damage formula without a roll, crit or item (what the engine returns under NoLuckRNG)."""
    base = (((2 * level) // 5 + 2) * bp * atk // dfn) // 50 + 2
    if stab:
        base = modify(base, 1.5)
    return base << eff if eff >= 0 else base >> -eff


def engine_damage(b, user, target, mid):
    mv = ActiveMove(b.dex.move(mid), b.rules)
    hook = move_hooks(mv).get("on_modify_move")
    if hook:
        hook(b, user, mv)
    return b.get_damage(user, target, mv)


def duel(dex, a, a_moves, z, z_moves=("zapcannon",), a_kw=None, z_kw=None, **rule_kw):
    b = make_battle(dex, [mk(dex, a, list(a_moves), **(a_kw or {}))], [mk(dex, z, list(z_moves), **(z_kw or {}))],
                    rules=rules(**rule_kw))
    return b, b.sides[0].active, b.sides[1].active


ALL_ON = {"category_rule": "by_move", "move_numbers": "modern", "status_immunities": "modern", "sand_spdef_boost": True,
          "hidden_power_power": "fixed60", "knock_off_rule": "modern", "ability_weather_turns": "five",
          "spikes_damage": "type_scaled"}


# ===================================================================== schema
def test_v2_field_keys_and_vector():
    assert V2_FIELD_KEYS == ("category_rule", "move_numbers", "status_immunities", "sand_spdef_boost",
                             "hidden_power_power", "knock_off_rule", "ability_weather_turns", "spikes_damage")
    for key in V2_FIELD_KEYS:
        f = FIELD_MAP[key]
        assert f.engine and (f.in_vector == (key == "category_rule")), key
        assert all(o.available for o in f.options)
    assert Rules.vector_size() == 124
    assert len(Rules(preset="gen3_ou").vector()) == 124
    assert len(rules(**ALL_ON).vector()) == 124
    # a v2 setting never changes the vector, except category_rule's own two bits
    base, on = Rules().vector(), rules(**{k: v for k, v in ALL_ON.items() if k != "category_rule"}).vector()
    assert base == on
    assert Rules().vector() != rules(category_rule="by_move").vector()


def test_v2_defaults_are_gen3_in_every_preset():
    for name, values in PRESETS.items():
        for key in V2_FIELD_KEYS:
            assert values[key] == FIELD_MAP[key].default, (name, key)
        r = Rules(preset=name)
        assert not r.derived and r.summary().endswith(("]", "OU", "Ubers"))
    assert [FIELD_MAP[k].default for k in V2_FIELD_KEYS] == ["by_type", "gen3", "gen3", False, "variable", "gen3",
                                                             "permanent", "fixed"]
    assert Rules(preset="gen3_ou").generation_mechanics == "gen3"


def test_sample_v1_never_draws_v2_fields_and_v2_does():
    for seed in range(40):
        r = Rules.sample(random.Random(seed))
        assert all(r.values[k] == FIELD_MAP[k].default for k in V2_FIELD_KEYS)
    seen = {k: set() for k in V2_FIELD_KEYS}
    same_v1 = 0
    for seed in range(60):
        v1, v2 = Rules.sample(random.Random(seed)), Rules.sample(random.Random(seed), v2=True)
        v2.validate()
        for k in V2_FIELD_KEYS:
            seen[k].add(v2.values[k])
        same_v1 += all(v1.values[k] == v2.values[k] for k in v1.values if k not in V2_FIELD_KEYS)
    assert all(len(v) == 2 for v in seen.values()), seen
    assert same_v1 >= 50            # the v1 part of the draw is the same (a rare rejected draw shifts the stream)


def test_ability_weather_turns_needs_the_ability_weather_rule():
    r = rules(ability_weather_turns="five", weather="moves_only")
    assert r.values["ability_weather_turns"] == "permanent" and "ability_weather_turns" in r.derived
    assert rules(ability_weather_turns="five").values["ability_weather_turns"] == "five"
    with pytest.raises(ValueError):
        Rules(values={"ability_weather_turns": "bogus"})


def test_old_rule_records_without_v2_fields_still_equal():
    old = {k: v for k, v in Rules().values.items() if k not in V2_FIELD_KEYS if k != "category_rule"}
    old["category_rule"] = "by_type"
    assert Rules().values == old
    assert Rules(values={"move_numbers": "modern"}).values != old


@pytest.mark.parametrize("preset,kw", [(p, ALL_ON) for p in ("gen3_ou", "gen2_ou", "gen1_ou")]
                         + [("gen3_ou", {"weather": "moves_only", **ALL_ON})])
def test_random_games_with_every_v2_rule_on_finish(preset, kw):
    n = 0
    for _b, _side, _obs, _req, _dex, _rules in decisions(preset, dict(kw), games=3, seed=7):
        n += 1
    assert n > 20


# ===================================================================== R1 physical / special split
def test_move_category_helper(dex):
    r = rules(category_rule="by_move")
    swaps = {"shadowball": ("Physical", "Special"), "sludgebomb": ("Physical", "Special"),
             "crunch": ("Special", "Physical"), "firepunch": ("Special", "Physical"),
             "dragonclaw": ("Special", "Physical"), "knockoff": ("Special", "Physical")}
    for mid, (old, new) in swaps.items():
        assert dex.move(mid).category == old                       # stored data is the gen 3 category
        assert ActiveMove(dex.move(mid)).category == ActiveMove(dex.move(mid), Rules()).category == old
        assert ActiveMove(dex.move(mid), r).category == move_category(dex.move(mid), r) == new
    for mid in ("earthquake", "thunderbolt", "swordsdance", "lightscreen"):
        assert ActiveMove(dex.move(mid), r).category == ActiveMove(dex.move(mid)).category
    for mid in ("hiddenpower", "hiddenpowerbug", "hiddenpowerfighting", "hiddenpowerfire"):
        assert move_category(dex.move(mid), r) == "Special"


def test_hidden_power_is_always_special_under_by_move(dex):
    for kw, cat in (({}, "Physical"), ({"category_rule": "by_move"}, "Special")):
        b, user, _ = duel(dex, "gengar", ["hiddenpowerbug"], "snorlax", **kw)
        mv = ActiveMove(dex.move("hiddenpowerbug"), b.rules)
        MOVES["hiddenpower"]["on_modify_move"](b, user, mv)
        assert mv.category == cat and mv.type == "Bug"


def test_by_move_changes_the_stats_the_damage_uses(dex):
    # Shadow Ball: Physical (Atk vs Def) by type, Special (SpA vs SpD) per move; Gengar's SpA is twice its Atk
    for mode, atk, dfn in (("by_type", "atk", "def"), ("by_move", "spa", "spd")):
        b, user, tgt = duel(dex, "gengar", ["shadowball"], "swampert", category_rule=mode)
        assert engine_damage(b, user, tgt, "shadowball") == calc(80, user.stats[atk], tgt.stats[dfn], stab=True)
    # Crunch: Special by type, Physical per move; Tyranitar's Atk is much higher than its SpA
    for mode, atk, dfn in (("by_type", "spa", "spd"), ("by_move", "atk", "def")):
        b, user, tgt = duel(dex, "tyranitar", ["crunch"], "swampert", category_rule=mode)
        assert engine_damage(b, user, tgt, "crunch") == calc(80, user.stats[atk], tgt.stats[dfn], stab=True)
    # a move whose category is the same under both rules is untouched
    d = [engine_damage(*duel(dex, "tyranitar", ["earthquake"], "swampert", category_rule=m)[:3], "earthquake")
         for m in ("by_type", "by_move")]
    assert d[0] == d[1]


def test_by_move_screens_follow_the_move_category(dex):
    dmg = {}
    for mode in ("by_type", "by_move"):
        b, user, tgt = duel(dex, "gengar", ["shadowball"], "swampert", category_rule=mode)
        plain = engine_damage(b, user, tgt, "shadowball")
        b.sides[1].conditions["lightscreen"] = {"duration": 5}
        dmg[mode] = (plain, engine_damage(b, user, tgt, "shadowball"))
    assert dmg["by_type"][0] == dmg["by_type"][1]                    # Physical: Light Screen does nothing
    assert 0.45 <= dmg["by_move"][1] / dmg["by_move"][0] <= 0.55      # Special: Light Screen halves it


def test_counter_reflects_by_the_rule_category(dex):
    # Tyranitar's Crunch is Special by type (Counter fails) but Physical per move (Counter returns it doubled)
    for mode, countered in (("by_type", False), ("by_move", True)):
        b = make_battle(dex, [mk(dex, "snorlax", ["counter"], ability="thickfat")],
                        [mk(dex, "tyranitar", ["crunch"])], rules=rules(category_rule=mode))
        turn(b, "counter", "crunch")
        assert (b.sides[1].active.hp < b.sides[1].active.maxhp) == countered


def test_greedy_and_observation_use_the_rule_category(dex):
    r = rules(category_rule="by_move")
    b = make_battle(dex, [mk(dex, "tyranitar", ["crunch", "shadowball", "hiddenpowerbug"])],
                    [mk(dex, "snorlax", ["zapcannon"])], rules=r)
    me = S.active(observe(b, 0)["me"])
    cats = {m["id"]: m["category"] for m in me["moves"]}
    assert cats == {"crunch": "Physical", "shadowball": "Special", "hiddenpowerbug": "Special"}
    b0 = make_battle(dex, [mk(dex, "tyranitar", ["crunch", "shadowball", "hiddenpowerbug"])],
                     [mk(dex, "snorlax", ["zapcannon"])])
    assert {m["id"]: m["category"] for m in S.active(observe(b0, 0)["me"])["moves"]} == \
        {"crunch": "Special", "shadowball": "Physical", "hiddenpowerbug": "Physical"}
    # a foe's known move has no view: _move_info falls back to the rule-aware category
    obs = {"rules": r.values}
    assert S._move_info(dex, None, "crunch", obs)["category"] == "Physical"
    assert S._move_info(dex, None, "crunch", {"rules": Rules().values})["category"] == "Special"
    assert S._move_info(dex, None, "crunch")["category"] == "Special"


def test_greedy_move_info_matches_every_pool_move_under_every_v2_rule(dex):
    r = rules(**ALL_ON)
    obs = {"rules": r.values}
    for mid, mv in dex.moves.items():
        am = ActiveMove(mv, r)
        info = S._move_info(dex, None, mid, obs)
        assert (info["category"], info["basePower"], info["accuracy"]) == (am.category, am.base_power, am.accuracy), mid


def test_greedy_state_features_move_block_uses_the_rule_category(dex):
    np = pytest.importorskip("numpy")
    from battle_bot.state_features import CATEGORIES, MOVE_DIM, _move_block, TYPES
    for mode, cat in (("by_type", "Physical"), ("by_move", "Special")):
        b, user, tgt = duel(dex, "gengar", ["shadowball"], "snorlax", category_rule=mode)
        out = np.zeros(MOVE_DIM + 8)
        _move_block(dex, user, user.moves[0], tgt, out, 0)
        c = 2 + len(TYPES)
        assert out[c + CATEGORIES.index(cat)] == 1.0


# ===================================================================== R2 modern power and accuracy
def test_patch_table_and_active_move_numbers(dex):
    patch = move_patch()
    assert patch["thunderbolt"]["basePower"] == 90 and patch["toxic"]["accuracy"] == 90
    assert "knockoff" not in patch and not any(k.startswith("hiddenpower") for k in patch)
    r = rules(move_numbers="modern")
    for mid in patch:
        if mid in dex.moves:
            am = ActiveMove(dex.move(mid), r)
            assert am.base_power == patch[mid].get("basePower", dex.move(mid).base_power)
            assert am.accuracy == patch[mid].get("accuracy", dex.move(mid).accuracy)
            assert (ActiveMove(dex.move(mid)).base_power, ActiveMove(dex.move(mid)).accuracy) == \
                (dex.move(mid).base_power, dex.move(mid).accuracy)
    assert dex.move("thunderbolt").base_power == 95                              # shared static data is untouched
    assert move_numbers(dex.move("earthquake"), r) == (dex.move("earthquake").base_power, dex.move("earthquake").accuracy)


def test_modern_numbers_change_the_damage(dex):
    out = {}
    for mode, bp in (("gen3", 95), ("modern", 90)):
        b, user, tgt = duel(dex, "zapdos", ["thunderbolt"], "blissey", move_numbers=mode)
        out[mode] = engine_damage(b, user, tgt, "thunderbolt")
        assert out[mode] == calc(bp, user.stats["spa"], tgt.stats["spd"], stab=True)
    assert out["modern"] < out["gen3"]


class Recorder(NoLuckRNG):
    def __init__(self, seed):
        super().__init__(seed)
        self.chances = []

    def chance(self, numerator, denominator=1):
        self.chances.append((numerator, denominator))
        return super().chance(numerator, denominator)


def test_modern_accuracy_is_used_in_the_accuracy_check(dex):
    for mode, acc in (("gen3", 85), ("modern", 90)):
        b = make_battle(dex, [mk(dex, "gengar", ["toxic"])], [mk(dex, "blissey", ["zapcannon"])],
                        rules=rules(move_numbers=mode))
        b.rng = Recorder(1)
        turn(b, "toxic", "zapcannon")
        assert (acc, 100) in b.rng.chances, b.rng.chances
        assert b.sides[1].active.status == "tox"


def test_greedy_and_observation_use_the_patched_numbers(dex):
    b, user, _ = duel(dex, "zapdos", ["thunderbolt", "toxic"], "swampert", move_numbers="modern")
    moves = {m["id"]: m for m in S.active(observe(b, 0)["me"])["moves"]}
    assert (moves["thunderbolt"]["basePower"], moves["toxic"]["accuracy"]) == (90, 90)
    assert S._move_info(dex, None, "thunderbolt", {"rules": b.rules.values})["basePower"] == 90
    assert S._move_info(dex, None, "thunderbolt", {"rules": Rules().values})["basePower"] == 95


# ===================================================================== R3 status immunities
def test_powder_moves_fail_against_grass_when_modern(dex):
    for mode, grass_asleep in (("gen3", True), ("modern", False)):
        b, user, tgt = duel(dex, "gengar", ["sleeppowder"], "venusaur", status_immunities=mode)
        turn(b, "sleeppowder", "zapcannon")
        assert (tgt.status == "slp") == grass_asleep, mode
        b, user, tgt = duel(dex, "gengar", ["sleeppowder"], "blissey", status_immunities=mode)
        turn(b, "sleeppowder", "zapcannon")
        assert tgt.status == "slp"                                     # not a Grass type: unaffected either way


def test_electric_types_cannot_be_paralysed_when_modern(dex):
    for mode, par in (("gen3", True), ("modern", False)):
        b, user, tgt = duel(dex, "gengar", ["thunderwave"], "zapdos", status_immunities=mode)
        turn(b, "thunderwave", "zapcannon")
        assert (tgt.status == "par") == par, mode
        b, user, tgt = duel(dex, "gengar", ["zapcannon"], "magneton", status_immunities=mode)
        assert b.set_status(tgt, "par", source=user) is par             # any source, not only the move
        b, user, tgt = duel(dex, "gengar", ["thunderwave"], "blissey", status_immunities=mode)
        turn(b, "thunderwave", "zapcannon")
        assert tgt.status == "par"


def test_greedy_knows_the_status_immunities(dex):
    cases = (("sleeppowder", "venusaur", "slp"), ("thunderwave", "zapdos", "par"), ("stunspore", "venusaur", "par"),
             ("sleeppowder", "blissey", "slp"), ("thunderwave", "blissey", "par"), ("toxic", "zapdos", "tox"))
    for mid, foe, st in cases:
        for mode in ("gen3", "modern"):
            b, user, tgt = duel(dex, "gengar", [mid], foe, status_immunities=mode)
            obs = observe(b, 0)
            blocked = S._status_blocked(obs, S.active(obs["opp"]), S._move_info(dex, None, mid, obs), dex)
            # the engine, asked directly: the move lands on a fresh target unless the rule stops it
            turn(b, mid, "zapcannon")
            assert blocked == (tgt.status is None), (mid, foe, mode)


# ===================================================================== R4 sandstorm Special Defense
def test_rock_types_get_special_defense_in_sand(dex):
    for boost, weather, expect_boost in ((False, "sandstorm", False), (True, "sandstorm", True), (True, None, False)):
        b, user, tgt = duel(dex, "zapdos", ["thunderbolt"], "tyranitar", sand_spdef_boost=boost)
        b.field.weather = weather
        spd = modify(tgt.stats["spd"], 1.5) if expect_boost else tgt.stats["spd"]
        assert engine_damage(b, user, tgt, "thunderbolt") == calc(95, user.stats["spa"], spd, stab=True), (boost, weather)
    # physical hits and non-Rock targets are not affected
    for foe, move, atk, dfn in (("tyranitar", "earthquake", "atk", "def"), ("blissey", "thunderbolt", "spa", "spd")):
        res = []
        for boost in (False, True):
            b, user, tgt = duel(dex, "zapdos" if move == "thunderbolt" else "snorlax", [move], foe, sand_spdef_boost=boost)
            b.field.weather = "sandstorm"
            res.append(engine_damage(b, user, tgt, move))
        assert res[0] == res[1]


def test_sand_boost_needs_a_weather_rule():
    assert rules(sand_spdef_boost=True, weather="none").values["sand_spdef_boost"] is False
    assert rules(sand_spdef_boost=True, weather="moves_only").values["sand_spdef_boost"] is True


# ===================================================================== R5 Hidden Power at 60
def test_hidden_power_fixed_at_60(dex):
    for mode, power in (("variable", 70), ("fixed60", 60)):
        b, user, tgt = duel(dex, "gengar", ["hiddenpower"], "blissey", hidden_power_power=mode)
        assert user.hp_power == power and user.hp_type == "Dark"       # all-31 IVs: Dark 70 by default
        mv = ActiveMove(dex.move("hiddenpower"), b.rules)
        MOVES["hiddenpower"]["on_modify_move"](b, user, mv)
        assert mv.base_power == power
        view = {m["id"]: m for m in S.active(observe(b, 0)["me"])["moves"]}["hiddenpower"]
        assert (view["basePower"], view["type"]) == (power, "Dark")
        # the foe sees a Hidden Power of the same power under fixed60 (it does not depend on anyone's IVs)
        bo, _, _ = duel(dex, "gengar", ["hiddenpower"], "blissey", hidden_power_power=mode,
                        team_preview=True, open_info=["pokemon", "moves"])
        foe_view = [m for m in observe(bo, 1)["opp"]["team"][0]["moves"] if m["id"] == "hiddenpower"][0]
        assert foe_view["basePower"] == (60 if mode == "fixed60" else 0)
    b, user, tgt = duel(dex, "gengar", ["hiddenpowerfire"], "blissey", hidden_power_power="fixed60")
    assert user.hp_power == 60 and user.hp_type == "Fire"


def test_hidden_power_damage_follows_the_fixed_power(dex):
    for mode, power in (("variable", 70), ("fixed60", 60)):
        b, user, tgt = duel(dex, "gengar", ["hiddenpowerfire"], "swampert", hidden_power_power=mode)
        assert engine_damage(b, user, tgt, "hiddenpowerfire") == calc(power, user.stats["spa"], tgt.stats["spd"], eff=-1)


# ===================================================================== R6 modern Knock Off
def test_modern_knock_off_power_and_item_bonus(dex):
    for mode in ("gen3", "modern"):
        d = {}
        for item in ("leftovers", None):
            b, user, tgt = duel(dex, "tyranitar", ["knockoff"], "swampert", z_kw={"item": item}, knock_off_rule=mode)
            d[item] = engine_damage(b, user, tgt, "knockoff")
        if mode == "gen3":
            assert d["leftovers"] == d[None] == calc(20, user.stats["spa"], tgt.stats["spd"], stab=True)
        else:
            assert d[None] == calc(65, user.stats["spa"], tgt.stats["spd"], stab=True)
            bp = apply_modifier(65, modifier_4096(1.5))
            assert d["leftovers"] == calc(bp, user.stats["spa"], tgt.stats["spd"], stab=True)
            assert 1.4 <= d["leftovers"] / d[None] <= 1.6


def test_knock_off_still_removes_the_item(dex):
    for mode in ("gen3", "modern"):
        b, user, tgt = duel(dex, "tyranitar", ["knockoff"], "swampert", z_kw={"item": "leftovers"}, knock_off_rule=mode)
        turn(b, "knockoff", "zapcannon")
        assert tgt.item is None and tgt.item_consumed == "leftovers"


def test_knock_off_numbers_in_observation_and_greedy(dex):
    b, user, tgt = duel(dex, "tyranitar", ["knockoff"], "swampert", z_kw={"item": "leftovers"}, knock_off_rule="modern")
    view = S.active(observe(b, 0)["me"])["moves"][0]
    assert view["basePower"] == 65
    b0, _, _ = duel(dex, "tyranitar", ["knockoff"], "swampert")
    assert S.active(observe(b0, 0)["me"])["moves"][0]["basePower"] == 20


# ===================================================================== R7 weather from abilities
def _weather_track(dex, mode, turns):
    b = make_battle(dex, [mk(dex, "tyranitar", ["zapcannon"], ability="sandstream")],
                    [mk(dex, "snorlax", ["zapcannon"], ability="thickfat")], rules=rules(ability_weather_turns=mode))
    out = [(b.field.weather, b.field.weather_turns)]
    for _ in range(turns):
        turn(b, "zapcannon", "zapcannon")
        out.append((b.field.weather, b.field.weather_turns))
    return [w for w, _ in out], out[0][1]


def test_ability_weather_lasts_exactly_five_turns(dex):
    perm, perm_turns = _weather_track(dex, "permanent", 7)
    assert perm == ["sandstorm"] * 8 and perm_turns is None
    five, turns0 = _weather_track(dex, "five", 7)
    assert turns0 == 5
    assert five == ["sandstorm"] * 5 + [None] * 3        # up after turns 1-4, gone at the end of turn 5


def test_weather_moves_are_unchanged_by_the_ability_rule(dex):
    for mode in ("permanent", "five"):
        b = make_battle(dex, [mk(dex, "gengar", ["zapcannon"])], [mk(dex, "snorlax", ["zapcannon"])],
                        rules=rules(ability_weather_turns=mode))
        assert b.set_weather("raindance") and b.field.weather_turns == 5


# ===================================================================== R8 type-scaled Spikes
def _spikes_loss(dex, mode, species, layers):
    b = make_battle(dex, [mk(dex, "blissey", ["zapcannon"]), mk(dex, species, ["zapcannon"])],
                    [mk(dex, "snorlax", ["zapcannon"])], rules=rules(spikes_damage=mode))
    b.sides[0].conditions["spikes"] = {"layers": layers}
    turn(b, Action.switch(1), "zapcannon")
    p = b.sides[0].active
    assert p.species.id == species
    return p.maxhp - p.hp, p


def test_spikes_scale_with_ground_effectiveness(dex):
    eff = {"heracross": -1, "snorlax": 0, "forretress": 0, "tyranitar": 1, "magneton": 2}
    for layers, num in ((1, 3), (2, 4), (3, 6)):
        for species, e in eff.items():
            fixed, p = _spikes_loss(dex, "fixed", species, layers)
            assert fixed == p.maxhp * num // 24, (species, layers)
            scaled, p = _spikes_loss(dex, "type_scaled", species, layers)
            raw = p.maxhp * num
            assert scaled == max(1, (raw << e) // 24 if e >= 0 else raw // (24 << -e)), (species, layers)
    # a Flying type is never hurt, in either mode
    for mode in ("fixed", "type_scaled"):
        assert _spikes_loss(dex, mode, "skarmory", 3)[0] == 0


def test_greedy_spike_chip_matches_the_engine(dex):
    for mode in ("fixed", "type_scaled"):
        for species in ("heracross", "snorlax", "tyranitar", "magneton", "skarmory"):
            for layers in (1, 3):
                b = make_battle(dex, [mk(dex, "blissey", ["zapcannon"]), mk(dex, species, ["zapcannon"])],
                                [mk(dex, "snorlax", ["zapcannon"])], rules=rules(spikes_damage=mode))
                b.sides[0].conditions["spikes"] = {"layers": layers}
                obs = observe(b, 0)
                mon = [p for p in obs["me"]["team"] if p["species"] == species][0]
                chip = S._spike_chip(obs, mon, dex, "me")
                turn(b, Action.switch(1), "zapcannon")
                p = b.sides[0].active
                assert abs(chip - (p.maxhp - p.hp)) <= 1.0, (mode, species, layers, chip, p.maxhp - p.hp)


# ===================================================================== Greedy agrees with the engine
def _greedy_vs_engine(dex, a, mid, z, *, a_moves=None, z_kw=None, weather=None, **rule_kw):
    """Greedy's pre-roll damage of our move against the foe's *prior* stats vs the engine's max-roll damage with the
    foe's defensive stats set to the same prior (Greedy cannot see the real ones)."""
    b, user, tgt = duel(dex, a, a_moves or [mid], z, z_kw=z_kw, **rule_kw)
    b.field.weather = weather
    obs = observe(b, 0)
    foe = S.active(obs["opp"])
    for stat in ("def", "spd"):
        tgt.stats[stat] = S._combat_foe_stat(foe, stat, dex, obs)
    view = [m for m in S.active(obs["me"])["moves"] if m["id"] == mid][0]
    info = S._move_info(dex, view, mid, obs)
    greedy = S._pre_roll_damage(obs, S.active(obs["me"]), foe, info, dex, attacker_is_foe=False)
    return greedy, engine_damage(b, user, tgt, mid)


@pytest.mark.parametrize("a,mid,z,kw", [
    ("gengar", "shadowball", "swampert", {"category_rule": "by_move"}),
    ("gengar", "shadowball", "swampert", {}),
    ("tyranitar", "crunch", "swampert", {"category_rule": "by_move"}),
    ("tyranitar", "crunch", "swampert", {}),
    ("zapdos", "thunderbolt", "blissey", {"move_numbers": "modern"}),
    ("zapdos", "thunderbolt", "blissey", {}),
    ("gengar", "hiddenpowerfire", "swampert", {"hidden_power_power": "fixed60"}),
    ("gengar", "hiddenpowerbug", "swampert", {"category_rule": "by_move", "hidden_power_power": "fixed60"}),
    ("tyranitar", "knockoff", "swampert", {"knock_off_rule": "modern", "category_rule": "by_move"}),
])
def test_greedy_damage_equals_the_engine_damage(dex, a, mid, z, kw):
    greedy, engine = _greedy_vs_engine(dex, a, mid, z, z_kw={"item": "leftovers"}, **kw)
    assert greedy == engine, (greedy, engine)


@pytest.mark.parametrize("boost", [False, True])
def test_greedy_damage_equals_the_engine_damage_in_sand(dex, boost):
    greedy, engine = _greedy_vs_engine(dex, "zapdos", "thunderbolt", "tyranitar", weather="sandstorm",
                                       sand_spdef_boost=boost)
    assert greedy == engine
    other = _greedy_vs_engine(dex, "zapdos", "thunderbolt", "tyranitar", weather=None, sand_spdef_boost=boost)
    assert (other[0] == other[1]) and ((greedy != other[0]) == boost)
