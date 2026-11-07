"""Engine-backed regressions for public verifier claims."""

import math

import pytest

from engine import Dex, Rules, observe
from heuristics.verify import HeuristicVerifier, check_claim, verify

from conftest import make_battle, mk, turn


def fixed_battle(dex):
    return make_battle(dex, [mk(dex, "blissey", ["seismictoss"])],
                       [mk(dex, "snorlax", ["bodyslam"])])


def grade(b, claim, obs=None):
    return check_claim(claim, obs or observe(b, 0), b.dex, b.rules, request=b.request(0))


def claims(b):
    return verify(observe(b, 0), b.request(0), b.dex, b.rules)["claims"]


def test_injured_target_hp_is_scaled_only_once(dex):
    b = fixed_battle(dex)
    target = b.sides[1].active
    target.hp = round(target.maxhp * .4)
    before = target.hp
    out = grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})
    assert out["verdict"] is False and out["koChanceRange"] == [0, 0]
    turn(b, "seismictoss", "bodyslam")
    assert target.hp == before - 100 and not target.fainted


def test_damage_fraction_uses_maximum_hp_at_every_health_level(dex):
    b = fixed_battle(dex)
    estimates = []
    for pct in (1, .5, .1):
        b.sides[1].active.hp = max(1, round(b.sides[1].active.maxhp * pct))
        damage = next(c for c in claims(b) if c["kind"] == "damage")
        assert damage["verdict"] is True
        estimates.append((damage["pct"], damage["damageRange"]))
    assert estimates[0] == estimates[1] == estimates[2]


def test_overkill_ranges_are_ordered_and_do_not_reject_generated_claims(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderbolt"], nature="modest", evs={"spa": 252})],
                    [mk(dex, "gyarados", ["surf"])])
    damage = next(c for c in claims(b) if c["kind"] == "damage")
    assert damage["pct"] > 1.5
    assert damage["damageRange"][0] <= damage["damageRange"][1]
    assert damage["verdict"] is not False


@pytest.mark.parametrize("gen", [1, 3])
@pytest.mark.parametrize("stage", [-2, 2])
def test_public_defense_boost_is_applied_once_in_damage_prior(gen, stage):
    dex = Dex.load(gen)
    b = make_battle(dex, [mk(dex, "exeggutor", ["psychic"])], [mk(dex, "snorlax", ["bodyslam"])],
                    rules=Rules(preset=f"gen{gen}_ou"))
    b.sides[1].active.boosts["spd"] = stage
    if gen == 1:
        b.sides[1].active.boosts["spa"] = stage
    damage = next(c for c in claims(b) if c["kind"] == "damage")
    assert damage["damageRange"][0] <= damage["damageEstimate"] <= damage["damageRange"][1]
    assert damage["verdict"] is not False


def test_substitute_prevents_single_hit_real_hp_damage_and_ko(dex):
    b = fixed_battle(dex)
    target = b.sides[1].active
    target.hp = 50
    target.volatiles["substitute"] = {"hp": 100}
    out = grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})
    assert out["verdict"] is False and out["damageRange"] == [0, 0]
    assert grade(b, {"kind": "damage", "moveId": "seismictoss", "pct": 0})["verdict"] is True
    turn(b, "seismictoss", "bodyslam")
    assert target.hp == 50 and not target.fainted


@pytest.mark.parametrize("accuracy,evasion,expected", [(0, 6, 1 / 3), (-6, 0, 1 / 3), (6, 0, 1)])
def test_public_accuracy_stages_change_hit_and_ko_chances(dex, accuracy, evasion, expected):
    b = fixed_battle(dex)
    b.sides[0].active.boosts["accuracy"] = accuracy
    b.sides[1].active.boosts["evasion"] = evasion
    b.sides[1].active.hp = 50
    out = grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})
    assert out["hitChanceRange"] == pytest.approx([expected, expected], abs=1e-4)
    assert out["verdict"] is (expected >= .55)
    if expected < .5:
        turn(b, "seismictoss", "bodyslam")
        assert b.sides[1].active.hp == 50


@pytest.mark.parametrize("weather,charged,expected_zero", [(None, False, True),
                                                          ("sunnyday", False, False),
                                                          (None, True, False)])
def test_solar_beam_uses_current_charge_state(dex, weather, charged, expected_zero):
    b = make_battle(dex, [mk(dex, "exeggutor", ["solarbeam"], evs={"spa": 252})],
                    [mk(dex, "swampert", ["surf"])])
    b.field.weather = weather
    b.sides[1].active.hp = 30
    if charged:
        b.sides[0].active.volatiles["twoturnmove"] = {"move": "solarbeam", "duration": 2}
    out = grade(b, {"kind": "ko", "moveId": "solarbeam", "likely": True})
    assert out["verdict"] is (not expected_zero)
    if expected_zero:
        assert out["damageRange"] == [0, 0]
        turn(b, "solarbeam", "surf")
        assert b.sides[1].active.hp == 30


@pytest.mark.parametrize("weather,expected", [("raindance", 1), ("sunnyday", .5), (None, .7)])
def test_thunder_weather_accuracy(dex, weather, expected):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunder"])], [mk(dex, "snorlax", ["bodyslam"])])
    b.field.weather = weather
    assert grade(b, {"kind": "ko", "moveId": "thunder", "likely": True})["hitChanceRange"] == [expected, expected]


@pytest.mark.parametrize("status,rule,expected", [("par", {}, .75),
                                                ("frz", {"freeze_rule": "permanent"}, 0),
                                                ("slp", {"sleep_rule": "gen2"}, 0)])
def test_public_execution_conditions_reduce_ko_chance(dex, status, rule, expected):
    b = make_battle(dex, [mk(dex, "blissey", ["seismictoss"])], [mk(dex, "snorlax", ["bodyslam"])],
                    rules=Rules(values={"held_items": False, **rule}))
    b.sides[0].active.status = status
    b.sides[1].active.hp = 50
    out = grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})
    assert out["koChanceRange"] == [expected, expected]


def test_unknown_sleep_duration_produces_unknown_ko(dex):
    b = fixed_battle(dex)
    b.sides[0].active.status = "slp"
    b.sides[1].active.hp = 50
    out = grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})
    assert out["verdict"] is None and out["confidence"] == 0


def test_gen1_hidden_recalculation_flag_cannot_make_speed_certain():
    dex = Dex.load(1)
    b = make_battle(dex, [mk(dex, "gengar", ["nightshade"])], [mk(dex, "lapras", ["surf"])],
                    rules=Rules(preset="gen1_ou"))
    user = b.sides[0].active
    user.status = "par"
    before = grade(b, {"kind": "speed", "order": "us", "priority": 0})
    user.status_penalty = False
    assert b.action_speed(user) > b.action_speed(b.sides[1].active)
    after = grade(b, {"kind": "speed", "order": "us", "priority": 0})
    assert before == after and after["verdict"] is None


def test_gen1_burn_damage_bounds_cover_hidden_recalculation_flag():
    dex = Dex.load(1)
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "alakazam", ["psychic"])],
                    rules=Rules(preset="gen1_ou"))
    user = b.sides[0].active
    user.status = "brn"
    before = next(c for c in claims(b) if c["kind"] == "damage")
    user.status_penalty = False
    after = next(c for c in claims(b) if c["kind"] == "damage")
    assert before == after
    lo, hi = after["damageRange"]
    assert hi > 1.5 * lo and after["verdict"] is None


@pytest.mark.parametrize("restriction", ["no_pp", "recharge", "encore", "choice"])
def test_generated_claims_only_use_current_legal_moves(dex, restriction):
    b = make_battle(dex, [mk(dex, "blissey", ["seismictoss", "icebeam"], item="choiceband")],
                    [mk(dex, "snorlax", ["bodyslam"])])
    user = b.sides[0].active
    if restriction == "no_pp":
        user.moves[0].pp = 0
    elif restriction == "recharge":
        user.volatiles["mustrecharge"] = {}
    else:
        user.volatiles["encore" if restriction == "encore" else "choicelock"] = {"move": "icebeam"}
    req = b.request(0)
    legal = {a.move_id for a in req.actions if a.kind == "move"}
    out = verify(observe(b, 0), req, dex, b.rules)
    assert all(c.get("moveId") in legal for c in out["claims"] if "moveId" in c)
    assert not any(c.get("moveId") == "seismictoss" for c in out["claims"])
    assert grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})["verdict"] is False


def test_struggle_is_verified_when_all_move_pp_is_exhausted(dex):
    b = fixed_battle(dex)
    b.sides[0].active.moves[0].pp = 0
    assert {c["moveId"] for c in claims(b) if "moveId" in c} == {"struggle"}


def test_correct_immunity_claims_pass_and_incorrect_ones_fail(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake"])], [mk(dex, "gengar", ["thunderbolt"])])
    b.sides[1].active.revealed_ability = True
    assert grade(b, {"kind": "damage", "moveId": "earthquake", "pct": 0})["verdict"] is True
    assert grade(b, {"kind": "ko", "moveId": "earthquake", "likely": False})["verdict"] is True
    assert grade(b, {"kind": "ko", "moveId": "earthquake", "likely": True})["verdict"] is False
    assert grade(b, {"kind": "damage", "moveId": "earthquake", "pct": .5})["verdict"] is False


def test_speed_prior_cannot_confidently_reject_a_legal_hidden_spread(dex):
    b = make_battle(dex, [mk(dex, "gengar", ["thunderbolt"], nature="timid", evs={"spe": 252})],
                    [mk(dex, "jolteon", ["thunderbolt"])])
    assert b.action_speed(b.sides[0].active) > b.action_speed(b.sides[1].active)
    out = grade(b, {"kind": "speed", "order": "us", "priority": 0})
    assert out["verdict"] is None and out["confidence"] == 0


def test_legality_cannot_be_forged_by_a_claim_action_list(dex):
    b = fixed_battle(dex)
    claim = {"kind": "legal", "actionKind": "move", "index": 99, "moveId": "splash", "itemId": None,
             "legalActions": [{"kind": "move", "index": 99, "moveId": "splash", "itemId": None}]}
    assert grade(b, claim)["verdict"] is False
    assert check_claim(claim, observe(b, 0), dex, b.rules)["verdict"] is None
    assert "legalActions" not in grade(b, claim)
    real = b.request(0).actions[0]
    valid = {"kind": "legal", "actionKind": real.kind, "index": real.index,
             "moveId": real.move_id, "itemId": real.item_id}
    assert HeuristicVerifier().check(valid, observe(b, 0), dex, b.rules, request=b.request(0))["verdict"] is True


def test_changing_hidden_active_sets_does_not_change_public_verdicts(dex):
    first = make_battle(dex, [mk(dex, "gengar", ["thunderbolt"])], [mk(dex, "jolteon", ["thunderbolt"])])
    second = make_battle(dex, [mk(dex, "gengar", ["thunderbolt"])],
                         [mk(dex, "jolteon", ["thunderbolt"], nature="timid", evs={"spe": 252, "hp": 252})])
    assert observe(first, 0) == observe(second, 0)
    assert claims(first) == claims(second)


@pytest.mark.parametrize("pct", [float("nan"), float("inf"), -1, "garbage"])
def test_invalid_damage_claims_are_unknown(dex, pct):
    assert grade(fixed_battle(dex), {"kind": "damage", "moveId": "seismictoss", "pct": pct})["verdict"] is None


@pytest.mark.parametrize("gen", [1, 2, 3])
def test_verification_across_generation_rules(gen):
    dex = Dex.load(gen)
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "alakazam", ["psychic"])],
                    rules=Rules(preset=f"gen{gen}_ou"))
    out = claims(b)
    assert out and all(c["verdict"] is not False for c in out)
    for c in out:
        if "damageRange" in c:
            assert all(math.isfinite(v) and v >= 0 for v in c["damageRange"])
