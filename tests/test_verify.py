"""Heuristic process verifier: public claims only, true / false / unknown."""

import copy

from engine import observe
from heuristics.verify import HeuristicVerifier, ModelVerifier, check_claim, verify

from conftest import make_battle, mk


def _legal(req):
    return [{"kind": a.kind, "index": a.index, "moveId": a.move_id, "itemId": a.item_id}
            for a in req.actions]


def _grade(claim, b, side=0):
    obs, req = observe(b, side), b.request(side)
    if claim.get("kind") == "legal":
        claim = {**claim, "legalActions": _legal(req)}
    return check_claim(claim, obs, b.dex, b.rules, request=req)


# --------------------------------------------------------------------------- type chart
def test_earthquake_is_super_effective_on_tyranitar(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "icebeam"])],
                    [mk(dex, "tyranitar", ["rockslide"])])
    out = _grade({"kind": "type", "moveId": "earthquake", "effect": "se"}, b)
    assert out["verdict"] is True and out["confidence"] == 1.0


def test_false_type_claim_is_rejected(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake"])], [mk(dex, "tyranitar", ["rockslide"])])
    assert _grade({"kind": "type", "moveId": "earthquake", "effect": "immune"}, b)["verdict"] is False


def test_flying_immunity_is_reported(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "surf"])],
                    [mk(dex, "skarmory", ["spikes"])])
    assert _grade({"kind": "type", "moveId": "earthquake", "effect": "immune"}, b)["verdict"] is True
    assert _grade({"kind": "type", "moveId": "earthquake", "effect": "se"}, b)["verdict"] is False


# --------------------------------------------------------------------------- speed / damage / legal
def test_speed_claim_on_a_clear_outspeed(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderbolt"])], [mk(dex, "snorlax", ["bodyslam"])])
    us = _grade({"kind": "speed", "order": "us", "priority": 0}, b)
    them = _grade({"kind": "speed", "order": "them", "priority": 0}, b)
    assert us["verdict"] is True
    assert them["verdict"] is False


def test_damage_claim_near_the_public_estimate_is_true(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake"])], [mk(dex, "tyranitar", ["rockslide"])])
    obs, req = observe(b, 0), b.request(0)
    auto = verify(obs, req, dex, b.rules)
    dmg = next(c for c in auto["claims"] if c["kind"] == "damage" and c["moveId"] == "earthquake")
    # Hidden bulk can make a point estimate unverifiable; it must not contradict itself.
    assert dmg["verdict"] is not False
    far = check_claim({"kind": "damage", "moveId": "earthquake", "pct": 10}, obs, dex, b.rules, request=req)
    assert far["verdict"] is False


def test_legal_action_claims_use_the_request_only(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "surf"])],
                    [mk(dex, "tyranitar", ["rockslide"])])
    req = b.request(0)
    real = next(a for a in req.actions if a.move_id == "earthquake")
    obs = observe(b, 0)
    legal = _legal(req)
    ok = check_claim({"kind": "legal", "actionKind": real.kind, "index": real.index,
                      "moveId": real.move_id, "itemId": real.item_id, "legalActions": legal},
                     obs, dex, b.rules, request=req)
    bad = check_claim({"kind": "legal", "actionKind": "move", "index": 99, "moveId": "splash",
                       "itemId": None, "legalActions": legal}, obs, dex, b.rules, request=req)
    assert ok["verdict"] is True and bad["verdict"] is False


# --------------------------------------------------------------------------- unknown / no peek
def test_hidden_partner_is_never_named(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake"])],
                    [mk(dex, "tyranitar", ["rockslide"]), mk(dex, "gengar", ["thunderbolt"])])
    out = verify(observe(b, 0), b.request(0), dex, b.rules)
    assert "gengar" not in str(out).lower()
    hidden = [p for p in observe(b, 0)["opp"]["team"] if not p["revealed"]]
    assert hidden


def test_verifier_ignores_hidden_bench_changes(dex):
    lead = mk(dex, "tyranitar", ["rockslide"], item="leftovers")
    a = verify(*_obs_req(make_battle(dex, [mk(dex, "swampert", ["earthquake", "icebeam"])],
                                     [copy.deepcopy(lead), mk(dex, "gengar", ["thunderbolt"])])),
               dex)
    b = verify(*_obs_req(make_battle(dex, [mk(dex, "swampert", ["earthquake", "icebeam"])],
                                     [copy.deepcopy(lead), mk(dex, "gengar", ["explosion", "willowisp"],
                                                             item="lumberry")])),
               dex)
    assert a == b


def _obs_req(battle):
    return observe(battle, 0), battle.request(0)


def test_model_verifier_is_a_placeholder():
    assert ModelVerifier.available is False
    assert HeuristicVerifier.available is True
