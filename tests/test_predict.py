"""Heuristic rating-conditioned action predictor: public information only."""

import copy
import math
import random

from engine import observe
from heuristics.predict import HeuristicPredictor, ModelPredictor, predict, sample_action, temperature
from heuristics.score import pick

from conftest import make_battle, mk


def _obs_req(b, side=0):
    return observe(b, side), b.request(side)


def test_high_rating_collapses_onto_greedy(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "icebeam", "surf", "protect"])],
                    [mk(dex, "tyranitar", ["rockslide"])])
    obs, req = _obs_req(b)
    greedy = pick(obs, req, dex, mode="greedy", rng=random.Random(0))
    ranked = predict(obs, req, dex, b.rules, rating=1800)["actions"]
    top = ranked[0]
    assert top["top"] is True
    assert top["kind"] == greedy.kind and top["index"] == greedy.index
    assert top["moveId"] == greedy.move_id


def test_low_rating_is_flatter_than_high_rating(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "icebeam", "surf", "protect"])],
                    [mk(dex, "tyranitar", ["rockslide"])])
    obs, req = _obs_req(b)
    lo = predict(obs, req, dex, b.rules, rating=1000)
    hi = predict(obs, req, dex, b.rules, rating=1800)
    assert temperature(1000) > temperature(1800)
    assert lo["actions"][0]["prob"] < hi["actions"][0]["prob"]

    def _ent(rows):
        ps = [max(1e-9, r["prob"] / 100.0) for r in rows]
        return -sum(p * math.log(p) for p in ps)

    assert _ent(lo["actions"]) > _ent(hi["actions"])


def test_sample_action_is_legal(dex):
    b = make_battle(dex, [mk(dex, "swampert", ["earthquake", "surf"])],
                    [mk(dex, "tyranitar", ["rockslide"])])
    obs, req = _obs_req(b)
    rng = random.Random(0)
    for _ in range(20):
        a = sample_action(obs, req, dex, rng, b.rules, rating=1400)
        assert a in req.actions


def test_predictor_ignores_hidden_bench_changes(dex):
    lead = mk(dex, "tyranitar", ["rockslide"], item="leftovers")
    mine = [mk(dex, "swampert", ["earthquake", "icebeam", "surf"])]
    p1 = predict(*_obs_req(make_battle(dex, mine, [copy.deepcopy(lead),
                                                   mk(dex, "gengar", ["thunderbolt"])])),
                 dex, rating=1500)
    p2 = predict(*_obs_req(make_battle(dex, mine, [copy.deepcopy(lead),
                                                   mk(dex, "gengar", ["explosion"], item="lumberry")])),
                 dex, rating=1500)
    assert p1["actions"] == p2["actions"]


def test_model_predictor_is_a_placeholder():
    assert ModelPredictor.available is False
    assert HeuristicPredictor.available is True
    assert HeuristicPredictor.kind == "behaviour"
