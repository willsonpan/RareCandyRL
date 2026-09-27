"""Heuristic counterfactual metagame: usage reweighted by the rules in force."""

import random

from engine import Dex, Rules, validate_team
from heuristics.meta import (
    HeuristicMeta, ModelMeta, predicted_weights, predict_meta, sample_team,
)


def test_ou_prior_ranks_common_gen3_species():
    dex = Dex.load()
    out = predict_meta(dex, Rules(preset="gen3_ou"), limit=12)
    ids = {s["id"] for s in out["species"]}
    assert ids & {"swampert", "tyranitar", "metagross", "skarmory", "blissey"}
    assert out["poolSize"] >= 12
    assert out["species"][0]["share"] > 0
    shares = [s["share"] for s in out["species"]]
    assert shares == sorted(shares, reverse=True)


def test_items_off_downweights_leftovers_walls():
    dex = Dex.load()
    on = predicted_weights(dex, Rules(preset="gen3_ou"))
    off = predicted_weights(dex, Rules(values={"held_items": False}))

    def share(w, sid):
        tot = sum(w.values()) or 1.0
        return w.get(sid, 0.0) / tot

    assert share(off, "blissey") < share(on, "blissey")


def test_gen1_chart_drops_or_retypes_dark_steel():
    dex = Dex.load(3, "gen1")
    w = predicted_weights(dex, Rules(values={"type_chart": "gen1", "species_pool": "gen3"}))
    assert "umbreon" not in w and "registeel" not in w


def test_sampled_meta_team_is_legal():
    rng = random.Random(11)
    for preset in ("gen3_ou", "gen2_ou", "gen1_ou"):
        rules = Rules(preset=preset)
        dex = Dex.load(rules.gen, rules.chart)
        team = sample_team(dex, rules, rng)
        validate_team(dex, team, rules)
        assert 1 <= len(team) <= rules["team_size"]


def test_model_meta_is_a_placeholder():
    assert ModelMeta.available is False
    assert HeuristicMeta.available is True
    assert HeuristicMeta.kind == "meta"
