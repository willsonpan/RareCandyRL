"""The Model analyzer: observation features match the training features, and the analyzer's output is sound."""

import random

import numpy as np
import pytest

from battle_bot import infer_data
from battle_bot.h2h import new_game
from battle_bot.search import base_action
from engine import observe


def _positions(n_games: int = 4, steps: int = 12):
    """(battle copy, observer) pairs from a few Greedy games under random rules."""
    out = []
    for g in range(n_games):
        b, _, _ = new_game("gen3_ou", 1.0, 7_697_000 + g)
        rng = random.Random(g)
        for s in range(steps):
            if b.ended:
                break
            b.step({x: a for x in (0, 1) if (a := base_action(b, x, "greedy", rng)) is not None})
            if s % 3 == 2:
                out += [(b.clone(), me) for me in (0, 1)]
    return out


def test_observation_features_match_training_features():
    from battle_bot.infer_analyzer import features
    voc, nats = infer_data.vocabs(), infer_data.natures()
    checked = 0
    for b, me in _positions():
        if b.rules.reveals("pokemon"):
            continue                                   # open team sheets show more Pokemon than training saw
        train = infer_data.examples_at(b, me, voc, nats, infer_data.rules_vector(b.rules))
        x, _ = features(observe(b, me), b.rules, b.dex)
        assert len(train) == len(x["species"])
        for i, ex in enumerate(train):
            assert ex["species"] == x["species"][i]
            assert sorted(ex["rmoves"]) == sorted(x["rmoves"][i].tolist())
            assert sorted(ex["mates"]) == sorted(x["mates"][i].tolist())
            keep = [j for j in range(len(ex["num"])) if j not in (2, 3)]       # revealed flags: open info may differ
            assert np.allclose(np.asarray(ex["num"])[keep], x["num"][i][keep], atol=2e-3)
            checked += 1
    assert checked > 0


def test_model_analyzer(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from battle_bot.infer_analyzer import _NETS, features
    from battle_bot.infer_net import InferNet
    from heuristics.analysis import HeuristicAnalyzer, ModelAnalyzer
    b, me = next((b, me) for b, me in _positions() if any(p.revealed for p in b.sides[1 - me].team))
    x, _ = features(observe(b, me), b.rules, b.dex)
    sz = infer_data.sizes()
    torch.manual_seed(0)
    net = InferNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(infer_data.natures()),
                   int(x["num"].shape[1]), emb=8, hidden=16)
    path = tmp_path / "infer.pt"
    net.save(str(path))
    monkeypatch.setenv("RARECANDY_INFER", str(path))
    _NETS.clear()
    assert ModelAnalyzer.available is True
    out = ModelAnalyzer().analyze(observe(b, me), b.dex, b.rules)
    ref = HeuristicAnalyzer().analyze(observe(b, me), b.dex, b.rules)
    assert out["analyzer"] == "model" and out["unknownSlots"] == ref["unknownSlots"]
    for e, r in zip(out["team"], ref["team"]):
        if not e.get("revealed"):
            continue
        assert [m["id"] for m in e["moves"] if m["known"]] == [m["id"] for m in r["moves"] if m["known"]]
        sp = b.dex.species[e["species"]]
        legal = set(b.dex.moves) if sp.can_sketch else sp.learnset_pool
        assert all(m["id"] in legal for m in e["moves"] if not m["known"])
        assert sum(c["prob"] for c in e["item"].get("candidates", [])) <= 100.5


def test_model_analyzer_unavailable_without_checkpoint(tmp_path, monkeypatch):
    from heuristics.analysis import ModelAnalyzer
    monkeypatch.setenv("RARECANDY_INFER", str(tmp_path / "missing.pt"))
    assert ModelAnalyzer.available is False