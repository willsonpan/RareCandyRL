"""Independent labels and coverage for every verifier claim type."""

import copy
import importlib
import sys
from pathlib import Path

import pytest

from engine import observe

from conftest import make_battle, mk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_joint import collect, score_verify
from verify_labels import move_labels


def fixed_battle(dex):
    return make_battle(dex, [mk(dex, "blissey", ["seismictoss"])], [mk(dex, "snorlax", ["bodyslam"])])


def step(b, samples=32):
    return {"obs": observe(b, 0), "request": b.request(0), "dex": b.dex, "rules": b.rules,
            "foe_revealed": True, "me_spe": b.action_speed(b.sides[0].active),
            "foe_spe": b.action_speed(b.sides[1].active),
            "move_labels": move_labels(b, b.request(0), samples=samples, seed=11)}


def test_engine_labels_read_real_hp_and_do_not_mutate_battle(dex):
    b = fixed_battle(dex)
    b.sides[1].active.hp = 184
    before = copy.deepcopy(observe(b, 0))
    rng_state = b.rng._r.getstate()
    labels = move_labels(b, b.request(0), samples=8)
    assert labels[0]["damage"] == pytest.approx(100 / b.sides[1].active.maxhp)
    assert labels[0]["koChance"] == 0
    assert observe(b, 0) == before
    assert b.rng._r.getstate() == rng_state


@pytest.mark.parametrize("condition", ["substitute", "charge", "sleep"])
def test_rollout_labels_include_turn_blockers(dex, condition):
    if condition == "charge":
        b = make_battle(dex, [mk(dex, "exeggutor", ["solarbeam"])], [mk(dex, "swampert", ["surf"])])
    else:
        b = fixed_battle(dex)
    b.sides[1].active.hp = 50
    if condition == "substitute":
        b.sides[1].active.volatiles["substitute"] = {"hp": 100}
    if condition == "sleep":
        b.sides[0].active.status = "slp"
        b.sides[0].active.status_state = {"time": 3}
    label = move_labels(b, b.request(0), samples=8)[0]
    assert label["damage"] == 0 and label["koChance"] == 0


def test_evaluation_checks_all_five_kinds(dex):
    out = score_verify([step(fixed_battle(dex))])
    assert set(out["byKind"]) == {"type", "speed", "damage", "ko", "legal"}
    assert all(row["samples"] > 0 for row in out["byKind"].values())
    assert out["byKind"]["damage"]["correct"] > 0
    assert out["byKind"]["ko"]["correct"] == 2


def test_ko_threshold_changes_are_measured_against_fixed_labels(dex, monkeypatch):
    b = fixed_battle(dex)
    b.sides[1].active.hp = 50
    b.sides[0].active.status = "par"
    labels = step(b, samples=64)
    module = importlib.import_module("heuristics.verify")
    before = score_verify([labels])
    monkeypatch.setattr(module, "KO_LIKELY", .99)
    after = score_verify([labels])
    assert before["byKind"]["ko"]["correct"] == 2
    assert after["byKind"]["ko"]["wrong"] == 2
    assert before["score"] > after["score"]


def test_damage_tolerance_changes_are_measured(dex, monkeypatch):
    labels = step(fixed_battle(dex))
    module = importlib.import_module("heuristics.verify")
    before = score_verify([labels])
    monkeypatch.setattr(module, "DAMAGE_SLACK", 0)
    after = score_verify([labels])
    assert before["byKind"]["damage"] != after["byKind"]["damage"]
    assert before["score"] != after["score"]


def test_ambiguous_sampled_ko_is_not_treated_as_ground_truth(dex):
    labels = step(fixed_battle(dex))
    labels["move_labels"][0].update(koChance=.53, koInterval=[.36, .70])
    out = score_verify([labels])
    assert out["byKind"]["ko"]["samples"] == 0
    assert out["byKind"]["ko"]["ambiguousLabels"] == 2
    assert out["ambiguousEngineLabels"] == 2


def test_noisy_damage_mean_is_reported_as_ambiguous(dex):
    labels = step(fixed_battle(dex))
    labels["move_labels"][0]["damageInterval"] = [.1, .4]
    out = score_verify([labels])
    assert out["byKind"]["damage"]["samples"] == 1
    assert out["byKind"]["damage"]["ambiguousLabels"] == 1
    assert out["byKind"]["damage"]["wrong"] == 0


def test_speed_gold_uses_effective_speed_including_paralysis(dex):
    b = make_battle(dex, [mk(dex, "jolteon", ["thunderbolt"])], [mk(dex, "snorlax", ["bodyslam"])])
    b.sides[0].active.status = "par"
    st = step(b)
    assert st["me_spe"] < st["foe_spe"]
    out = score_verify([st])
    assert out["byKind"]["speed"]["wrong"] == 0


def test_trace_collection_includes_engine_labels():
    out = collect(1, 9, sample_every=20, label_samples=2)   # a seed whose sampled steps offer moves
    assert out["games"] == 1 and out["steps"]
    assert any(st["move_labels"] for st in out["steps"])
    for st in out["steps"]:
        assert all(label["samples"] == 2 for label in st["move_labels"])


def test_empty_evaluation_has_no_fabricated_perfect_score():
    out = score_verify([])
    assert out["score"] == 0 and out["clearN"] == 0
