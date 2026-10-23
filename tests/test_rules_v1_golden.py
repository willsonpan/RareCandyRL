"""The v1 random-rule draws never change: ``Rules.sample``, the rule vector and the random-rules sweep (pairs 0-199).

The reference is ``tests/fixtures/rules_v1_golden.json`` (``scripts/make_rules_golden.py``, recorded before the
Phase 1 rule expansion). Any new rule field must stay out of these draws and out of the vector; if this test
fails, the v1 benchmark (and every checkpoint that reads the rule vector) is affected.
"""
import json
import os
import random

import pytest

from bridge.rule_sweep import RuleSweep
from engine.rules import Rules

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "rules_v1_golden.json")


@pytest.fixture(scope="module")
def golden():
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(autouse=True)
def v1_rule_set(monkeypatch):
    monkeypatch.delenv("RARECANDY_RULE_SET", raising=False)


def _team(team):
    return [[str(s.species), [str(m) for m in s.moves], str(s.item), str(s.ability)] for s in team]


def test_vector_length_and_preset_vector_unchanged(golden):
    assert Rules.vector_size() == golden["vector_size"]
    assert len(Rules(preset="gen3_ou").vector()) == golden["vector_size"]
    assert Rules(preset="gen3_ou").vector() == pytest.approx(golden["gen3_ou_vector"])


def test_rules_sample_unchanged(golden):
    for seed, values in golden["sample"].items():
        assert Rules.sample(random.Random(int(seed))).values == values, f"Rules.sample(Random({seed})) changed"


@pytest.mark.parametrize("label", ["1", "2", "all"])
def test_sweep_draws_unchanged(golden, label):
    sweep = RuleSweep(label)
    for pair, ref in enumerate(golden["sweep"][label]):
        rules, changed, _, team_a, team_b = sweep.draw(pair)
        assert {k: rules.values[k] for k in changed} == ref["changed"], f"{label} pair {pair}: rules changed"
        assert _team(team_a) == ref["a"] and _team(team_b) == ref["b"], f"{label} pair {pair}: teams changed"
