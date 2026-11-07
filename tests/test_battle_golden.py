"""Seeded engine battles replay exactly as recorded before the Phase 1 rule expansion (the new rules default to Gen 3).

The reference is ``tests/fixtures/battle_golden.json`` (``scripts/make_battle_golden.py``). If this fails after an
engine change, a default behaviour changed: damage, accuracy, status, weather, hazards, items or move data.
"""
import json
import os
import sys

import pytest


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_battle_golden import play                                  # noqa: E402

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "battle_golden.json")


@pytest.fixture(autouse=True)
def legacy_team_draw(monkeypatch):
    """The golden pins engine behaviour, not team draws: keep the pre-learnset teams it was recorded with."""
    monkeypatch.setenv("RARECANDY_SHOWDOWN_LEARNSETS", "0")


def test_seeded_battles_unchanged():
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)
    bad = [seed for seed, ref in golden["games"].items() if play(int(seed)) != ref]
    assert not bad, f"battles changed for seeds {bad}"
