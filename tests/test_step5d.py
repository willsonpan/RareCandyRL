"""Test 2: the opponent side brings a team of Metamon's competitive set (RARECANDY_OPP_TEAM_SET)."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

pytest.importorskip("engine")

from bridge.rule_sweep import (MODEL_TEAM_ENV, MODEL_TEAM_SIDE_ENV, OPP_TEAM_SET_ENV, OPP_TEAM_SIDE_ENV,  # noqa: E402
                               RuleSweep)

COMP = Path(os.environ.get("METAMON_CACHE_DIR", Path.home() / "metamon_cache")) / "teams" / "competitive_rc" / "gen3ou"
needs_set = pytest.mark.skipif(not list(COMP.glob("*.gen3ou_team")), reason="competitive_rc gen3ou teams not found")


def _norm(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def _model_available() -> bool:
    try:
        from heuristics.select import ModelSelector
        return bool(ModelSelector.available)
    except Exception:
        return False


def _species(battle, side) -> list[str]:
    return sorted(_norm(p.species.name) for p in battle.sides[side].team)


@needs_set
def test_opponent_gets_a_competitive_team_on_fixed_rules(monkeypatch):
    monkeypatch.setenv(OPP_TEAM_SET_ENV, "competitive_rc")
    monkeypatch.setenv(OPP_TEAM_SIDE_ENV, "0")
    monkeypatch.delenv(MODEL_TEAM_ENV, raising=False)
    battle, a = RuleSweep("0", 8_950_000).build(2, 0, battle_seed=7, max_turns=1000)
    assert a["opp_team"].endswith(".gen3ou_team") and not a["opp_team_repaired"]
    assert _species(battle, 0) == sorted(_norm(s) for s in a["opp_team_species"])
    monkeypatch.delenv(OPP_TEAM_SET_ENV)
    plain, _ = RuleSweep("0", 8_950_000).build(2, 0, battle_seed=7, max_turns=1000)
    assert _species(battle, 1) == _species(plain, 1)                      # our side keeps its sweep team


@needs_set
def test_random_rules_always_build_and_mostly_use_real_teams(monkeypatch):
    monkeypatch.setenv(OPP_TEAM_SET_ENV, "competitive_rc")
    monkeypatch.delenv(MODEL_TEAM_ENV, raising=False)
    kinds = []
    for p in range(8):
        _, a = RuleSweep("all", 8_950_000).build(p, 0, battle_seed=10 + p, max_turns=1000)
        kinds.append(a["opp_team"])
    assert all(k == "sweep-fallback" or k.endswith(".gen3ou_team") for k in kinds)
    assert sum(k.endswith(".gen3ou_team") for k in kinds) >= 2


@needs_set
@pytest.mark.skipif(not _model_available(), reason="team model unavailable")
def test_same_opponent_team_with_and_without_the_model_team(monkeypatch):
    monkeypatch.setenv(OPP_TEAM_SET_ENV, "competitive_rc")
    monkeypatch.setenv(OPP_TEAM_SIDE_ENV, "0")
    monkeypatch.setenv(MODEL_TEAM_SIDE_ENV, "1")
    monkeypatch.delenv(MODEL_TEAM_ENV, raising=False)
    b1, a1 = RuleSweep("all", 8_950_000).build(4, 1, battle_seed=3, max_turns=1000)
    monkeypatch.setenv(MODEL_TEAM_ENV, "1")
    b2, a2 = RuleSweep("all", 8_950_000).build(4, 1, battle_seed=3, max_turns=1000)
    assert a1["opp_team"] == a2["opp_team"] and _species(b1, 0) == _species(b2, 0)
    assert a2["model_team_side"] == 1 and _species(b2, 1) == sorted(_norm(s) for s in a2["model_team"])


@needs_set
def test_model_and_team_set_on_the_same_side_is_refused(monkeypatch):
    monkeypatch.setenv(OPP_TEAM_SET_ENV, "competitive_rc")
    monkeypatch.setenv(OPP_TEAM_SIDE_ENV, "1")
    monkeypatch.setenv(MODEL_TEAM_ENV, "1")
    monkeypatch.setenv(MODEL_TEAM_SIDE_ENV, "1")
    with pytest.raises(ValueError):
        RuleSweep("0", 8_950_000).build(0, 0, battle_seed=1, max_turns=1000)