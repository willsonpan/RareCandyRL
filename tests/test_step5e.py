"""Rule-blind repair of the opponent's team-set team (bridge/rule_sweep.py set_team)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("engine")

from bridge.rule_sweep import (OPP_TEAM_SET_ENV, OPP_TEAM_SIDE_ENV, MODEL_TEAM_ENV, RULES_SEED,  # noqa: E402
                               RuleSweep, _hp_target, set_team)

COMP = Path(os.environ.get("METAMON_CACHE_DIR", Path.home() / "metamon_cache")) / "teams" / "competitive_rc" / "gen3ou"
needs_set = pytest.mark.skipif(not list(COMP.glob("*.gen3ou_team")), reason="competitive_rc gen3ou teams not found")


def test_hidden_power_target_never_has_the_wrong_type():
    _, _, dex, _, _ = RuleSweep("0").draw(0)
    for t in ("Steel", "Dark", "Grass", "Ice", "Fire"):
        mid = _hp_target(dex, t)
        if mid is not None:
            assert dex.moves[mid].base_id == "hiddenpower"
            assert mid == "hiddenpower" or dex.moves[mid].type == t
@needs_set
def test_fixed_rules_use_teams_as_they_are():
    sweep = RuleSweep("0", RULES_SEED)
    for p in range(5):
        rules, _, dex, _, _ = sweep.draw(p)
        team, info = set_team("competitive_rc", dex, rules, f"{RULES_SEED}-0-{p}-opp")
        assert team is not None and info["opp_team_repairs"] == [] and not info["opp_team_repaired"]


@needs_set
def test_random_rules_mostly_get_a_real_team_that_is_legal():
    from engine.team import validate_team
    sweep, fallback, repaired = RuleSweep("all", RULES_SEED), 0, 0
    for p in range(40):
        rules, _, dex, _, _ = sweep.draw(p)
        team, info = set_team("competitive_rc", dex, rules, f"{RULES_SEED}-all-{p}-opp")
        if team is None:
            fallback += 1
            continue
        validate_team(dex, team, rules)                                  # raises if illegal
        repaired += bool(info["opp_team_repaired"])
    assert fallback <= 8, f"{fallback}/40 pairs still fall back to a random team"
    assert repaired > 0


@needs_set
def test_battles_build_with_repaired_teams(monkeypatch):
    monkeypatch.setenv(OPP_TEAM_SET_ENV, "competitive_rc")
    monkeypatch.setenv(OPP_TEAM_SIDE_ENV, "0")
    monkeypatch.delenv(MODEL_TEAM_ENV, raising=False)
    for p in range(10):
        battle, a = RuleSweep("all", RULES_SEED).build(p, 0, battle_seed=100 + p, max_turns=1000)
        assert not battle.ended and "opp_team" in a