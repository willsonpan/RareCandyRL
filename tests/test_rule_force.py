"""Forced rules for paired tests (RARECANDY_FORCE_RULE / kakuna_shards --force-rule): parsing, validation, and that a forced
run plays exactly the same teams as its unforced control, with only the forced rule changed."""
from __future__ import annotations

import pytest

pytest.importorskip("engine")

from bridge.rule_sweep import FIXED, FORCE_RULE_ENV, RULES_SEED, RuleSweep, force_rules, parse_forced   # noqa: E402


def test_empty_text_forces_nothing():
    assert parse_forced("") == {}
    assert parse_forced(None) == {}
    assert parse_forced("   ") == {}


def test_parses_enum_bool_and_several_rules():
    assert parse_forced("category_rule=by_move") == {"category_rule": "by_move"}
    assert parse_forced("status_immunities=modern") == {"status_immunities": "modern"}
    assert parse_forced("explosion_halves_defense=false") == {"explosion_halves_defense": False}
    assert parse_forced("category_rule=by_move, status_immunities=modern") == {
        "category_rule": "by_move", "status_immunities": "modern"}


@pytest.mark.parametrize("text", [
    "not_a_rule=1",               # unknown key
    "species_pool=x",             # a fixed rule
    "category_rule",              # no value
    "category_rule=nope",         # not an option of the enum
    "explosion_halves_defense=maybe",
])
def test_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_forced(text)


def test_forced_draw_matches_control_teams_and_changes_only_the_forced_rule(monkeypatch):
    monkeypatch.setenv("RARECANDY_RULE_SET", "v2")
    monkeypatch.delenv(FORCE_RULE_ENV, raising=False)
    control = RuleSweep("0", seed=RULES_SEED)
    monkeypatch.setenv(FORCE_RULE_ENV, "category_rule=by_move")
    forced = RuleSweep("0", seed=RULES_SEED)
    assert control.forced == {} and forced.forced == {"category_rule": "by_move"}
    for pair in range(8):
        r0, c0, _, a0, b0 = control.draw(pair)
        r1, c1, _, a1, b1 = forced.draw(pair)
        assert [s.species for s in a1] == [s.species for s in a0]
        assert [s.species for s in b1] == [s.species for s in b0]
        assert c0 == [] and c1 == ["category_rule"]
        assert r1.values["category_rule"] == "by_move"
        differ = {key for key in r0.values if r0.values[key] != r1.values[key]}
        assert differ == {"category_rule"}
        assert all(r1.values[key] == r0.values[key] for key in FIXED)


def test_assignment_records_the_forced_rule(monkeypatch):
    monkeypatch.setenv("RARECANDY_RULE_SET", "v2")
    monkeypatch.setenv(FORCE_RULE_ENV, "status_immunities=modern")
    sweep = RuleSweep("0", seed=RULES_SEED)
    _, assignment = sweep.build(0, 0, 1)
    assert assignment["forced"] == {"status_immunities": "modern"}
    assert assignment["changed"] == {"status_immunities": "modern"}
    assert assignment["rule_set"] == "v2"


def test_unforced_assignment_has_no_forced_key(monkeypatch):
    monkeypatch.setenv("RARECANDY_RULE_SET", "v2")
    monkeypatch.delenv(FORCE_RULE_ENV, raising=False)
    _, assignment = RuleSweep("0", seed=RULES_SEED).build(0, 0, 1)
    assert "forced" not in assignment


def test_force_rules_leaves_the_draw_alone_when_nothing_changes():
    from engine.rules import PRESETS, Rules
    rules = Rules(values={}, preset="gen3_ou")
    out, changed = force_rules(rules, {"category_rule": "by_type"}, "gen3_ou")   # already the default
    assert changed == []
    assert out.values["category_rule"] == PRESETS["gen3_ou"]["category_rule"]
