"""Showdown learnset legality (data/gen<N>/illegal_move_combos.json, scripts/build_learnset_combos.py).

On by default: every set the engine validates or draws is one Showdown accepts (egg-move chains, event-only moves,
incompatible pairs, Sketch bans). RARECANDY_SHOWDOWN_LEARNSETS=0 restores the legacy draw, which only the engine
golden test uses.
"""
import random

import pytest

from conftest import mk
from engine import Dex, Rules, random_team
from engine.team import SHOWDOWN_LEARNSETS_ENV, _learnset_combos, illegal_learnset_combos, showdown_learnsets, validate_set


@pytest.mark.parametrize("gen", [1, 2, 3])
def test_combo_tables_name_learnable_moves(gen):
    dex = Dex.load(gen)
    table = _learnset_combos(gen)
    assert table or gen == 1          # gen 1 has no learnset conflicts (checked by scripts/check_team_legality.py)
    for sid, combos in table.items():
        for combo in combos:
            assert 1 <= len(combo) <= 4
            assert all(m in dex.moves for m in combo), (sid, combo)


def test_on_by_default(monkeypatch):
    monkeypatch.delenv(SHOWDOWN_LEARNSETS_ENV, raising=False)
    assert showdown_learnsets()
    dex = Dex.load(3)
    assert illegal_learnset_combos(dex, "tyranitar")


def test_zero_restores_the_legacy_draw(monkeypatch):
    monkeypatch.setenv(SHOWDOWN_LEARNSETS_ENV, "0")
    dex = Dex.load(3)
    assert illegal_learnset_combos(dex, "tyranitar") == ()
    assert not validate_set(dex, mk(dex, "tyranitar", ["dragondance", "pursuit"], item="leftovers"), Rules(preset="gen3_ou"))


def test_reports_an_illegal_egg_move_pair(monkeypatch):
    monkeypatch.delenv(SHOWDOWN_LEARNSETS_ENV, raising=False)
    dex = Dex.load(3)
    problems = validate_set(dex, mk(dex, "tyranitar", ["dragondance", "pursuit"], item="leftovers"), Rules(preset="gen3_ou"))
    assert any("Showdown learnset check" in p for p in problems)


def test_smeargle_cannot_sketch_explosion(monkeypatch):
    monkeypatch.delenv(SHOWDOWN_LEARNSETS_ENV, raising=False)
    dex = Dex.load(2)
    problems = validate_set(dex, mk(dex, "smeargle", ["explosion", "spore"]), Rules(preset="gen2_ou"))
    assert any("explosion" in p for p in problems)


@pytest.mark.parametrize("gen, preset", [(1, "gen1_ou"), (2, "gen2_ou"), (3, "gen3_ou")])
def test_random_teams_avoid_every_listed_combo(monkeypatch, gen, preset):
    monkeypatch.delenv(SHOWDOWN_LEARNSETS_ENV, raising=False)
    dex, rules = Dex.load(gen), Rules(preset=preset)
    table = _learnset_combos(gen)
    rng = random.Random(7)
    for _ in range(200):
        for p in random_team(dex, rng=rng, rules=rules):
            for combo in table.get(p.species, ()):
                assert not all(m in p.moves for m in combo), (p.species, p.moves, combo)
