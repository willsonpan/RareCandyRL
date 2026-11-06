"""N3 (midgame test): search_off="LO-HI" turns the search off inside a turn window (the base policy plays there)."""
from __future__ import annotations

import pytest

from battle_bot.search import SearchConfig, config_from_spec, search_window

pytest.importorskip("engine")


def _battle():
    from bridge.rule_sweep import RuleSweep
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=7_799_400, max_turns=1000)
    return battle


def test_window_parses_and_empty_is_off():
    assert search_window("") is None
    assert search_window("20-39") == (20, 39)
    assert search_window("0-0") == (0, 0)


@pytest.mark.parametrize("bad", ["20", "39-20", "a-b", "-5-9", "20-"])
def test_bad_windows_are_rejected(bad):
    with pytest.raises(ValueError, match="search_off"):
        SearchConfig(search_off=bad)


def test_window_comes_from_a_spec_and_default_is_off():
    assert SearchConfig().search_off == ""
    assert config_from_spec("sharp@search_off=20-39").search_off == "20-39"


def test_search_is_skipped_only_inside_the_window():
    from battle_bot import search as search_mod
    battle = _battle()
    cfg = config_from_spec("sharp@rollouts=2,search_off=20-39")
    battle.turn = 25
    assert search_mod.search(battle, 0, cfg, seed=3) is None          # inside: the base policy plays
    battle.turn = 5
    assert search_mod.search(battle, 0, cfg, seed=3) is not None      # before the window: search runs
    battle.turn = 40
    assert search_mod.search(battle, 0, cfg, seed=3) is not None      # after the window: search runs
