"""Named search budgets and the shared command-line flags."""

import argparse

import pytest

from battle_bot.search import PRESETS, SearchConfig, add_search_arguments, config_from_args, make_config


def test_presets():
    assert make_config("default") == SearchConfig()
    fast = make_config("fast")
    assert (fast.rollouts, fast.depth, fast.stop_z) == (4, 2, 0.0)
    assert make_config("fast", rollouts=8).rollouts == 8
    assert make_config("fast", rollouts=None).rollouts == 4                  # None = keep the preset's value
    assert {"fast", "default", "deep", "long"} <= set(PRESETS)
    with pytest.raises(ValueError):
        make_config("nope")


def test_flags_override_the_preset():
    p = argparse.ArgumentParser()
    add_search_arguments(p)
    c = config_from_args(p.parse_args(["--search-preset", "fast", "--depth", "3"]), value_path="judge.json")
    assert (c.rollouts, c.depth, c.value_path) == (4, 3, "judge.json")
    assert config_from_args(p.parse_args([])) == SearchConfig()              # no flags: the old default behaviour
