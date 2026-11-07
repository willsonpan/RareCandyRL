"""N1: how the guessed worlds' values combine into the root's choice (battle_bot/search.py root_top)."""
from __future__ import annotations

import pytest

from battle_bot.search import ROOT_AGGS, SearchConfig, root_top

# Candidate A has the higher mean (0.5 against 0.4), but B is the best in three of the five worlds.
A = [2.0, 2.0, -0.5, -0.5, -0.5]
B = [0.4, 0.4, 0.4, 0.4, 0.4]
VALUES = [A, B]
Q = [sum(A) / 5, sum(B) / 5]


def test_mean_picks_the_higher_average():
    assert root_top(VALUES, Q, "mean") == 0


def test_vote_picks_the_candidate_best_in_the_most_worlds():
    assert root_top(VALUES, Q, "vote") == 1


def test_median_picks_the_higher_median():
    assert root_top(VALUES, Q, "median") == 1          # A's median is -0.5, B's is 0.4


def test_lcb_penalises_spread_and_z_zero_is_the_mean():
    assert root_top(VALUES, Q, "lcb", z=1.0) == 1      # A: 0.5 - 1.37 / sqrt(5) = -0.11; B: 0.4 (no spread)
    assert root_top(VALUES, Q, "lcb", z=0.0) == 0      # no penalty: the mean


def test_ties_go_to_the_earlier_candidate():
    same = [[0.3, 0.1], [0.3, 0.1]]
    q = [0.2, 0.2]
    for agg in ROOT_AGGS:
        assert root_top(same, q, agg) == 0, agg


def test_one_world_is_handled():
    single = [[1.0], [2.0]]
    q = [1.0, 2.0]
    for agg in ROOT_AGGS:
        assert root_top(single, q, agg) == 1, agg


def test_the_default_config_is_the_mean():
    cfg = SearchConfig()
    assert cfg.root_agg == "mean"
    assert cfg.root_z == 1.0


def test_unknown_aggregation_is_rejected():
    with pytest.raises(ValueError):
        SearchConfig(root_agg="max")
    with pytest.raises(ValueError):
        root_top(VALUES, Q, "max")


def test_negative_root_z_is_rejected():
    with pytest.raises(ValueError):
        SearchConfig(root_z=-1.0)


def test_root_agg_is_settable_from_a_spec():
    from battle_bot.search import config_from_spec

    cfg = config_from_spec("sharp@root_agg=vote,root_z=0.5")
    assert cfg.root_agg == "vote" and cfg.root_z == 0.5
