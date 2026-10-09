"""Parallel evaluation gives the same record whatever the number of worker processes."""

import pytest

from battle_bot.eval import evaluate_parallel


@pytest.mark.slow
def test_same_result_for_any_worker_count():
    one = evaluate_parallel("greedy", "maxdamage", 4, workers=1, seed=3)
    two = evaluate_parallel("greedy", "maxdamage", 4, workers=2, seed=3)
    assert (one["wins"], one["losses"], one["draws"]) == (two["wins"], two["losses"], two["draws"])
    assert one["n"] == 4
