"""battle_bot.paired: game-by-game comparison of two search evaluations (Phase 1 gate statistics)."""

import pytest

from battle_bot.paired import compare, describe, verdict


def _result(scores, seed0=100):
    return {"per_game": [{"seed": seed0 + i // 2, "side": i % 2, "score": s} for i, s in enumerate(scores)]}


def test_identical_runs_have_zero_difference_and_a_zero_interval():
    a = _result([1, 0, 1, 1, 0.5, 0])
    cmp = compare(a, a)
    assert cmp["diff"] == 0 and cmp["ci95"] == 0 and cmp["verdict"] == "no clear difference"
    assert cmp["a_better_games"] == cmp["b_better_games"] == 0


def test_clear_gain_is_better_and_pairing_tightens_the_interval():
    base = [1, 0] * 100                                   # team luck: side 0 always wins, side 1 always loses
    better = list(base)
    for i in range(1, 200, 4):                            # ...except that A also wins a quarter of the lost games
        better[i] = 1
    cmp = compare(_result(better), _result(base))
    assert cmp["diff"] == pytest.approx(50 / 200)
    assert cmp["verdict"] == "better" and cmp["ci95"] < cmp["unpaired_ci95"]
    assert cmp["a_better_games"] == 50 and cmp["b_better_games"] == 0
    assert compare(_result(base), _result(better))["verdict"] == "worse"


def test_only_shared_games_count_and_no_overlap_gives_none():
    a, b = _result([1, 1, 1, 1]), _result([0, 0], seed0=101)          # b's games are a's second team pair
    cmp = compare(a, b)
    assert cmp["games"] == 2 and cmp["diff"] == 1.0
    assert compare(a, _result([0, 0], seed0=999)) is None
    assert "no shared games" in describe(None)


def test_verdict_thresholds():
    assert verdict(0.05, 0.04) == "better" and verdict(-0.05, 0.04) == "worse" and verdict(0.03, 0.04) == "no clear difference"
