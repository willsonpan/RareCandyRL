"""Mirrored head-to-head (battle_bot/h2h.py)."""
from battle_bot.h2h import _pair_job, describe, play_game, summarize


def test_games_finish_with_valid_scores():
    for seed in range(5):
        g = play_game("gen3_ou", 1.0, 200 + seed, ("greedy", "greedy"))
        assert g["ended"] and g["score0"] in (0.0, 0.5, 1.0) and 0 < g["steps"] < 1000


def test_identical_bots_mirror_exactly():
    # bot seeds follow the seat, so swapping two identical bots replays the same game
    for seed in range(4):
        r = _pair_job(("gen3_ou", 1.0, 100 + seed, "greedy", "greedy", False))
        assert r["a_seat0"] + r["a_seat1"] == 1.0, r


def test_identical_search_bots_mirror_exactly():
    r = _pair_job(("gen3_ou", 1.0, 300, "search:fast", "search:fast", False))
    assert r["a_seat0"] + r["a_seat1"] == 1.0, r


def test_search_bot_runs_against_greedy():
    r = _pair_job(("gen3_ou", 1.0, 301, "search:fast", "greedy", False))
    assert r["a_seat0"] in (0.0, 0.5, 1.0) and r["a_seat1"] in (0.0, 0.5, 1.0) and r["unfinished"] == 0


def test_summarize_and_describe():
    rows = [(1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (1.0, 0.5)]
    pairs = [{"seed": i, "a_seat0": x, "a_seat1": y, "steps": [10, 12], "unfinished": 0, "seconds": 0.0}
             for i, (x, y) in enumerate(rows)]
    s = summarize(pairs)
    assert s["pairs"] == 4 and s["games"] == 8
    assert abs(s["score"] - (1.0 + 0.5 + 0.0 + 0.75) / 4) < 1e-12
    assert s["both_a"] == 1 and s["both_b"] == 1 and s["steps_per_game"] == 11
    assert "mirrored pairs" in describe("A", "B", s)