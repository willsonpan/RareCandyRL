"""N5: the root as a zero-sum game over the opponent's replies (battle_bot/search.py solve_row_mix, nash_top)."""
from __future__ import annotations

import pytest

from battle_bot.search import ROOT_GAMES, SearchConfig, config_from_spec, nash_top, solve_row_mix


def test_matching_pennies_mixes_evenly():
    mix = solve_row_mix([[1.0, -1.0], [-1.0, 1.0]], iters=2000)
    assert mix == pytest.approx([0.5, 0.5], abs=0.02)


def test_a_dominant_row_gets_all_the_weight():
    assert solve_row_mix([[1.0, 1.0], [0.0, 0.0]]) == [1.0, 0.0]


def test_one_column_is_the_best_row_of_that_column():
    assert solve_row_mix([[0.2], [0.5], [0.1]]) == [0.0, 1.0, 0.0]


def test_rock_paper_scissors_mixes_evenly():
    rps = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
    mix = solve_row_mix(rps, iters=3000)
    assert mix == pytest.approx([1 / 3] * 3, abs=0.03)


def test_the_solver_is_deterministic():
    m = [[0.3, -0.2], [0.1, 0.4], [-0.5, 0.0]]
    assert solve_row_mix(m) == solve_row_mix(m)


def test_nash_prefers_the_candidate_that_survives_the_worst_reply():
    # A wins against reply 0 and loses badly to reply 1; B is a steady 0.2 against both.
    worlds = [[[1.0, -1.0], [0.2, 0.2]]] * 3
    q = [0.0, 0.2]                  # A's mean (0.0 at 50/50) is below B's, so the mean agrees here: see the next test
    assert nash_top(worlds, q) == 1


def test_nash_differs_from_the_mean_when_the_mean_favours_a_fragile_row():
    # A's mean over the two replies (0.35) beats B's (0.2), but reply 1 can punish A with -0.3: the game prefers B.
    fragile = [[[1.0, -0.3], [0.2, 0.2]]] * 3
    assert nash_top(fragile, [0.35, 0.2]) == 1
    # Without the punishment A is safe (its worst reply, 0.5, beats B's 0.2): the game agrees with the mean.
    safe = [[[1.0, 0.5], [0.2, 0.2]]] * 3
    assert nash_top(safe, [0.75, 0.2]) == 0


def test_nash_with_one_reply_per_world_is_a_vote():
    # Three worlds where A is best, one where B is best (one reply each): the vote is A.
    worlds = [[[0.5], [0.1]], [[0.5], [0.1]], [[0.5], [0.1]], [[0.0], [0.9]]]
    assert nash_top(worlds, [0.4, 0.3]) == 0


def test_nash_ties_go_to_the_higher_mean_then_the_earlier_candidate():
    worlds = [[[1.0], [0.0]], [[0.0], [1.0]]]           # A is best in one world, B in the other: an even split
    assert nash_top(worlds, [0.1, 0.2]) == 1
    assert nash_top(worlds, [0.2, 0.2]) == 0


def test_the_default_config_is_not_the_game():
    assert SearchConfig().root_game == "none"
    assert ROOT_GAMES == ("none", "nash")


def test_unknown_root_game_is_rejected():
    with pytest.raises(ValueError):
        SearchConfig(root_game="qre")


def test_root_game_is_settable_from_a_spec():
    cfg = config_from_spec("sharp@reply_k=2,root_game=nash")
    assert cfg.root_game == "nash" and cfg.reply_k == 2


def test_search_with_the_game_root_returns_legal_candidates(monkeypatch):
    import sys
    import os

    pytest.importorskip("engine")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from battle_bot import search as search_mod
    from bridge.rule_sweep import RuleSweep

    class Fake:
        def distributions(self, pairs, rng, flags=None):
            out = []
            for b, s in pairs:
                acts = list(b.request(s).actions)
                out.append({acts[0]: 0.6, acts[-1]: 0.4} if len(acts) > 1 else ({acts[0]: 1.0} if acts else {}))
            return out

    monkeypatch.setattr(search_mod, "learned_model", lambda path: Fake())
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=7_799_400, max_turns=1000)
    game = config_from_spec("sharp@rollouts=3,opp_learned=fake,reply_k=2,root_game=nash")
    res = search_mod.search(battle, 0, game, seed=3)
    assert res.best in res.actions
    assert len(res.q) == len(res.actions) and all(-1.0 <= q <= 1.0 for q in res.q)
