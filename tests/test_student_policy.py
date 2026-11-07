"""The Phase 2 student as a player (battle_bot/student_policy.py) on real engine battles."""
from __future__ import annotations

import random

import numpy as np
import pytest

pytest.importorskip("engine")
torch = pytest.importorskip("torch")

from battle_bot.h2h import make_bot                                  # noqa: E402
from battle_bot.state_features import encode_state                   # noqa: E402
from battle_bot.student_policy import Student, StudentPolicy, option_actions  # noqa: E402
from bridge.rule_sweep import RuleSweep                              # noqa: E402


def _battle(seed: int):
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=seed, max_turns=1000)
    return battle


def _random_checkpoint(path, battle, hidden: int = 8, history: int = 0):
    d_in = sum(int(np.asarray(a).size) for a in encode_state(battle, 0)) + 9 * history
    net = Student(d_in, hidden)
    torch.save({"state_dict": net.state_dict(), "mean": np.zeros(d_in), "std": np.ones(d_in),
                "d_in": d_in, "hidden": hidden, "own_history": history}, path)
    return str(path)


def _play(battle, decide, max_steps: int = 300) -> int:
    """Plays one game; decide(battle, side) must return a legal action. Returns the number of steps."""
    step = 0
    while not battle.ended and step < max_steps:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind in ("wait", "end") or not req.actions:
                continue
            action = decide(battle, side)
            assert action in req.actions, (side, action, req.actions)
            choices[side] = action
        battle.step(choices)
        step += 1
    return step


def test_options_cover_every_legal_move_and_switch():
    """Every legal engine move and switch has exactly one option, and no two options share an action."""
    battle = _battle(7_799_400)
    rng = random.Random(3)
    checked = 0

    def decide(battle, side):
        nonlocal checked
        req = battle.request(side)
        options = option_actions(battle, side)
        if req.kind == "move" and not any(a.kind == "move" and a.index == -1 for a in req.actions):
            legal_moves = {a for a in req.actions if a.kind == "move"}
            mapped_moves = {a for a in options.values() if a.kind == "move"}
            assert mapped_moves == legal_moves
            checked += 1
        legal_switches = {a for a in req.actions if a.kind == "switch"}
        assert {a for a in options.values() if a.kind == "switch"} == legal_switches
        assert len(set(options.values())) == len(options)
        return rng.choice(list(req.actions))

    _play(battle, decide)
    assert checked > 20


def test_student_policy_plays_legal_choices_for_a_whole_game(tmp_path):
    battle = _battle(7_799_401)
    path = _random_checkpoint(tmp_path / "student.pt", battle)
    rng = random.Random(5)
    policy = StudentPolicy(path, fallback=lambda b, s: rng.choice(list(b.request(s).actions)))
    _play(battle, lambda b, s: policy(b, s))
    assert policy.decisions > 20


def test_own_history_layout_matches_the_policy():
    """The training-side history (scripts/phase2_learn.py) and the player's history use the same layout."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from phase2_learn import own_history
    from battle_bot.student_policy import history_vector
    S = np.array([3, 5, 1])
    G = np.array(["g", "g", "g"])
    T = np.array([1, 2, 3])
    H = own_history(S, G, T, 2)
    assert np.array_equal(H[0], history_vector([], 2))
    assert np.array_equal(H[1], history_vector([3], 2))
    assert np.array_equal(H[2], history_vector([3, 5], 2))


def test_student_with_own_history_plays_legal_choices(tmp_path):
    battle = _battle(7_799_403)
    path = _random_checkpoint(tmp_path / "history.pt", battle, history=3)
    rng = random.Random(9)
    policy = StudentPolicy(path, fallback=lambda b, s: rng.choice(list(b.request(s).actions)))
    _play(battle, lambda b, s: policy(b, s))
    assert policy.decisions > 20
    assert len(policy.recent) <= 3


def test_opponent_model_samples_legal_actions(tmp_path):
    """search's opp_model: the modelled opponent draws from the student's distribution, always legally."""
    from battle_bot.search import SearchConfig, opponent_action
    battle = _battle(7_799_404)
    cfg = SearchConfig(opp_model=_random_checkpoint(tmp_path / "opp.pt", battle))
    rng = random.Random(4)
    draws = []

    def decide(b, s):
        req = b.request(s)
        a = opponent_action(b, s, cfg, random.Random(len(draws)))
        assert a in req.actions
        draws.append(a)
        return rng.choice(list(req.actions))

    _play(battle, decide)
    assert len(draws) > 20


def test_opponent_model_distribution_sums_to_one(tmp_path):
    battle = _battle(7_799_405)
    policy = StudentPolicy(_random_checkpoint(tmp_path / "dist.pt", battle), fallback=None)
    for side in (0, 1):
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            continue
        dist = policy.option_distribution(battle, side)
        assert set(dist) <= set(req.actions)
        assert abs(sum(dist.values()) - 1.0) < 1e-6


def test_student_spec_builds_through_make_bot(tmp_path):
    battle = _battle(7_799_402)
    path = _random_checkpoint(tmp_path / "student.pt", battle)
    bot = make_bot(f"student:{path}", battle.dex, battle.rules, 7)
    for side in (0, 1):
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            continue
        assert bot(battle, side, 0) in req.actions
