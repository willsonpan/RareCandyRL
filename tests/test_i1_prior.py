"""I1 (Kakuna-taught move prior): the search options prior= and prior_top=, the student policy as a prior, and the rule
that the default move stays Greedy's. The student checkpoint is a random network here: these tests check plumbing, not
strength (the learnability gate and the screen do that)."""
from __future__ import annotations

import pytest

from battle_bot.search import SearchConfig, config_from_spec

torch = pytest.importorskip("torch")
pytest.importorskip("engine")


def _battle():
    from bridge.rule_sweep import RuleSweep
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=7_799_400, max_turns=1000)
    return battle


def _checkpoint(path, battle, hidden: int = 16) -> str:
    """A random student checkpoint of the shape phase2_learn.py saves (no own history)."""
    from battle_bot.student_policy import Student, raw_state
    d_in = len(raw_state(battle, 0))
    net = Student(d_in, hidden)
    torch.save({"state_dict": net.state_dict(), "mean": [0.0] * d_in, "std": [1.0] * d_in, "d_in": d_in,
                "hidden": hidden, "own_history": 0}, str(path))
    return str(path)


def test_the_default_config_has_no_prior():
    cfg = SearchConfig()
    assert cfg.prior == "" and cfg.prior_top == 0


def test_prior_settings_come_from_a_spec():
    cfg = config_from_spec("sharp@prior=checkpoints/i1_student.pt,prior_top=2")
    assert cfg.prior == "checkpoints/i1_student.pt" and cfg.prior_top == 2


def test_prior_top_needs_a_prior_and_is_not_negative():
    with pytest.raises(ValueError, match="prior_top > 0 needs prior"):
        SearchConfig(prior_top=2)
    with pytest.raises(ValueError, match="must be >= 0"):
        SearchConfig(prior="x.pt", prior_top=-1)


def test_the_student_prior_gives_a_distribution_over_our_legal_actions(tmp_path):
    from battle_bot.student_policy import StudentPolicy
    battle = _battle()
    path = _checkpoint(tmp_path / "student.pt", battle)
    policy = StudentPolicy(path, fallback=lambda b, s: b.request(s).actions[0])
    dist = policy.option_distribution(battle, 0)
    legal = set(battle.request(0).actions)
    assert dist and set(dist) <= legal
    assert abs(sum(dist.values()) - 1.0) < 1e-6


def test_default_move_is_greedys_with_or_without_the_prior(tmp_path):
    from battle_bot import search as search_mod
    battle = _battle()
    path = _checkpoint(tmp_path / "student.pt", battle)
    plain = search_mod.search(battle, 0, config_from_spec("sharp@rollouts=3"), seed=5)
    with_prior = search_mod.search(battle, 0, config_from_spec(f"sharp@rollouts=3,prior={path}"), seed=5)
    top = search_mod.search(battle, 0, config_from_spec(f"sharp@rollouts=3,prior={path},prior_top=2"), seed=5)
    assert plain is not None and with_prior is not None and top is not None
    assert plain.default == with_prior.default == top.default


def test_the_prior_plays_our_side_in_the_rollouts(tmp_path):
    from battle_bot import search as search_mod
    battle = _battle()
    path = _checkpoint(tmp_path / "student.pt", battle)
    policy = search_mod.prior_policy(path)
    before = policy.decisions
    res = search_mod.search(battle, 0, config_from_spec(f"sharp@rollouts=2,prior={path}"), seed=7)
    assert res is not None and res.best in res.actions
    assert policy.decisions > before          # rollouts called the prior for our side


def test_without_a_prior_the_student_is_not_called(tmp_path):
    from battle_bot import search as search_mod
    battle = _battle()
    path = _checkpoint(tmp_path / "student.pt", battle)
    policy = search_mod.prior_policy(path)
    before = policy.decisions
    res = search_mod.search(battle, 0, config_from_spec("sharp@rollouts=2"), seed=7)
    assert res is not None and policy.decisions == before


def test_prior_top_adds_candidates_but_not_a_new_default(tmp_path):
    from battle_bot import search as search_mod
    battle = _battle()
    path = _checkpoint(tmp_path / "student.pt", battle)
    res = search_mod.search(battle, 0, config_from_spec(f"sharp@rollouts=2,prior={path},prior_top=3"), seed=9)
    assert res is not None and len(res.actions) >= 1
    assert all(a in set(battle.request(0).actions) for a in res.actions)


def test_prior_rollout_off_needs_prior_top_and_keeps_the_prior_out_of_rollouts(tmp_path):
    from battle_bot import search as search_mod
    with pytest.raises(ValueError, match="prior_rollout=0 needs prior_top"):
        SearchConfig(prior="x.pt", prior_rollout=False)
    battle = _battle()
    path = _checkpoint(tmp_path / "student.pt", battle)
    policy = search_mod.prior_policy(path)
    before = policy.decisions
    cfg = config_from_spec(f"sharp@rollouts=2,prior={path},prior_top=2,prior_rollout=0")
    assert cfg.prior_rollout is False and cfg.prior_top == 2
    res = search_mod.search(battle, 0, cfg, seed=11)
    assert res is not None and res.best in res.actions
    assert policy.decisions == before         # no rollout called the prior: candidates-only arm
