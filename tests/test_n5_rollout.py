"""N5: the learned rollout policy (choice rules, the search option), the rollout-row logger, and the distillation."""
import os

import numpy as np
import pytest

from battle_bot import rowlog

CKPT = "checkpoints/opp_v2.pt"
pytest.importorskip("engine")
torch = pytest.importorskip("torch")


def _battle(seed: int = 7_799_400):
    from bridge.rule_sweep import RuleSweep
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=seed, max_turns=1000)
    return battle


def _checkpoint(path, battle, hidden: int = 16) -> str:
    """A random rollout-policy checkpoint of the shape n5_distill.py saves (no own history)."""
    from battle_bot.student_policy import Student, raw_state
    d_in = len(raw_state(battle, 0))
    net = Student(d_in, hidden)
    torch.save({"state_dict": net.state_dict(), "mean": [0.0] * d_in, "std": [1.0] * d_in, "d_in": d_in,
                "hidden": hidden, "own_history": 0}, str(path))
    return str(path)


def test_the_rollout_policy_names_a_legal_action_and_skips_voluntary_switches_when_cheap(tmp_path):
    from battle_bot.rollout_student import RolloutStudent
    battle = _battle()
    path = _checkpoint(tmp_path / "rollout.pt", battle)
    policy = RolloutStudent(path)
    req = battle.request(0)
    act = policy.choose(battle, 0, False, fallback=lambda: None)
    assert act in req.actions
    cheap = policy.choose(battle, 0, True, fallback=lambda: None)
    if any(a.kind == "move" for a in req.actions) and req.kind == "move":
        assert cheap is not None and cheap.kind == "move"
    else:
        assert cheap in req.actions


def test_a_search_with_the_rollout_policy_keeps_the_default_move(tmp_path):
    from battle_bot import search as search_mod
    from battle_bot.search import config_from_spec
    battle = _battle()
    path = _checkpoint(tmp_path / "rollout.pt", battle)
    plain = search_mod.search(battle, 0, config_from_spec("sharp@rollouts=3"), seed=5)
    with_policy = search_mod.search(battle, 0, config_from_spec(f"sharp@rollouts=3,rollout_policy={path}"), seed=5)
    assert plain is not None and with_policy is not None
    assert plain.default == with_policy.default              # the rollout policy changes the rollouts, not Greedy's move


@pytest.mark.skipif(not os.path.exists(CKPT), reason="needs checkpoints/opp_v2.pt")
def test_a_searched_decision_logs_both_sides_with_the_opponent_models_targets(tmp_path):
    from battle_bot.adaptive import AdaptiveBot, parse_spec
    from battle_bot.student_policy import option_actions
    battle = _battle()
    bot = AdaptiveBot(*parse_spec(f"adaptive@model={CKPT}:sharp@rollouts=2"), seed=3)
    bot.n5_dir = str(tmp_path)
    bot(battle, 0, 0)
    rows = list(rowlog.read_dir(str(tmp_path), "n5"))
    assert rows, "a searched decision must log at least one side"
    for row in rows:
        target = np.asarray(row["target"])
        assert target.shape == (9,) and abs(target.sum() - 1.0) < 1e-5
        assert set(np.flatnonzero(target > 0)) <= set(row["legal"])
        assert row["raw"].dtype == np.float32
    sides = {row["side"] for row in rows}
    assert sides <= {0, 1}
    assert sorted(option_actions(battle, 0)) == sorted(next(r["legal"] for r in rows if r["side"] == 0))


def test_the_distillation_learns_a_soft_target_from_one_feature(tmp_path):
    from battle_bot.n5_distill import load_rows, run
    rng = np.random.default_rng(0)
    d = 40
    path = rowlog.shard_path(str(tmp_path), "n5")
    for g in range(30):
        for t in range(40):
            raw = rng.normal(size=d).astype(np.float32)
            legal = sorted({0, 1} | set(rng.choice(9, size=3, replace=False).tolist()))
            target = np.zeros(9, dtype=np.float32)
            p0 = 0.9 if raw[0] > 0 else 0.1
            target[0], target[1] = p0, 1 - p0
            target[[k for k in range(9) if k not in (0, 1)]] = 0.0
            rowlog.write_row(path, {"v": 1, "game": f"g{g}", "turn": t, "side": 0, "raw": raw, "legal": legal,
                                    "target": target})
    data = load_rows(str(tmp_path))
    _, fields, rep = run(data, epochs=15, lr=3e-3, batch=128, weight_decay=0.0, patience=8, seed=1, hidden=64)
    assert rep["val_top1_student"] > 0.85
    assert rep["val_kl_student"] < rep["val_kl_uniform_over_legal"]
    assert fields["d_in"] == d
