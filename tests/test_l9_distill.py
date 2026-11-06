"""L9: the teacher value, the calibration, the distillation run and the chunk join, on small synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from battle_bot.l9_distill import fit_calibration, run, teacher_value  # noqa: E402
from battle_bot.state_features import ACTIVE_COL, GLOB_DIM, MAX_MOVES, MON_DIM, PRESENT_COL  # noqa: E402
from battle_bot.vq_net import VQNet  # noqa: E402
from l9_join import build_arrays  # noqa: E402


def test_teacher_value_is_expectation_over_legal_actions():
    q = np.array([[1.0, 3.0, 100.0]])
    safe = np.array([[0.25, 0.75, 0.5]])
    valid = np.array([[True, True, False]])          # the third action is illegal, so its mass is ignored
    v, keep = teacher_value(q, safe, valid)
    assert keep.all()
    assert v[0] == pytest.approx((0.25 * 1.0 + 0.75 * 3.0) / 1.0)


def test_teacher_value_drops_rows_without_legal_mass():
    q = np.zeros((1, 3))
    v, keep = teacher_value(q, np.zeros((1, 3)), np.array([[True, True, True]]))
    assert not keep[0]


def test_fit_calibration_recovers_the_scale_and_bias():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2.0 * x - 0.5)))).astype(float)
    a, b = fit_calibration(x, y)
    assert a == pytest.approx(2.0, abs=0.25)
    assert b == pytest.approx(-0.5, abs=0.15)


def _synthetic(n_games=12, per_game=30, seed=0):
    rng = np.random.default_rng(seed)
    n = n_games * per_game
    game = np.repeat(np.array([f"g{i}" for i in range(n_games)]), per_game)
    won = np.repeat(rng.integers(0, 2, n_games), per_game).astype(np.float32)
    q = rng.normal(size=(n, 13)).astype(np.float32) * 50.0
    safe = rng.random((n, 13)).astype(np.float32)
    valid = np.ones((n, 13), dtype=bool)
    num = rng.normal(size=(n, 12, MON_DIM)).astype(np.float32)
    num[..., PRESENT_COL] = 1.0                        # every Pokemon present, one active per side (as the encoder writes)
    num[..., ACTIVE_COL] = 0.0
    num[:, 0, ACTIVE_COL] = 1.0
    num[:, 6, ACTIVE_COL] = 1.0
    return {
        "num": num,
        "ids": rng.integers(0, 3, size=(n, 12, 3 + MAX_MOVES)).astype(np.int32),
        "glob": rng.normal(size=(n, GLOB_DIM)).astype(np.float32),
        "q": q, "safe": safe, "valid": valid, "won": won, "game": game,
        "turn": np.arange(n, dtype=np.int32), "chosen": np.zeros(n, dtype=np.int32),
    }


def test_distill_run_produces_a_loadable_student(tmp_path):
    init = tmp_path / "init.pt"
    VQNet().save(str(init))
    data = _synthetic()
    student, rep = run(data, init_path=str(init), epochs=2, lr=1e-3, batch=64, part="all", patience=2)
    assert rep["games"] == 12
    assert rep["calibration"]["train_games"] > 0
    assert rep["validation_vs_outcome"]["student_gain_over_v2_init"]["games"] > 0
    out = tmp_path / "student.pt"
    student.save(str(out))
    VQNet.load(str(out))                             # the checkpoint is a VQNet checkpoint the search can load


def test_games_are_unique_across_chunks_even_with_repeated_battle_tags(tmp_path):
    from battle_bot.l9_distill import load_chunks
    tags = np.array(["battle-gen3ou-1", "battle-gen3ou-2"] * 5)     # the same tags in each chunk
    for c in range(3):
        d = _synthetic(n_games=2, per_game=5, seed=c)
        d["game"] = np.repeat(tags, 1)[:10]
        np.savez_compressed(tmp_path / f"joined{c}.npz", **{k: d[k] for k in
                            ("num", "ids", "glob", "q", "safe", "valid", "won", "game", "turn", "chosen")})
    data, files = load_chunks(str(tmp_path / "joined*.npz"))
    assert len(files) == 3
    assert len(set(data["game"].tolist())) == 6                   # 3 chunks x 2 games, not 2


def test_build_arrays_keeps_matched_decisions_with_features_and_results():
    feats = [np.zeros((12, MON_DIM)).tolist(), np.zeros((12, 3 + MAX_MOVES), dtype=int).tolist(),
             np.zeros(GLOB_DIM).tolist()]
    good = {"client": {"critic": [0.0] * 13, "safe": [1 / 13] * 13, "valid": [0, 1], "chosen": 0, "won": 1,
                       "turn": 3, "tag": "battle-x-1"},
            "facade": {"features": feats}, "match": True}
    no_result = {"client": {**good["client"], "won": None}, "facade": {"features": feats}, "match": True}
    no_features = {"client": good["client"], "facade": {"features": None}, "match": True}
    mismatch = {"client": good["client"], "facade": {"features": feats}, "match": False}
    arrays, counts = build_arrays([good, no_result, no_features, mismatch])
    assert counts["kept"] == 1
    assert counts["no_result"] == 1 and counts["no_features"] == 1 and counts["mismatch"] == 1
    assert arrays["num"].shape == (1, 12, MON_DIM)
    assert arrays["valid"][0, :2].all() and not arrays["valid"][0, 2:].any()
    assert arrays["game"][0] == "battle-x-1"
