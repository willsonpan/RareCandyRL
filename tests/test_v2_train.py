"""Phase 2 V2 (battle_bot/v2_train.py): the network learns game outcomes, keeps the value convention, and saves in the
format the search loads (VQNet checkpoints)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from battle_bot.state_features import GLOB_DIM, MON_DIM, N_IDS  # noqa: E402
from battle_bot.v2_train import run, train  # noqa: E402
from battle_bot.vq_net import VQNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def small_net(seed: int = 0) -> VQNet:
    torch.manual_seed(seed)
    return VQNet(emb=4, mon_dim=8, hidden=16, dropout=0.0)


def toy(n_games: int = 60, per_game: int = 20, seed: int = 0) -> dict:
    """L7-shaped arrays: the game's outcome is visible in glob[:, 0] (with noise), so the signal is learnable."""
    rng = np.random.default_rng(seed)
    rows = n_games * per_game
    sign = np.repeat(rng.choice([-1.0, 1.0], n_games), per_game)
    glob = rng.normal(scale=0.2, size=(rows, GLOB_DIM)).astype(np.float32)
    glob[:, 0] = sign + 0.3 * rng.normal(size=rows)
    return {"k": np.array(["kall"] * rows), "pair": np.repeat(np.arange(n_games), per_game),
            "swap": np.zeros(rows, dtype=np.int8), "outcome": (sign > 0).astype(np.float32),
            "glob": glob, "num": rng.normal(scale=0.1, size=(rows, 12, MON_DIM)).astype(np.float16),
            "ids": np.zeros((rows, 12, N_IDS), dtype=np.int32)}


def test_logit_is_the_search_value_convention():
    # VQEvaluator reports tanh(logit / 2); that equals 2 * sigmoid(logit) - 1, the win probability in [-1, 1].
    x = torch.linspace(-4, 4, 9)
    assert torch.allclose(torch.tanh(x / 2), 2 * torch.sigmoid(x) - 1, atol=1e-6)


def test_checkpoint_loads_as_a_vq_network(tmp_path):
    net = small_net()
    path = tmp_path / "v2.pt"
    net.save(str(path), meta={"report": {"x": 1.0}})
    back = VQNet.load(str(path))
    data = toy(4, 3)
    a = np.arange(len(data["outcome"]))
    from battle_bot.v2_train import logits
    assert np.allclose(logits(net, data, a), logits(back, data, a), atol=1e-6)


def test_training_learns_the_outcome_on_held_out_games():
    data = toy(n_games=80, per_game=20, seed=1)
    net, rep = run(data, test=None, init_path=_init_checkpoint(tmp=None), val_frac=0.25, seed=0, epochs=6, lr=3e-3,
                   batch=64, patience=6)
    val = rep["validation"]
    assert val["v2"]["logloss"] < val["constant_rate_logloss"]
    assert val["v2_gain_over_v100k"]["gain"] > 0
    assert rep["best_val_logloss"] <= rep["val_logloss"][0]


def test_head_only_training_leaves_the_encoder_alone():
    data = toy(n_games=30, per_game=10, seed=2)
    net = small_net(seed=3)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    tr = np.arange(0, 200)
    va = np.arange(200, 300)
    train(net, data, tr, va, epochs=2, lr=1e-3, batch=32, part="head", seed=0, patience=5)
    for name in ("species.weight", "ability.weight", "mon.0.weight", "move.weight"):
        assert torch.equal(before[name], net.state_dict()[name]), name
    assert not torch.equal(before["v_head.weight"], net.state_dict()["v_head.weight"])


def test_calibration_folds_scale_and_bias_into_the_head():
    from battle_bot.v2_train import calibrate_head, logits
    data = toy(n_games=40, per_game=10, seed=4)
    net = small_net(seed=7)
    tr = np.arange(len(data["outcome"]))
    z_before = logits(net, data, tr)
    info = calibrate_head(net, data, tr)
    assert info["train_logloss_after"] <= info["train_logloss_before"] + 1e-9
    assert np.allclose(logits(net, data, tr), info["scale"] * z_before + info["bias"], atol=1e-4)


def test_unknown_train_part_is_rejected():
    from battle_bot.v2_train import train_part_params
    with pytest.raises(ValueError):
        train_part_params(small_net(), "trunk-only")


def test_the_real_v100k_checkpoint_loads_and_scores_inputs():
    path = ROOT / "checkpoints" / "vq100k.pt"
    if not path.exists():
        pytest.skip("checkpoints/vq100k.pt not present")
    net = VQNet.load(str(path))
    data = toy(2, 3)
    from battle_bot.v2_train import logits
    out = logits(net, data, np.arange(len(data["outcome"])))
    assert out.shape == (6,) and np.isfinite(out).all()


def _init_checkpoint(tmp):
    """A small untrained network saved to a temp file, used as the starting point in the tests."""
    import tempfile
    path = Path(tempfile.mkdtemp()) / "init.pt"
    small_net(seed=5).save(str(path))
    return str(path)
