"""RL stage, TD option: on-policy targets (result / n-step / lambda-return) and the cross-fitted recalibration."""

import numpy as np
import pytest

from battle_bot import train_vq


def _rows(seed: int = 0):
    """Two games (keys 7: steps 0-4, won; 8: steps 0-2, lost), rows shuffled, with known value logits."""
    game = np.array([7] * 5 + [8] * 3)
    step = np.array([0, 1, 2, 3, 4, 0, 1, 2])
    z = np.array([1] * 5 + [-1] * 3, dtype=np.int8)
    logit = np.linspace(-1.0, 1.0, 8)
    perm = np.random.default_rng(seed).permutation(8)
    d = {"game": game[perm], "step": step[perm], "z": z[perm]}
    return d, logit[perm], perm


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def test_result_targets():
    d, logit, _ = _rows()
    assert np.allclose(train_vq.onp_targets(d, logit, "result"), (d["z"] + 1) / 2)


def test_n_step_targets_bootstrap_inside_the_game_and_fall_back_to_the_result():
    d, logit, perm = _rows()
    t = train_vq.onp_targets(d, logit, "td", n=2)
    base_logit = np.linspace(-1.0, 1.0, 8)                  # unshuffled: index = row of (game, step) above
    expect = np.array([_sig(base_logit[2]), _sig(base_logit[3]), _sig(base_logit[4]), 1.0, 1.0,
                       _sig(base_logit[7]), 0.0, 0.0])
    assert np.allclose(t, expect[perm], atol=1e-6)


def test_lambda_return_limits():
    d, logit, _ = _rows()
    assert np.allclose(train_vq.onp_targets(d, logit, "lambda", lam=1.0), (d["z"] + 1) / 2)
    assert np.allclose(train_vq.onp_targets(d, logit, "lambda", lam=0.0), train_vq.onp_targets(d, logit, "td", n=1))
    mid = train_vq.onp_targets(d, logit, "lambda", lam=0.5)
    assert np.all((mid >= 0) & (mid <= 1))


def test_bad_target_settings():
    d, logit, _ = _rows()
    with pytest.raises(ValueError):
        train_vq.onp_targets(d, logit, "td", n=0)
    with pytest.raises(ValueError):
        train_vq.onp_targets(d, logit, "lambda", lam=1.5)
    with pytest.raises(ValueError):
        train_vq.onp_targets(d, logit, "nonsense")


def test_fit_ab_recovers_a_known_calibration():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200_000)
    z = np.where(rng.random(len(x)) < _sig(2.0 * x - 0.5), 1, -1)
    a, b = train_vq.fit_ab(x, z)
    assert abs(a - 2.0) < 0.05 and abs(b + 0.5) < 0.05


def test_recalibrated_loss_ignores_rescaling_and_shifting():
    rng = np.random.default_rng(2)
    x = rng.normal(size=4000)
    z = np.where(rng.random(len(x)) < _sig(1.5 * x), 1, -1)
    game = np.arange(len(x)) // 10
    base = np.nanmean(train_vq.recal_row_losses(x, z, game))
    moved = np.nanmean(train_vq.recal_row_losses(3.0 * x - 1.2, z, game))
    assert abs(base - moved) < 1e-6
    assert np.nanmean(train_vq.recal_row_losses(rng.normal(size=len(x)), z, game)) > base   # noise ranks worse


def test_td_options_parse():
    a = train_vq.parse_args(["--data", "d", "--init", "c.pt", "--onpolicy", "o", "--onp-target", "lambda",
                             "--td-lambda", "0.5", "--td-refresh", "--select", "onp_recal", "--out", "x.pt"])
    assert (a.onp_target, a.td_lambda, a.td_refresh, a.select, a.td_n) == ("lambda", 0.5, True, "onp_recal", 4)