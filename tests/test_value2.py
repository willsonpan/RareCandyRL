"""Phase 2 slice 1 (battle_bot/value2.py): game-level split, features, metrics, and that the network learns a real signal."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from battle_bot.value2 import (FEATURE_SETS, features, game_ids, gain_ci, log_loss, metrics, run,   # noqa: E402
                               split_games)


def toy(n_games=60, per_game=30, seed=0):
    """Joined-L7-shaped arrays where the outcome depends on one glob feature (plus noise): learnable."""
    rng = np.random.default_rng(seed)
    rows = n_games * per_game
    k = np.array(["p2v2"] * rows)
    pair = np.repeat(np.arange(n_games), per_game)
    swap = np.zeros(rows, dtype=np.int8)
    glob = rng.normal(size=(rows, 8)).astype(np.float32)
    game_sign = np.repeat(rng.choice([-1.0, 1.0], n_games), per_game)   # the game's outcome, visible in its states
    glob[:, 0] = game_sign + 0.3 * rng.normal(size=rows)
    outcome = (game_sign > 0).astype(np.float32)
    return {"k": k, "pair": pair, "swap": swap, "glob": glob, "outcome": outcome,
            "belief": rng.random((rows, 3)).astype(np.float32),
            "num": rng.normal(size=(rows, 12, 5)).astype(np.float32)}


def test_split_keeps_whole_games_together():
    d = toy()
    gids = game_ids(d)
    tr, va = split_games(gids, 0.25, seed=1)
    assert tr.sum() + va.sum() == len(gids)
    assert not set(gids[tr]) & set(gids[va])
    assert len(set(gids[va])) == round(0.25 * len(set(gids)))


def test_split_is_deterministic_for_a_seed():
    gids = game_ids(toy())
    a = split_games(gids, 0.2, seed=3)[1]
    b = split_games(gids, 0.2, seed=3)[1]
    c = split_games(gids, 0.2, seed=4)[1]
    assert (a == b).all()
    assert not (a == c).all()


def test_features_flatten_and_concatenate_in_order():
    d = toy(n_games=2, per_game=3)
    x = features(d, FEATURE_SETS["glob,belief,num"])
    assert x.shape == (6, 8 + 3 + 12 * 5)
    assert np.allclose(x[:, :8], d["glob"])
    assert np.allclose(x[:, 8:11], d["belief"])


def test_features_reject_non_finite_values():
    d = toy(n_games=2, per_game=2)
    d["glob"][0, 0] = np.nan
    with pytest.raises(ValueError):
        features(d, ("glob",))


def test_log_loss_and_metrics_on_known_values():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert np.allclose(log_loss(np.full(4, 0.5), y), np.log(2))
    m = metrics(np.array([0.999, 0.001, 0.999, 0.001]), y)
    assert m["logloss"] < 0.01 and m["brier"] < 0.01 and m["ece"] < 0.01 and m["n"] == 4


def test_gain_ci_clusters_by_game():
    gids = np.array(["a", "a", "b", "b"])
    base = np.array([0.7, 0.7, 0.7, 0.7])
    model = np.array([0.5, 0.5, 0.9, 0.9])          # game a gains 0.2, game b loses 0.2
    g = gain_ci(model, base, gids)
    assert g["games"] == 2 and abs(g["gain"]) < 1e-9
    assert g["ci95"] > 0


def test_network_learns_a_real_signal_and_beats_the_baseline():
    d = toy(n_games=80, per_game=30, seed=2)
    res = run(d, FEATURE_SETS["glob,belief"], val_frac=0.25, seed=0, max_epochs=15, patience=4)
    rep = res["report"]
    assert rep["val_games"] == 20 and rep["train_games"] == 60
    assert rep["model"]["logloss"] < rep["baseline"]["logloss"]
    assert rep["gain_over_baseline"]["gain"] > 0
    assert rep["epochs"] <= 15


def test_run_reports_a_split_with_no_game_overlap():
    d = toy(n_games=40, per_game=10, seed=5)
    rep = run(d, FEATURE_SETS["glob"], val_frac=0.2, seed=0, max_epochs=3)["report"]
    assert rep["train_games"] + rep["val_games"] == 40
    assert rep["train_rows"] + rep["val_rows"] == 400
