"""The neural judge: features, TD(lambda) targets, numpy inference, saving, use inside the search."""

import random

import numpy as np
import pytest

from engine import Battle, Dex, Rules, random_team
from battle_bot.search import SearchConfig, leaf_value
from battle_bot.value import (RICH_DIM, NeuralValue, fit_neural, load_judge, predict_array, rich_features,
                              td_lambda_targets)


def _battle(seed=3, turns=6):
    from battle_bot.search import base_action
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    r = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=r, rules=rules), random_team(dex, rng=r, rules=rules), seed=seed, rules=rules)
    b.start()
    g = random.Random(seed)
    for _ in range(turns):
        b.step({s: base_action(b, s, "greedy", g) for s in (0, 1) if b.request(s).kind not in ("wait", "end")})
    return b


def test_td_targets():
    v = np.array([0.1, 0.2, 0.3, 0.4])
    z = np.ones(4)
    one, zero = np.zeros(4, dtype=int), np.zeros(4, dtype=int)
    np.testing.assert_allclose(td_lambda_targets(v, z, one, zero, 1.0), [1, 1, 1, 1])          # Monte Carlo: the result
    np.testing.assert_allclose(td_lambda_targets(v, z, one, zero, 0.0), [0.2, 0.3, 0.4, 1.0])  # next prediction; last = result
    np.testing.assert_allclose(td_lambda_targets(v, z, one, zero, 0.5), [0.35, 0.5, 0.7, 1.0])
    # two sides of one game are separate trajectories and never mix
    v2 = np.array([0.1, -0.1, 0.2, -0.2])
    g = td_lambda_targets(v2, np.array([1.0, -1.0, 1.0, -1.0]), one, np.array([0, 1, 0, 1]), 0.0)
    np.testing.assert_allclose(g, [0.2, -0.2, 1.0, -1.0])


def test_rich_features_and_untrained_pipeline():
    b = _battle()
    x = rich_features(b, 0)
    assert x.shape == (RICH_DIM,) and np.isfinite(x).all()


def test_numpy_forward_matches_torch_and_roundtrips(tmp_path):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, RICH_DIM))
    z = np.where(x[:, 0] + 0.3 * rng.normal(size=400) > 0, 1.0, -1.0)
    m = fit_neural(x, z, np.repeat(np.arange(40), 10), hidden=(16, 8), epochs=4)
    slow = np.array([m.value(r) for r in x])
    np.testing.assert_allclose(predict_array(m, x), slow, atol=1e-5)
    assert (np.abs(slow) <= 1.0).all()
    path = tmp_path / "judge.npz"
    m.save(path)
    again = load_judge(path)
    assert isinstance(again, NeuralValue) and again.value(x[0]) == pytest.approx(m.value(x[0]))


def test_search_uses_a_neural_judge(tmp_path):
    pytest.importorskip("torch")
    from battle_bot import search as S
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, RICH_DIM))
    m = fit_neural(x, np.where(x[:, 0] > 0, 1.0, -1.0), np.repeat(np.arange(20), 10), hidden=(8,), epochs=2)
    path = tmp_path / "j.npz"
    m.save(path)
    b = _battle()
    cfg = SearchConfig(value_path=str(path), rollouts=2, depth=1)
    judge = S.judge_for(cfg)
    assert isinstance(judge, NeuralValue)
    assert -1.0 <= leaf_value(b, 0, judge) <= 1.0
    res = S.search(b, 0, cfg, seed=1)
    assert res is None or res.best is not None


@pytest.mark.slow
def test_train_value_neural_end_to_end(tmp_path):
    pytest.importorskip("torch")
    import json
    from battle_bot import train_value
    out, metrics, data = tmp_path / "v.npz", tmp_path / "m.json", tmp_path / "d.npz"
    train_value.main(["--model", "neural", "--games", "6", "--workers", "1", "--out", str(out), "--metrics-json", str(metrics),
                      "--save-data", str(data)])
    assert out.exists() and json.loads(metrics.read_text())["model"] == "neural"
    # a second round: TD(lambda) from the first judge, on the search's games plus the earlier positions
    out2 = tmp_path / "v2.npz"
    train_value.main(["--model", "neural", "--games", "2", "--workers", "1", "--source", "search", "--search-preset", "fast",
                      "--value", str(out), "--td-lambda", "0.9", "--data", str(data), "--out", str(out2)])
    assert out2.exists()
