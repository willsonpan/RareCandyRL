"""battle_bot.value / train_value: the learned position value used by the search (RL part). No PyTorch needed."""

import random

import numpy as np

from engine import Battle, Dex, Rules, random_team

from battle_bot.search import SearchConfig, leaf_value, search
from battle_bot.train_value import play_game
from battle_bot.value import FEATURES, ValueModel, fit_value, log_loss, position_features


def _battle(seed=1):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed, rules=rules)
    b.start()
    return b


def test_features_flip_sign_with_the_point_of_view():
    b = _battle()
    b.sides[1].team[2].hp = 0
    b.sides[0].active.boosts["atk"] = 2
    f0, f1 = position_features(b, 0), position_features(b, 1)
    assert f0.shape == (len(FEATURES),) and np.isfinite(f0).all()
    assert np.allclose(f0, -f1) and f0[0] > 0                              # we have more HP left


def test_fit_learns_the_sign_and_the_model_is_antisymmetric(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, len(FEATURES)))
    z = np.where(x[:, 0] * 2 + x[:, 5] + rng.normal(size=4000) > 0, 1.0, -1.0)
    m = fit_value(x, z)
    assert m.weights[0] > 0 and m.weights[5] > 0
    assert abs(m.value(x[0]) + m.value(-x[0])) < 1e-12                    # value(us) = -value(them)
    ll, acc = log_loss(m, x, z)
    assert acc > 0.75 and ll < 0.6
    m.save(tmp_path / "v.json")
    assert np.allclose(ValueModel.load(tmp_path / "v.json").weights, m.weights)


def test_soft_targets_reproduce_hard_results_and_move_the_fit():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, len(FEATURES)))
    z = np.where(x[:, 0] + rng.normal(size=3000) > 0, 1.0, -1.0)
    hard = fit_value(x, z)
    assert np.allclose(fit_value(x, z, target=z).weights, hard.weights)   # TD(1) targets are the results
    shrunk = fit_value(x, z, target=0.5 * z)                                # less confident targets: smaller weights
    assert 0 < shrunk.weights[0] < hard.weights[0]


def test_search_scores_rollout_ends_with_the_learned_value(tmp_path):
    m = ValueModel(np.ones(len(FEATURES)), np.ones(len(FEATURES)))
    path = tmp_path / "v.json"
    m.save(path)
    b = _battle(3)
    assert leaf_value(b, 0, m) == m(b, 0) and -1.0 <= m(b, 0) <= 1.0
    res = search(b, 0, SearchConfig(rollouts=2, depth=1, candidates=2, value_path=str(path)), seed=1)
    assert res is not None and all(-1.0 <= q <= 1.0 for q in res.q)


def test_train_value_game_records_every_decision_with_its_result():
    x, z, side, winner = play_game((5, "greedy", {}, "gen3_ou"))
    assert x.shape[1] == len(FEATURES) and len(z) == len(x) == len(side) > 10
    assert set(np.unique(side)) == {0, 1}                              # both sides' decisions, tagged (TD learning needs them)
    assert set(np.unique(z)) <= {-1.0, 0.0, 1.0} and (winner is None) == (z == 0).all()
