"""Team model: encoding, team games, antisymmetry, and legal selected teams."""

import random

import numpy as np
import pytest

from battle_bot.infer_data import natures, rules_vector, sizes, vocabs
from battle_bot.team_data import N_MEMBERS, encode_team, play_game
from engine import Dex, Rules, random_team, validate_team


def _tiny(rules):
    torch = pytest.importorskip("torch")
    from battle_bot.team_net import TeamNet
    sz = sizes()
    torch.manual_seed(0)
    net = TeamNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(natures()),
                  len(rules_vector(rules)), emb=8, hidden=16).eval()
    with torch.no_grad():
        net.skew.normal_(0, 0.1)                          # nonzero, so the test covers the skew term
    return net


def test_encode_team_shapes():
    dex, rules = Dex.load(), Rules(preset="gen3_ou")
    team = random_team(dex, seed=1, rules=rules)
    enc = encode_team(team, vocabs(), natures())
    assert enc["species"].shape == (N_MEMBERS,) and enc["moves"].shape == (N_MEMBERS, 4)
    assert enc["mask"].sum() == len(team) and (enc["species"][:len(team)] > 0).all()


def test_play_game_returns_a_result():
    teams, rules, y, steps = play_game(7_696_500, 0.5, "gen3_ou", max_steps=300)
    assert len(teams) == 2 and all(teams) and y in (0.0, 0.5, 1.0) and steps > 0


def test_team_net_is_antisymmetric():
    pytest.importorskip("torch")
    from battle_bot.team_select import win_matrix
    dex, rules = Dex.load(), Rules(preset="gen3_ou")
    teams = [random_team(dex, seed=s, rules=rules) for s in range(5)]
    p = win_matrix(_tiny(rules), teams, teams, rules_vector(rules))
    assert np.allclose(p + p.T, 1.0, atol=1e-5) and np.allclose(np.diag(p), 0.5, atol=1e-5)


def test_select_team_returns_a_legal_team():
    pytest.importorskip("torch")
    from battle_bot.team_select import select_team
    dex, rules = Dex.load(), Rules(preset="gen3_ou")
    team, info = select_team(dex, rules, _tiny(rules), random.Random(0), n_candidates=8, n_opponents=4,
                             rounds=2, per_round=4, n_check=4)
    validate_team(dex, team, rules)
    assert len(team) == rules["team_size"] and 0.0 <= info["predicted"] <= 1.0