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

def test_pilot_games_draw_strong_pilots_and_record_them(tmp_path):
    from battle_bot.team_data import PILOT_KEYS, _shard, load, play_game_pilots
    fast = {"greedy_r1800": 1.0, "maxdamage": 1.0}
    teams, rules, y, steps, specs = play_game_pilots(7_696_501, 0.5, "gen3_ou", max_steps=300, mix=fast)
    assert specs and all(s in fast for s in specs)
    assert len(teams) == 2 and y in (0.0, 0.5, 1.0)
    k, info = _shard((0, 7_696_600, 3, 0.5, "gen3_ou", str(tmp_path), 300, fast))
    assert info["games"] == 3 and info["errors"] == 0
    data = load([tmp_path])
    assert {"pilot_a", "pilot_b"} <= set(data)
    assert data["pilot_a"].shape == (3,)
    assert set(data["pilot_a"].tolist()) <= set(range(len(PILOT_KEYS))) | {-1}


def test_load_mixes_greedy_and_pilot_shards(tmp_path):
    """v1 shards (no pilot keys) and v2 shards (pilot keys) load together; the Greedy games get pilot -1."""
    from battle_bot.team_data import _shard, load
    v1, v2 = tmp_path / "v1", tmp_path / "v2"
    _shard((0, 7_696_700, 2, 0.5, "gen3_ou", str(v1), 300, None))
    _shard((0, 7_696_800, 3, 0.5, "gen3_ou", str(v2), 300, {"greedy_r1800": 1.0, "maxdamage": 1.0}))
    data = load([v1, v2])
    assert data["y"].shape == (5,)
    assert data["pilot_a"][:2].tolist() == [-1, -1] and data["pilot_b"][:2].tolist() == [-1, -1]
    assert (data["pilot_a"][2:] >= 0).all()
