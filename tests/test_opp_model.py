"""Step 4 opponent model (battle_bot/opp_model.py): history encoding, hints, the network, training and the predictor."""
from __future__ import annotations

import random

import numpy as np
import pytest

pytest.importorskip("engine")
torch = pytest.importorskip("torch")

from battle_bot.h2h import make_bot                                         # noqa: E402
from battle_bot.opp_model import (HIST, OpponentModel, encode_hist, hint_array, load_dataset,  # noqa: E402
                                  new_net, save_model, source_group, train_model)
from battle_bot.state_features import GLOB_DIM, MON_DIM, N_IDS, N_SLOTS, vocab  # noqa: E402
from bridge.rule_sweep import RuleSweep                                     # noqa: E402


def _battle(p: int = 0):
    battle, _ = RuleSweep("0", 8_500_000).build(p, 0, battle_seed=8_599_000 + p, max_turns=1000)
    return battle


def test_history_encoding():
    move = sorted(vocab()["moves"])[0]
    species = sorted(vocab()["species"])[0]
    h = encode_hist([(0, "move", move, 3), (1, "switch", species, 4)], turn=5)
    assert h.shape == (HIST, 3) and (h[:-2] == 0).all()
    assert h[-2, 0] == 1 and h[-2, 1] > 0 and h[-2, 2] == 3        # own move, 2 turns ago
    assert h[-1, 0] == 4 and h[-1, 1] > 0 and h[-1, 2] == 2        # their switch, 1 turn ago
    assert encode_hist([(0, "move", "notamove", 4)], turn=5)[-1, 1] == 0   # unknown id -> 0


def test_hint_array():
    h = hint_array(np.array([0, -1, 7]), np.array([2, 3, -1]))
    assert h.shape == (3, N_SLOTS, 2)
    assert h[0, 0, 0] == 1 and h[0, 2, 1] == 1 and h[1, 3, 1] == 1 and h[2, 7, 0] == 1
    assert h.sum() == 4                                             # -1 (no choice) adds nothing


def test_source_groups():
    expect = {"kakuna": "kakuna", "style3": "styles", "heldout_style1001": "heldout_styles", "eps25": "heuristics",
              "greedy_r1500": "heuristics", "heldout_mediumil": "heldout_mediumil", "smallrl": "smallrl"}
    for source, group in expect.items():
        assert source_group(source) == group


@pytest.mark.parametrize("hints", [True, False])
def test_network_respects_the_mask(hints):
    net = new_net(d=32, e=8, dropout=0.2, hints=hints)
    net.eval()
    B = 3
    mask = torch.zeros(B, N_SLOTS, dtype=torch.bool)
    mask[0, [0, 1]] = True
    mask[1, [6, 7, 8]] = True
    mask[2, 0] = True
    with torch.no_grad():
        p = torch.softmax(net(torch.rand(B, 12, MON_DIM), torch.zeros(B, 12, N_IDS, dtype=torch.long),
                              torch.rand(B, GLOB_DIM), torch.zeros(B, HIST, 3, dtype=torch.long), mask,
                              torch.rand(B, N_SLOTS, 2)), -1)
    assert torch.allclose(p.sum(-1), torch.ones(B), atol=1e-5)
    assert float(p[~mask].max()) < 1e-6


def test_hints_change_the_prediction():
    net = new_net(d=32, e=8, dropout=0.0, hints=True)
    net.eval()
    args = (torch.rand(1, 12, MON_DIM), torch.zeros(1, 12, N_IDS, dtype=torch.long), torch.rand(1, GLOB_DIM),
            torch.zeros(1, HIST, 3, dtype=torch.long), torch.ones(1, N_SLOTS, dtype=torch.bool))
    h = torch.zeros(1, N_SLOTS, 2)
    h[0, 3, 0] = 1.0
    with torch.no_grad():
        assert not torch.allclose(net(*args, torch.zeros(1, N_SLOTS, 2)), net(*args, h))


@pytest.mark.parametrize("hints", [True, False])
def test_record_train_and_predict(tmp_path, monkeypatch, hints):
    rec = tmp_path / "rec"
    monkeypatch.setenv("RARECANDY_OPP_LOG", str(rec))
    for g in range(2):
        b = _battle(g)
        house = make_bot("record@source=t_greedy:greedy", b.dex, b.rules, 3 + g)
        other = make_bot("greedy", b.dex, b.rules, 40 + g)
        for step in range(600):
            if b.ended:
                break
            choice = {}
            for s, pol in ((0, house), (1, other)):
                act = pol(b, s, step)
                if act is not None:
                    choice[s] = act
            b.step(choice)
    data = load_dataset(rec, log=lambda *_: None)
    n = len(data["label"])
    assert n >= 10 and data["num"].shape == (n, 12, MON_DIM) and data["hist"].shape == (n, HIST, 3)
    idx = np.arange(n)
    net = new_net(d=32, e=8, dropout=0.1, hints=hints)
    net.set_norm(data["num"].astype(np.float32), data["glob"])
    net = train_model(net, data, idx, idx, np.ones(n), np.ones(n), epochs=1, log=lambda *_: None)
    path = str(tmp_path / "m.pt")
    save_model(net, path)
    model = OpponentModel(path)
    assert model.hints == hints
    b = _battle(5)
    dists = model.distributions([(b, 0), (b, 1)], random.Random(0))
    for dist, side in zip(dists, (0, 1)):
        assert dist and set(dist) <= set(b.request(side).actions)
        assert abs(sum(dist.values()) - 1.0) < 1e-5


def test_v1_checkpoint_still_loads(tmp_path):
    net = new_net(d=32, e=8, dropout=0.0, hints=False)
    net.config.pop("dropout")
    net.config.pop("hints")                                         # a v1 config has neither key
    path = str(tmp_path / "v1.pt")
    save_model(net, path)
    assert OpponentModel(path).hints is False