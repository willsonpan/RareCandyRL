"""Harness: pair offsets for façade shards, shard slicing and merging, the Metamon port patch, fresh-seed engine
jobs, temperature calibration and the calibrated predictor."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("engine")
torch = pytest.importorskip("torch")

from bridge.rule_sweep import PAIR_OFFSET_ENV, RuleSweep                     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _species(backend, side):
    return sorted(p.species.name for p in backend.battle.sides[side].team)


def test_pair_offset_replays_the_same_games(monkeypatch):
    monkeypatch.setenv(PAIR_OFFSET_ENV, "7")
    shard = RuleSweep("0", 7_770_000)
    g = [shard("gen3ou", None, 1) for _ in range(3)]
    assert [b.assignment["pair"] for b in g] == [7, 7, 8] and [b.assignment["swap"] for b in g] == [0, 1, 0]
    monkeypatch.delenv(PAIR_OFFSET_ENV)
    plain = RuleSweep("0", 7_770_000)
    for _ in range(14):                                      # pairs 0..6
        plain("gen3ou", None, 1)
    b = plain("gen3ou", None, 1)                             # pair 7, swap 0
    assert b.assignment["pair"] == 7 and _species(b, 0) == _species(g[0], 0) and _species(b, 1) == _species(g[0], 1)


def test_slices_cover_the_block():
    ks = _script("kakuna_shards")
    s = ks.slices(200, 6)
    assert sum(n for _, n in s) == 200 and s[0] == (0, 34) and s[-1][0] + s[-1][1] == 200
    assert ks.slices(3, 6) == [(0, 1), (1, 1), (2, 1)]


def test_in_slice_dedupes_and_filters():
    ks = _script("kakuna_shards")
    keys = [(5, 0), (5, 0), (5, 1), (9, 0), (4, 1)]
    rows = [{"assignment": {"pair": p, "swap": s}, "error": False, "x": i} for i, (p, s) in enumerate(keys)]
    got = ks.in_slice(rows, 5, 9)
    assert set(got) == {(5, 0), (5, 1)} and got[(5, 0)]["x"] == 0


def test_metamon_client_points_at_the_port():
    pytest.importorskip("poke_env")
    cfg = _script("metamon_client").server_config(8123)
    values = cfg if isinstance(cfg, tuple) else tuple(vars(cfg).values())
    assert any("8123" in str(v) for v in values)


def test_engine_jobs_take_a_fresh_seed_block():
    omc = _script("opp_mode_check")
    _, _, rows, _ = omc._job(("a", "greedy", "greedy", "G", 0, "0", 9_100_000, 9_200_000))
    assert len(rows) == 2 and not any(r["error"] for r in rows)
    old, _, _, _, _ = RuleSweep("0", 7_770_000).draw(0)
    _, _, _, ta, _ = RuleSweep("0", 9_100_000).draw(0)
    _, _, _, oa, _ = RuleSweep("0", 7_770_000).draw(0)
    assert [s.species for s in ta] != [s.species for s in oa]


def test_fit_temperature_recovers_a_known_value():
    cal = _script("calibrate_opp_model")
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 6)) * 3
    p = np.exp(z / 2.0)
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(6, p=row) for row in p])
    t, _ = cal.fit_temperature(z, y)
    assert 1.7 < t < 2.3


def test_opponent_model_applies_its_temperature(tmp_path):
    from battle_bot.opp_model import OpponentModel, new_net, save_model
    net = new_net(d=16, e=4, dropout=0.0, hints=False)
    torch.nn.init.normal_(net.score[-1].weight, std=1.0)
    p1, p2 = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    save_model(net, p1, {"temperature": 1.0})
    save_model(net, p2, {"temperature": 0.25})
    b, _ = RuleSweep("0", 8_800_000).build(1, 0, battle_seed=5, max_turns=1000)
    d1 = OpponentModel(p1).distributions([(b, 0)], random.Random(0))[0]
    d2 = OpponentModel(p2).distributions([(b, 0)], random.Random(0))[0]
    assert OpponentModel(p2).temperature == 0.25 and max(d2.values()) >= max(d1.values())