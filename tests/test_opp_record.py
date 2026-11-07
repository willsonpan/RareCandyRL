"""Step 3 recorder (battle_bot/opp_record.py) and generated styles (battle_bot/behavior.py)."""
from __future__ import annotations

import random

import numpy as np
import pytest

pytest.importorskip("engine")

from battle_bot.behavior import check_spec, make_policy, style_params      # noqa: E402
from battle_bot.h2h import make_bot                                          # noqa: E402
from battle_bot.opp_record import parse_spec, public_features, read_dir     # noqa: E402
from bridge.rule_sweep import RuleSweep                                      # noqa: E402


def _battle(p: int = 0):
    battle, _ = RuleSweep("0", 8_100_000).build(p, 0, battle_seed=8_199_000 + p, max_turns=1000)
    return battle


def test_spec_parsing():
    source, opts, inner = parse_spec("record@source=kakuna:search:sharp:checkpoints/vq100k.pt")
    assert source == "kakuna" and inner == "search:sharp:checkpoints/vq100k.pt" and "out" not in opts
    for bad in ("record:greedy", "record@source=a b:greedy", "record@source=x", "record@nope=1,source=x:greedy"):
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_styles_are_legal_deterministic_and_different():
    check_spec("style7")
    assert style_params(1) != style_params(2)
    b = _battle()
    a = make_policy("style7", b.dex, b.rules, 1)(b, 0)
    assert a in b.request(0).actions
    assert make_policy("style7", b.dex, b.rules, 1)(b, 0) == a


def test_public_features_hide_what_the_side_has_not_seen():
    b = _battle(1)
    n1, i1, _ = public_features(b, 0, random.Random(1))
    n2, i2, _ = public_features(b, 0, random.Random(2))
    assert np.array_equal(n1[:6], n2[:6]) and np.array_equal(i1[:6], i2[:6])          # own team: known exactly
    assert not (np.array_equal(n1[6:], n2[6:]) and np.array_equal(i1[6:], i2[6:]))    # the other team: re-drawn


@pytest.mark.parametrize("opp,key", [("greedy", "greedy"), ("maxdamage", "maxdamage")])
def test_recorder_labels_match_the_heuristic_that_played(tmp_path, monkeypatch, opp, key):
    monkeypatch.setenv("RARECANDY_OPP_LOG", str(tmp_path))
    b = _battle(2)
    house = make_bot(f"record@source=t_{opp}:greedy", b.dex, b.rules, 3)
    other = make_bot(opp, b.dex, b.rules, 4)
    for step in range(600):
        if b.ended:
            break
        choice = {}
        for s, policy in ((0, house), (1, other)):
            a = policy(b, s, step)
            if a is not None:
                choice[s] = a
        b.step(choice)
    rows = list(read_dir(tmp_path))
    assert len(rows) >= 10
    for r in rows:
        assert r["source"] == f"t_{opp}" and r["side"] == 1 and r["mask"][r["label"]]
        assert r["num"].shape[0] == 12 and np.isfinite(r["glob"]).all()
    assert np.mean([r["label"] == r[key] for r in rows]) >= 0.8