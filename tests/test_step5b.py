"""Overnight-batch pieces: the learned stand-in player, opp_mode_check --flips, and rule_gain's regression."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("engine")
torch = pytest.importorskip("torch")

from battle_bot.h2h import check_bot, make_bot                              # noqa: E402
from battle_bot.opp_model import LearnedPlayer, new_net, parse_learned_spec, save_model  # noqa: E402
from bridge.rule_sweep import RuleSweep                                     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "opp.pt"
    save_model(new_net(d=16, e=4, dropout=0.0, hints=False), str(path))
    return str(path)


def _battle(p: int = 0):
    battle, _ = RuleSweep("0", 8_800_000).build(p, 0, battle_seed=8_899_000 + p, max_turns=1000)
    return battle


def test_learned_spec_parsing():
    assert parse_learned_spec("learned:/x/y.pt") == ("/x/y.pt", 1.0)
    assert parse_learned_spec("learned@temp=0:/x/y.pt") == ("/x/y.pt", 0.0)
    for bad in ("learned", "learned:", "learned@foo=1:/x.pt", "learned@temp=-1:/x.pt"):
        with pytest.raises(ValueError):
            parse_learned_spec(bad)


@pytest.mark.parametrize("temp", [0.0, 0.5, 1.0])
def test_learned_player_plays_legal_moves(model_path, temp):
    b = _battle(1)
    a = LearnedPlayer(model_path, temp, seed=1)(b, 0, 0)
    assert a in b.request(0).actions
    assert LearnedPlayer(model_path, temp, seed=1)(b, 0, 0) == a          # same seed, same move


def test_learned_bot_through_make_bot_and_check_bot(model_path):
    check_bot(f"learned@temp=0:{model_path}")
    with pytest.raises(SystemExit):
        check_bot("learned:/nonexistent/opp.pt")
    b = _battle(2)
    bot = make_bot(f"learned@temp=0:{model_path}", b.dex, b.rules, 3)
    assert bot(b, 1, 0) in b.request(1).actions


def test_opp_mode_check_plays_and_filters_random_rules(tmp_path):
    omc = _script("opp_mode_check")
    arm, pair, rows, _ = omc._job(("a", "greedy", "greedy", "G", 0, "all"))
    assert arm == "a" and pair == 0 and len(rows) == 2
    assert all(r["assignment"]["k"] == "all" and not r["error"] for r in rows)
    path = tmp_path / "a.jsonl"
    fixed = [dict(r, assignment=dict(r["assignment"], k="0", pair=5)) for r in rows]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows + fixed), encoding="utf-8")
    assert set(omc.load_pairs(path, "all")) == {0} and set(omc.load_pairs(path, "0")) == {5}


def test_rule_gain_recovers_a_known_effect(tmp_path):
    rg = _script("rule_gain")
    lines = []
    for i in range(200):
        changed = {}
        if i % 2 == 0:
            changed["x"] = 1
        if i % 3 == 0:
            changed["y"] = 1
        winner = "B" if "x" in changed else None                         # x changed: win (1), else tie (0.5)
        lines.append(json.dumps({"p1": "K", "p2": "B", "winner": winner, "error": False,
                                 "assignment": {"pair": i, "swap": 0, "k": "all", "changed": changed}}))
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = rg.load(str(path))
    beta, se = rg.fit(rows, ["x", "y"])
    assert abs(beta[0] - 0.5) < 1e-9 and abs(beta[1] - 0.5) < 1e-9 and abs(beta[2]) < 1e-9