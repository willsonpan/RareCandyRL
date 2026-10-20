"""Batch 5c: model teams in the random-rules sweep, paired_compare, check_model_team, the stable training split."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("engine")

from bridge.rule_sweep import MODEL_TEAM_ENV, MODEL_TEAM_SIDE_ENV, RuleSweep   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _norm(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def _model_available() -> bool:
    try:
        from heuristics.select import ModelSelector
        return bool(ModelSelector.available)
    except Exception:
        return False


def test_no_model_team_without_the_switch(monkeypatch):
    monkeypatch.delenv(MODEL_TEAM_ENV, raising=False)
    _, a = RuleSweep("all", 8_900_000).build(0, 0, battle_seed=1, max_turns=1000)
    assert "model_team" not in a


@pytest.mark.skipif(not _model_available(), reason="team model unavailable")
@pytest.mark.parametrize("side", [0, 1])
def test_model_team_goes_to_the_chosen_side(monkeypatch, side):
    monkeypatch.setenv(MODEL_TEAM_ENV, "1")
    monkeypatch.setenv(MODEL_TEAM_SIDE_ENV, str(side))
    battle, a = RuleSweep("all", 8_900_000).build(3, 1, battle_seed=5, max_turns=1000)
    assert a["model_team_side"] == side
    assert sorted(_norm(p.species.name) for p in battle.sides[side].team) == sorted(_norm(s) for s in a["model_team"])
    monkeypatch.delenv(MODEL_TEAM_ENV)
    plain, _ = RuleSweep("all", 8_900_000).build(3, 1, battle_seed=5, max_turns=1000)
    other = 1 - side                                                  # the other side keeps its sweep team
    assert sorted(_norm(p.species.name) for p in battle.sides[other].team) == \
        sorted(_norm(p.species.name) for p in plain.sides[other].team)


def _rows(scores, k="all"):
    out = []
    for pair, (s0, s1) in enumerate(scores):
        for swap, s in ((0, s0), (1, s1)):
            winner = "RC" if s == 1 else None if s == 0.5 else "K"
            out.append({"p1": "K", "p2": "RC", "winner": winner, "error": False,
                        "assignment": {"pair": pair, "swap": swap, "k": k}})
    return out


def test_paired_compare(tmp_path):
    pc = _script("paired_compare")
    new, old = tmp_path / "new.jsonl", tmp_path / "old.jsonl"
    new.write_text("".join(json.dumps(r) + "\n" for r in _rows([(1, 1)] * 30)), encoding="utf-8")
    old.write_text("".join(json.dumps(r) + "\n" for r in _rows([(0, 1)] * 15 + [(0, 0)] * 15)), encoding="utf-8")
    r = pc.compare(pc.load(str(new)), pc.load(str(old)))
    assert r["pairs"] == 30 and abs(r["diff"] - 0.75) < 1e-9 and r["ci"] > 0


def test_check_model_team(tmp_path):
    cm = _script("check_model_team")
    rows = [{"species": [["Snorlax", "Zapdos"], ["Tyranitar", "Skarmory"]],
             "assignment": {"model_team": ["tyranitar", "skarmory"]}}] * 3
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert cm.main([str(path)]) == 0
    rows = [{"species": [["Tyranitar", "Skarmory"], ["Snorlax"]], "assignment": {"model_team": ["Tyranitar"]}}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert cm.main([str(path)]) == 3


def test_stable_game_split():
    st = _script("step4_train")
    games = [f"{i:012x}" for i in range(4000)]
    parts = [st.game_split(g) for g in games]
    assert parts == [st.game_split(g) for g in games]                 # stable
    assert 0.07 < parts.count("test") / len(parts) < 0.13
    assert 0.07 < parts.count("val") / len(parts) < 0.13