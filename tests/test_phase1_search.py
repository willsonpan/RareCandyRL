"""Phase 1 search levers (battle_bot/search.py): L2 own-side learned candidates, L3 weighted replies, L4 endgame
deepening, and the L7 decision log (adaptive.py, rowlog.py, scripts/l7_join.py).

Every lever is off by default and then the search is exactly what it was; switched on, each does one thing:
    L2 own_top    the learned model's top picks for OUR side join the candidates
    L3 reply_k    a learned-model world averages its top-k replies by probability (weights sum to 1)
    L4 endgame    rollouts continue past the depth while both sides are down to few Pokemon
    L7            one row per decision, never changing what is played
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("engine")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from battle_bot import rowlog, search as search_mod                          # noqa: E402
from battle_bot.adaptive import (DECISION_LOG, AdaptiveBot, parse_spec)       # noqa: E402
from battle_bot.search import (SearchConfig, _in_endgame, _top_replies, config_from_spec,   # noqa: E402
                               own_model_actions, play_out, search)
from bridge.rule_sweep import RuleSweep                                       # noqa: E402

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "opp_v2.pt"


def _battle(p: int = 0):
    battle, _ = RuleSweep("0").build(p, 0, battle_seed=7_799_400 + p, max_turns=1000)
    return battle


class FakeModel:
    """Stands in for the learned opponent model: ``pick(battle, side)`` -> {action: probability}."""

    def __init__(self, pick):
        self.pick = pick

    def distributions(self, pairs, rng, flags=None):
        return [self.pick(b, s) for b, s in pairs]


def _use(monkeypatch, pick):
    monkeypatch.setattr(search_mod, "learned_model", lambda path: FakeModel(pick))


def _acts(world, side):
    return list(world.request(side).actions)


# ------------------------------------------------------------------------------------------------ defaults and config
def test_levers_are_off_by_default():
    cfg = SearchConfig()
    assert (cfg.own_model, cfg.own_top, cfg.reply_k, cfg.endgame) == ("", 0, 0, 0)


@pytest.mark.parametrize("bad", ["own_top=-1", "reply_k=-1", "endgame=7", "endgame=-1", "endgame_cap=0"])
def test_bad_lever_values_are_refused(bad):
    with pytest.raises(ValueError):
        config_from_spec(f"sharp@{bad}")


def test_spec_sets_the_levers():
    cfg = config_from_spec("sharp@own_top=2,reply_k=3,endgame=2,endgame_cap=20")
    assert (cfg.own_top, cfg.reply_k, cfg.endgame, cfg.endgame_cap) == (2, 3, 2, 20)


def test_explicit_off_is_the_old_search():
    old, new = config_from_spec("sharp@rollouts=3"), config_from_spec("sharp@rollouts=3,own_top=0,reply_k=0,endgame=0")
    for p in range(3):
        b = _battle(p)
        a, c = search(b, 0, old, seed=9), search(b, 0, new, seed=9)
        assert a.q == c.q and a.actions == c.actions


# ------------------------------------------------------------------------------------------------ L2
def test_own_top_without_a_model_is_refused():
    cfg = config_from_spec("sharp@own_top=2")
    with pytest.raises(ValueError):
        search(_battle(), 0, cfg, seed=1)
    with pytest.raises(ValueError):
        AdaptiveBot(*parse_spec("adaptive:sharp@own_top=2"), seed=1)


def test_own_model_picks_join_the_candidates(monkeypatch):
    b = _battle(0)
    legal = _acts(b, 0)
    assert len(legal) >= 4
    wanted = legal[-2:]                                       # what Greedy ranks last: only L2 can add them
    _use(monkeypatch, lambda world, side: {wanted[0]: 0.5, wanted[1]: 0.4, legal[0]: 0.1})
    plain = search(b, 0, config_from_spec("sharp@candidates=1,rollouts=3"), seed=4)
    cfg = config_from_spec("sharp@candidates=1,rollouts=3,own_top=2,own_model=fake")
    res = search(b, 0, cfg, seed=4)
    assert len(plain.actions) == 1
    assert res.actions[0] == plain.actions[0]                 # Greedy's choice stays the default and comes first
    assert set(wanted) <= set(res.actions) and len(res.actions) == len(set(res.actions))
    assert res.default == plain.default
    assert own_model_actions(b, 0, cfg, seed=4) == wanted     # most likely first


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="checkpoints/opp_v2.pt is not here")
def test_real_model_names_legal_actions():
    pytest.importorskip("torch")
    cfg = config_from_spec(f"sharp@rollouts=2,own_top=3,own_model={CHECKPOINT.as_posix()}")
    for p in range(2):
        b = _battle(p)
        legal = set(_acts(b, 0))
        picks = own_model_actions(b, 0, cfg, seed=p)
        assert picks and set(picks) <= legal
        action, _ = search_mod.search_action(b, 0, cfg, seed=p)
        assert action in legal


# ------------------------------------------------------------------------------------------------ L3
def test_top_replies_are_ranked_and_weights_sum_to_one():
    dist = {"a": 0.5, "b": 0.3, "c": 0.15, "d": 0.05}
    top = _top_replies(dist, 3)
    assert [a for a, _ in top] == ["a", "b", "c"]
    assert sum(w for _, w in top) == pytest.approx(1.0)
    assert top[0][1] == pytest.approx(0.5 / 0.95)
    assert _top_replies(dist, 1) == [("a", 1.0)]
    assert _top_replies({}, 3) == [(None, 1.0)]


def test_one_reply_is_the_old_value(monkeypatch):
    b = _battle(1)
    _use(monkeypatch, lambda world, side: {_acts(world, side)[0]: 1.0} if _acts(world, side) else {})
    old = config_from_spec("sharp@rollouts=3,opp_learned=fake")
    new = config_from_spec("sharp@rollouts=3,opp_learned=fake,reply_k=3")
    a, c = search(b, 0, old, seed=5), search(b, 0, new, seed=5)
    assert a.actions == c.actions and a.q == pytest.approx(c.q)


def test_value_is_the_probability_weighted_average_of_the_replies(monkeypatch):
    b = _battle(2)

    def pick(i):
        def f(world, side):
            acts = _acts(world, side)
            return {acts[min(i, len(acts) - 1)]: 1.0} if acts else {}
        return f

    def two(world, side):
        acts = _acts(world, side)
        if len(acts) < 2:
            return {acts[0]: 1.0} if acts else {}
        return {acts[0]: 0.7, acts[1]: 0.3}

    single = {}
    for i in (0, 1):
        _use(monkeypatch, pick(i))
        single[i] = search(b, 0, config_from_spec("sharp@rollouts=3,opp_learned=fake"), seed=6)
    _use(monkeypatch, two)
    both = search(b, 0, config_from_spec("sharp@rollouts=3,opp_learned=fake,reply_k=2"), seed=6)
    assert both.actions == single[0].actions == single[1].actions
    for q, q0, q1 in zip(both.q, single[0].q, single[1].q):
        assert q == pytest.approx(0.7 * q0 + 0.3 * q1)
    assert all(-1.0 <= q <= 1.0 for q in both.q)


# ------------------------------------------------------------------------------------------------ L4
def test_endgame_predicate():
    b = _battle(0)
    off = config_from_spec("sharp")
    assert not _in_endgame(b, off, 0)
    both = max(search_mod._alive(b.sides[0]), search_mod._alive(b.sides[1]))
    assert _in_endgame(b, config_from_spec(f"sharp@endgame={both}"), 0)
    assert not _in_endgame(b, config_from_spec(f"sharp@endgame={both - 1}"), 0)
    cfg = config_from_spec(f"sharp@endgame={both},endgame_cap=5")
    assert _in_endgame(b, cfg, cfg.depth + 4) and not _in_endgame(b, cfg, cfg.depth + 5)


def test_endgame_extends_the_rollout_only_when_it_applies(monkeypatch):
    b = _battle(0)
    calls = []
    real = search_mod._step

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(search_mod, "_step", counting)
    action = _acts(b, 0)[0]

    def steps(spec):
        calls.clear()
        end = play_out(b, 0, action, None, 3, config_from_spec(spec))
        return len(calls), end.ended

    base, ended = steps("sharp@depth=1")
    assert base == 2 or ended                                 # the searched step, then depth steps
    monkeypatch.setattr(search_mod, "_alive", lambda side: 1)  # pretend both sides are down to one Pokemon
    deep, ended = steps("sharp@depth=1,endgame=2,endgame_cap=4")
    assert deep == 1 + 1 + 4 or ended                         # ... and now the capped extra steps
    off, ended = steps("sharp@depth=1,endgame=0")
    assert off == 2 or ended


# ------------------------------------------------------------------------------------------------ L7
def _bot(tmp_path=None, spec="adaptive@belief_worlds=1:fast"):
    bot = AdaptiveBot(*parse_spec(spec), seed=3)
    bot.decision_dir = str(tmp_path) if tmp_path is not None else ""
    return bot


def test_decision_row_has_what_the_join_needs(tmp_path):
    bot = _bot(tmp_path)
    bot.set_context({"room": "r1", "k": "1", "pair": 4, "swap": 1})
    battle = _battle(0)
    action = bot(battle, 0, 0)
    rows = list(rowlog.read_dir(tmp_path, DECISION_LOG))
    assert len(rows) == 1
    row = rows[0]
    assert row["v"] == 1 and row["side"] == 0 and row["turn"] == battle.turn and row["kind"] == battle.request(0).kind
    assert row["ctx"] == {"room": "r1", "k": "1", "pair": 4, "swap": 1}
    assert row["num"].dtype.name == "float16" and row["ids"].dtype.name == "int32" and row["glob"].dtype.name == "float32"
    assert row["mask"].dtype == bool and row["mask"].any()
    from battle_bot.state_features import action_slot
    assert row["chosen"] == action_slot(action)
    assert len(row["w"]) == len(row["types"]) == 2 and sum(row["w"]) == pytest.approx(1.0)
    assert row["game"] == bot.game


def test_logging_does_not_change_what_is_played(tmp_path):
    for p in range(3):
        b = _battle(p)
        plain, logged = _bot(), _bot(tmp_path)
        assert plain(b, 0, 0) == logged(b, 0, 0)
        assert plain(b, 1, 1) == logged(b, 1, 1)


def test_a_broken_log_directory_never_stops_the_game(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    bot = _bot(blocker / "sub")                               # a directory below a file: cannot be created
    assert bot(_battle(0), 0, 0) in _acts(_battle(0), 0)


def test_rowlog_skips_a_cut_record(tmp_path):
    path = rowlog.shard_path(str(tmp_path), "x")
    for i in range(3):
        rowlog.write_row(path, {"i": i})
    with open(path, "ab") as f:
        f.write(b"\x40\x00\x00\x00partial")
    assert [r["i"] for r in rowlog.read_dir(tmp_path, "x")] == [0, 1, 2]


def test_join_labels_decisions_with_the_game_outcome():
    import numpy as np
    from l7_join import arrays, join

    def row(game, side, turn, k="1", pair=0, swap=0):
        return {"game": game, "side": side, "turn": turn, "ctx": {"k": k, "pair": pair, "swap": swap},
                "num": np.zeros((12, 3), np.float16), "ids": np.zeros((12, 2), np.int32),
                "glob": np.zeros(4, np.float32), "mask": np.ones(9, bool), "chosen": 0, "default": 1,
                "value": 0.25, "searched": True, "use_v": False, "w": [0.5, 0.5]}

    results = {("1", 0, 0): {"p1": "A", "p2": "B", "winner": "B", "turns": 12, "assignment": {}},
               ("1", 0, 1): {"p1": "B", "p2": "A", "winner": None, "turns": 5, "assignment": {}}}
    rows = ([row("g1", 1, t) for t in (1, 12)]                                   # we sat as p2 and won
            + [row("g2", 0, t, swap=1) for t in (1, 5)]                          # a tie
            + [row("old", 1, 3), row("noctx", 0, 1, pair=9)]                     # stale replay of (1,0,0); no result
            + [{**row("x", 0, 1), "ctx": {}}])
    out, stats = join(rows, results)
    by_game = {}
    for r in out:
        by_game.setdefault(r["game"], set()).add(r["outcome"])
    assert by_game == {"g1": {1.0}, "g2": {0.5}}              # the replay that stopped at turn 3 lost to the full game
    assert (stats["joined"], stats["games"], stats["duplicate_games"]) == (4, 2, 1)
    assert stats["no_result"] == 1 and stats["no_context"] == 1
    data = arrays(out)
    assert data["num"].shape == (4, 12, 3) and data["belief"].shape == (4, 2)
    assert sorted(data["outcome"].tolist()) == [0.5, 0.5, 1.0, 1.0]


def test_attach_context_is_ignored_by_bots_without_it():
    from battle_bot.h2h import make_bot
    from bridge.house import attach_context
    b = _battle(0)
    attach_context(make_bot("greedy", b.dex, b.rules, 1), {"room": "x"})
    bot = _bot()
    attach_context(bot, {"room": "x", "pair": 1})
    assert bot.context == {"room": "x", "pair": 1}
