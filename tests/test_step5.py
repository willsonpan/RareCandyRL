"""Step 5: the learned opponent model in the search (search.py opp_learned) and in the adaptive bot (model=)."""
from __future__ import annotations

import random

import pytest

pytest.importorskip("engine")
torch = pytest.importorskip("torch")

from battle_bot.adaptive import AdaptiveBot, parse_spec                     # noqa: E402
from battle_bot.determinize import determinize                              # noqa: E402
from battle_bot.h2h import check_bot, make_bot                              # noqa: E402
from battle_bot.opp_model import new_net, save_model                        # noqa: E402
from battle_bot.search import _root_replies, config_from_spec, search, search_action  # noqa: E402
from bridge.rule_sweep import RuleSweep                                     # noqa: E402


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "opp.pt"
    save_model(new_net(d=16, e=4, dropout=0.0, hints=False), str(path))     # untrained: only the plumbing is tested
    return str(path)


def _battle(p: int = 0):
    battle, _ = RuleSweep("0", 8_700_000).build(p, 0, battle_seed=8_799_000 + p, max_turns=1000)
    return battle


def test_learned_first_replies_are_legal_in_their_world(model_path):
    cfg = config_from_spec(f"fast@opp_learned={model_path}")
    b, seeds = _battle(0), [11, 12, 13, 14]
    worlds = [determinize(b, 0, random.Random(s), keep="none") for s in seeds]
    replies = _root_replies(worlds, 0, [cfg] * len(seeds), seeds)
    for w, r in zip(worlds, replies):
        assert r in w.request(1).actions


@pytest.mark.parametrize("all_steps", ["0", "1"])
def test_search_with_the_learned_model_plays_legal_moves(model_path, all_steps):
    cfg = config_from_spec(f"fast@opp_learned={model_path},opp_learned_all={all_steps}")
    b = _battle(1)
    action, _ = search_action(b, 0, cfg, seed=5)
    assert action in b.request(0).actions


def test_search_without_a_learned_model_is_deterministic():
    cfg = config_from_spec("fast")
    b = _battle(2)
    a, c = search(b, 0, cfg, seed=9), search(b, 0, cfg, seed=9)
    assert (a is None) == (c is None) and (a is None or (a.q == c.q and a.best == c.best))


def test_adaptive_spec_with_the_learned_model(model_path):
    acfg, scfg = parse_spec(f"adaptive@model={model_path},model_all=1:fast")
    bot = AdaptiveBot(acfg, scfg, seed=1)
    assert bot.types == ["greedy", "maxdamage", "human"]
    human = bot.opp_cfgs["human"]
    assert human.opp_learned == model_path and human.opp_learned_all and not human.opp_model
    assert not bot.opp_cfgs["greedy"].opp_learned and not bot.opp_cfgs["maxdamage"].opp_learned


def test_adaptive_with_the_learned_model_plays_and_updates(model_path):
    acfg, scfg = parse_spec(f"adaptive@model={model_path},belief_worlds=2:fast")
    bot = AdaptiveBot(acfg, scfg, seed=3)
    b = _battle(3)
    other = make_bot("greedy", b.dex, b.rules, 7)
    for step in range(80):
        if b.ended:
            break
        choice = {}
        a0 = bot(b, 0, step)
        if a0 is not None:
            assert a0 in b.request(0).actions
            choice[0] = a0
        a1 = other(b, 1, step)
        if a1 is not None:
            choice[1] = a1
        b.step(choice)
    w = bot.weights()
    assert bot.updates >= 3 and len(w) == 3 and abs(sum(w) - 1.0) < 1e-9


def test_check_bot_refuses_a_missing_model():
    with pytest.raises(SystemExit):
        check_bot("adaptive@model=/nonexistent/opp.pt:fast")
    with pytest.raises(SystemExit):
        check_bot("search:fast@opp_learned=/nonexistent/opp.pt")