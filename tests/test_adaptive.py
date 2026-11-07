"""Adaptive bot (battle_bot/adaptive.py) and the search's per-world opponent models (search.py opp_cfgs)."""
from __future__ import annotations

import random

import pytest

pytest.importorskip("engine")

from battle_bot.adaptive import AdaptiveBot, match_action, parse_spec        # noqa: E402
from battle_bot.h2h import make_bot                                         # noqa: E402
from battle_bot.search import base_action, config_from_spec, search         # noqa: E402
from bridge.rule_sweep import RuleSweep                                     # noqa: E402


def _battle(p: int = 0):
    battle, _ = RuleSweep("0").build(p, 0, battle_seed=7_799_300 + p, max_turns=1000)
    return battle


def test_spec_parsing():
    acfg, scfg = parse_spec("adaptive@floor=0.1,decay=0.9:fast")
    assert acfg.floor == 0.1 and acfg.decay == 0.9 and acfg.student == "" and scfg.rollouts == 4
    for bad in ("adaptive", "adaptive@nope=1:fast", "adaptive@floor=0.6:fast", "adaptive@eps=0:fast"):
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_no_world_configs_and_default_world_configs_are_identical():
    cfg = config_from_spec("fast")
    for p in range(3):
        b = _battle(p)
        a = search(b, 0, cfg, seed=11)
        c = search(b, 0, cfg, seed=11, opp_cfgs=[cfg] * cfg.rollouts)
        assert (a is None) == (c is None)
        if a is not None:
            assert a.q == c.q and a.best == c.best


def test_wrong_number_of_world_configs_is_refused():
    cfg = config_from_spec("fast")
    with pytest.raises(ValueError):
        search(_battle(), 0, cfg, seed=1, opp_cfgs=[cfg])


def test_logged_action_maps_back_to_the_choice():
    b, rng, checked = _battle(1), random.Random(0), 0
    for _ in range(300):
        if b.ended:
            break
        choice = {s: a for s in (0, 1) if (a := base_action(b, s, "greedy", rng)) is not None}
        snap, n0 = b.clone(), len(b.action_log)
        b.step(choice)
        if 1 not in choice or len(snap.request(1).actions) < 2:
            continue
        entry = next((e for e in b.action_log[n0:] if e[0] in ("move", "switch") and e[2] == 1), None)
        if entry is None:
            continue
        a = match_action(snap, 1, entry)
        if a is not None:
            assert a == choice[1]
            checked += 1
    assert checked >= 10


def test_world_split_follows_the_weights():
    acfg, scfg = parse_spec("adaptive@student=unused.pt:sharp")      # the student is only loaded when used
    bot = AdaptiveBot(acfg, scfg, seed=1)
    cfgs = bot.world_cfgs([0.5, 0.25, 0.25], seed=5)
    counts = [sum(c is bot.opp_cfgs[t] for c in cfgs) for t in bot.types]
    assert counts == [4, 2, 2]


def test_new_battle_resets_the_belief():
    acfg, scfg = parse_spec("adaptive@belief_worlds=1:fast")
    bot = AdaptiveBot(acfg, scfg, seed=1)
    bot(_battle(0), 0, 0)
    bot.logw = [3.0, -3.0]
    bot(_battle(1), 0, 0)
    assert bot.logw == [0.0, 0.0]


def _play(bot, opp_spec: str, steps: int = 400):
    b = _battle(2)
    other = make_bot(opp_spec, b.dex, b.rules, 5)
    for step in range(steps):
        if b.ended:
            break
        choice = {}
        for s, policy in ((0, bot), (1, other)):
            a = policy(b, s, step)
            if a is not None:
                choice[s] = a
        b.step(choice)
    return bot.weights()


@pytest.mark.parametrize("opp,idx", [("greedy", 0), ("maxdamage", 1)])
def test_belief_finds_the_heuristic(opp, idx):
    acfg, scfg = parse_spec("adaptive@belief_worlds=2:fast")
    bot = AdaptiveBot(acfg, scfg, seed=3)
    w = _play(bot, opp)
    assert bot.updates >= 5
    assert w[idx] > w[1 - idx]