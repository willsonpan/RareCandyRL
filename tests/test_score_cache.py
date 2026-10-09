"""heuristics.score: the per-call best-hit cache must not change a single score."""

import contextlib
import random

import pytest

import heuristics.score as S
from engine import Battle, Dex, Rules, observe, random_team


def _scores(obs, req, dex, rules, cached, monkeypatch):
    with monkeypatch.context() as m:
        if not cached:
            m.setattr(S, "_hit_scope", contextlib.nullcontext)
        return [(repr(a), s) for a, s in S.score_legal_actions(obs, req, dex, mode="greedy", rules=rules)]


@pytest.mark.parametrize("preset", ["gen1_ou", "gen2_ou", "gen3_ou"])
def test_cached_and_uncached_scores_are_identical(preset, monkeypatch):
    rules = Rules(preset=preset)
    dex = Dex.load(rules.gen, rules.chart)
    positions = 0
    for seed in (11, 12):
        rng = random.Random(seed)
        b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules),
                   seed=seed, rules=rules)
        b.start()
        step_rng = random.Random(seed)
        while not b.ended and b.turn < 40:
            choices = {}
            for side in (0, 1):
                req = b.request(side)
                if req.kind in ("wait", "end") or not req.actions:
                    continue
                obs = observe(b, side)
                assert _scores(obs, req, dex, rules, True, monkeypatch) == \
                    _scores(obs, req, dex, rules, False, monkeypatch)
                positions += 1
                choices[side] = S.pick(obs, req, dex, mode="greedy", rng=step_rng, rules=rules)
            b.step(choices)
    assert positions > 20


def test_cache_is_only_alive_inside_a_scoring_call():
    assert S._HIT_CACHE is None
    with S._hit_scope():
        assert S._HIT_CACHE == {}
        with S._hit_scope():                         # nested calls share the outer cache
            S._HIT_CACHE["x"] = 1
        assert S._HIT_CACHE == {"x": 1}
    assert S._HIT_CACHE is None
