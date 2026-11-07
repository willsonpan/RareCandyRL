"""Battle.clone (attribute-by-attribute copy) must continue exactly like the deepcopy it replaces, and stay independent
of the original."""

import random

import pytest

from battle_bot.h2h import new_game
from battle_bot.search import base_action


def _signature(b):
    return (b.turn, b.ended, b.winner, b.phase,
            [[(p.hp, p.status, p.fainted, dict(p.boosts), sorted(p.volatiles), [m.pp for m in p.moves]) for p in s.team]
             for s in b.sides],
            [s.active.position if s.active else None for s in b.sides], list(b.action_log), len(b.log_lines))


def _greedy_step(b, rng):
    b.step({s: a for s in (0, 1) if (a := base_action(b, s, "greedy", rng)) is not None})


def _play(b, seed, limit=400):
    rng = random.Random(seed)
    n = 0
    while not b.ended and n < limit:
        _greedy_step(b, rng)
        n += 1
    return _signature(b)


@pytest.mark.parametrize("share, seeds", [(1.0, range(6)), (0.0, range(3))])
def test_fast_clone_continues_exactly_like_deepcopy(share, seeds):
    checked = 0
    for seed in seeds:
        b, _, _ = new_game("gen3_ou", share, 7_696_000 + seed)
        rng = random.Random(seed)
        step = 0
        while not b.ended and step < 60:
            if step % 4 == 0:
                before, rng_state = _signature(b), b.rng._r.getstate()
                fast, deep = b.clone(), b._deep_clone()
                assert _play(fast, seed * 100 + step) == _play(deep, seed * 100 + step)
                assert _signature(b) == before and b.rng._r.getstate() == rng_state      # the original is untouched
                checked += 1
            _greedy_step(b, rng)
            step += 1
    assert checked >= 6


def test_fast_clone_structure():
    b, _, _ = new_game("gen3_ou", 1.0, 7_696_100)
    rng = random.Random(1)
    for _ in range(5):
        if not b.ended:
            _greedy_step(b, rng)
    c = b.clone()
    assert c is not b and c.dex is b.dex and c.rules is b.rules
    old_ids = {id(p) for s in b.sides for p in s.team}
    for i, side in enumerate(c.sides):
        assert side.battle is c and side is not b.sides[i]
        for p in side.team:
            orig = b.sides[i].team[p.position]
            assert p.side is side and id(p) not in old_ids and p.species is orig.species
            assert p.set is not orig.set and p.moves[0] is not orig.moves[0] and p.volatiles is not orig.volatiles
        assert side.active is None or side.active in side.team
    assert c.rng is not b.rng and c.rng._r.getstate() == b.rng._r.getstate()