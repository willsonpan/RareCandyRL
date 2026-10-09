"""Battle.clone shares the read-only Dex entries but is otherwise an independent, behaviour-identical copy."""
import copy
import random

from engine import Battle, Dex, Rules, random_team
from heuristics.score import pick
from engine import observe


def _play(b: Battle, seed: int, steps: int) -> tuple:
    rng = random.Random(seed)
    for _ in range(steps):
        if b.ended:
            break
        ch = {}
        for s in (0, 1):
            req = b.request(s)
            if req.kind not in ("wait", "end") and req.actions:
                ch[s] = pick(observe(b, s), req, b.dex, mode="greedy", rng=rng, rules=b.rules)
        b.step(ch)
    return (b.turn, b.winner, tuple((p.hp, p.status, p.fainted) for s in b.sides for p in s.team))


def _battle(seed: int):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed, rules=rules)
    b.start()
    return b


def test_clone_matches_full_deepcopy():
    for seed in range(6):
        b = _battle(seed)
        _play(b, seed, 4)
        fast = b.clone()
        slow = copy.deepcopy(b, {id(b.dex): b.dex, id(b.rules): b.rules})      # the previous implementation
        assert _play(fast, 99, 8) == _play(slow, 99, 8)


def test_clone_is_independent_and_shares_species():
    b = _battle(3)
    c = b.clone()
    assert c.sides[0].team[0].species is b.sides[0].team[0].species          # read-only Dex entry: shared
    assert c.sides[0].team[0] is not b.sides[0].team[0]
    hp = b.sides[0].team[0].hp
    c.sides[0].team[0].hp -= 1
    assert b.sides[0].team[0].hp == hp
