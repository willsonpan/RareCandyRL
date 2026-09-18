"""Random-policy battles: the engine must never crash, violate HP invariants, or fail to terminate."""

import random

from engine import Battle, random_team, validate_team


def test_random_battles_terminate_with_invariants(dex):
    results = {0: 0, 1: 0, None: 0}
    for seed in range(60):
        rng = random.Random(seed)
        t0, t1 = random_team(dex, rng=rng), random_team(dex, rng=rng)
        validate_team(dex, t0)
        validate_team(dex, t1)
        b = Battle(dex, t0, t1, seed=seed, log=False, max_turns=500)
        b.start()
        steps = 0
        while not b.ended:
            choices = {}
            for s in (0, 1):
                req = b.request(s)
                if req.kind not in ("wait", "end"):
                    assert req.actions, f"seed {seed}: empty action list in phase {b.phase}"
                    choices[s] = rng.choice(req.actions)
            assert choices, f"seed {seed}: nobody to ask in phase {b.phase}"
            b.step(choices)
            steps += 1
            assert steps < 5000
            for side in b.sides:
                assert side.active is not None
                for p in side.team:
                    assert 0 <= p.hp <= p.maxhp
                    assert p.fainted == (p.hp == 0)
                    for stat, v in p.boosts.items():
                        assert -6 <= v <= 6
                    for ms in p.moves:
                        assert 0 <= ms.pp <= ms.maxpp
        results[b.winner] += 1
    assert results[0] + results[1] > 40     # random play still produces decisive games


def test_random_sets_are_legal(dex):
    rng = random.Random(123)
    for _ in range(20):
        validate_team(dex, random_team(dex, rng=rng))
