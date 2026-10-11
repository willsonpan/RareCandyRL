"""battle_bot.state_features: the full-information encoding of a position."""

import random

import numpy as np

from engine import Battle, Dex, Rules, random_team

from battle_bot.search import base_action, leaf_value
from battle_bot.state_features import (GLOB_DIM, MON_DIM, N_IDS, action_slot, encode_state, hp_rule_rows, legal_mask,
                                       vocab_sizes)


def _midgame(seed=5, steps=6):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed, rules=rules)
    b.start()
    srng = random.Random(seed)
    for _ in range(steps):
        if b.ended:
            break
        b.step({s: a for s in (0, 1) if (a := base_action(b, s, "greedy", srng)) is not None})
    return b


def test_shapes_ranges_and_determinism():
    b = _midgame()
    num, ids, glob = encode_state(b, 0)
    assert num.shape == (12, MON_DIM) and ids.shape == (12, N_IDS) and glob.shape == (GLOB_DIM,)
    assert np.isfinite(num).all() and np.isfinite(glob).all()
    ns, nm, na, ni = vocab_sizes()
    assert ids[:, 0].max() <= ns and ids[:, 1].max() <= na and ids[:, 2].max() <= ni and ids[:, 3:].max() <= nm
    assert ids[:, 0].min() >= 0 and (ids[:6, 0] > 0).all()           # a full gen 3 team: every species known
    again = encode_state(b, 0)
    assert all(np.array_equal(x, y) for x, y in zip((num, ids, glob), again))


def test_the_two_points_of_view_swap_the_teams():
    b = _midgame()
    a, c = encode_state(b, 0), encode_state(b, 1)
    assert np.array_equal(a[0][:6], c[0][6:]) and np.array_equal(a[0][6:], c[0][:6])
    assert np.array_equal(a[1][:6], c[1][6:])


def test_it_sees_hidden_information():
    b = _midgame()
    foe = b.sides[1].active
    before = encode_state(b, 0)[1].copy()
    foe.item = None if foe.item else "leftovers"                       # e.g. a held item we have not seen
    assert not np.array_equal(before, encode_state(b, 0)[1])


def test_action_slots_and_the_legal_mask():
    b = _midgame()
    req, mask = b.request(0), legal_mask(b, 0)
    slots = [action_slot(a) for a in req.actions]
    assert mask.sum() == len([s for s in slots if s is not None]) and all(s is None or mask[s] for s in slots)


def test_hp_rule_rows_is_the_search_hp_rule():
    b = _midgame()
    num, _, _ = encode_state(b, 0)
    assert abs(hp_rule_rows(num[None])[0] - leaf_value(b, 0)) < 1e-5