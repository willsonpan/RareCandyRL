"""battle_bot.oracle: privileged action values (the training labels and QBench's ground truth)."""

from conftest import make_battle, mk, move_action
from engine import observe

from battle_bot.oracle import oracle_q


def _ko_position(dex):
    """Snorlax can KO a 1 HP Jolteon with Body Slam; Jolteon only knows Agility."""
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam", "protect"], ability="thickfat")],
                    [mk(dex, "jolteon", ["agility"])], luck=True, seed=3)
    b.sides[1].active.hp = 1
    return b


def test_a_winning_move_scores_one_and_the_real_battle_is_untouched(dex):
    b = _ko_position(dex)
    before = repr(observe(b, 0)) + repr(observe(b, 1)) + repr(b.rng._r.getstate())
    res = oracle_q(b, 0, rollouts=4, seed=1)
    assert repr(observe(b, 0)) + repr(observe(b, 1)) + repr(b.rng._r.getstate()) == before
    slam = res.actions.index(move_action(b, 0, "bodyslam"))
    prot = res.actions.index(move_action(b, 0, "protect"))
    assert res.q[slam] == 1.0 and res.q[slam] >= res.q[prot]
    assert res.n == 4 and len(res.se) == len(res.q) and res.capped == 0
    assert all(-1.0 <= q <= 1.0 for q in res.q)


def test_same_seed_same_values_and_a_subset_of_actions(dex):
    b = _ko_position(dex)
    full = oracle_q(b, 0, rollouts=3, seed=5)
    assert oracle_q(b, 0, rollouts=3, seed=5).q == full.q
    slam = move_action(b, 0, "bodyslam")
    one = oracle_q(b, 0, actions=[slam], rollouts=3, seed=5)
    assert one.actions == [slam] and one.q == [full.q[full.actions.index(slam)]]   # common random numbers


def test_nothing_to_decide_gives_none(dex):
    b = _ko_position(dex)
    b.step({0: move_action(b, 0, "bodyslam"), 1: move_action(b, 1, "agility")})
    assert b.ended and oracle_q(b, 0, rollouts=2) is None