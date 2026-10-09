"""battle_bot step 3 - rollout.py (playing and recording games).

    python -m pytest tests/test_bb_rollout.py -v         (or: -m rollout)
"""

import random

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import needs  # noqa: E402
from engine import Rules  # noqa: E402
from heuristics.bots import GreedyBot  # noqa: E402
from web.bots import RandomBot  # noqa: E402

from battle_bot.features import OBS_DIM  # noqa: E402
from battle_bot.rollout import (bot_policy_fn, collect_teacher_transitions, make_battle,  # noqa: E402
                                play_episode, stack_transitions)

pytestmark = pytest.mark.rollout


def _bots(dex, rules, cls=RandomBot, seed=0):
    bots = {0: cls(seed=seed), 1: cls(seed=seed + 1)}
    teams = (bots[0].team(dex, rules), bots[1].team(dex, rules))
    return bots, teams


def test_make_battle_starts_and_uses_given_teams(bb_dex):
    rules = Rules(preset="gen3_ou")
    _, teams = _bots(bb_dex, rules)
    b = needs(make_battle, bb_dex, rules, random.Random(0), teams[0], teams[1], seed=1)
    assert b.request(0).kind == "move" and not b.ended
    assert [p.species.id for p in b.sides[0].team] == [s.species for s in teams[0]]
    b2 = needs(make_battle, bb_dex, rules, random.Random(0), seed=2)                # random teams when not given
    assert len(b2.sides[1].team) == rules["team_size"]


def test_bot_policy_fn_returns_legal_actions(bb_dex):
    rules = Rules(preset="gen3_ou")
    bots, teams = _bots(bb_dex, rules, GreedyBot)
    fn = needs(bot_policy_fn, bots[0])
    b = needs(make_battle, bb_dex, rules, random.Random(0), *teams, seed=3)
    from engine import observe
    assert fn(observe(b, 0), b.request(0), 0) in b.request(0).actions


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_play_episode_records_a_full_game(bb_dex, bb_indexer, seed):
    rules = Rules(preset="gen3_ou")
    bots, teams = _bots(bb_dex, rules, seed=seed)
    policies = {s: needs(bot_policy_fn, bots[s]) for s in (0, 1)}
    battle, episodes = needs(play_episode, bb_dex, rules, policies, bb_indexer, seed=seed, teams=teams)
    assert battle.ended and len(episodes) == 2
    finals = []
    for ep in episodes:
        assert ep.winner == battle.winner and ep.transitions
        for t in ep.transitions[:-1]:
            assert not t.done and t.reward == 0.0
        last = ep.transitions[-1]
        assert last.done
        finals.append(last.reward)
        expect = 0.0 if battle.winner is None else (1.0 if battle.winner == ep.side else -1.0)
        assert last.reward == expect
        for t in ep.transitions:
            assert t.action_index == bb_indexer.action_to_index(t.action)
            assert t.features is not None and tuple(t.features.obs_vec.shape) == (OBS_DIM,)
            assert bool(t.features.action_mask[t.action_index])                # the chosen action was legal
            assert t.foe_action_index is None or 0 <= t.foe_action_index < bb_indexer.n_actions
    assert sum(finals) == 0.0                                                    # +1 / -1, or 0 / 0 for a draw


def test_play_episode_records_only_requested_sides_and_copies_stash(bb_dex, bb_indexer):
    rules = Rules(preset="gen3_ou")
    bots, teams = _bots(bb_dex, rules, seed=5)
    stash = {}

    def stashing(obs, request, side):
        stash[side] = (torch.tensor(-0.5), torch.tensor(0.25))
        return bots[side].choose(obs, request)

    battle, episodes = needs(play_episode, bb_dex, rules, {0: stashing, 1: bot_policy_fn(bots[1])}, bb_indexer,
                             seed=5, teams=teams, record=(0,), stash=stash)
    assert [ep.side for ep in episodes] == [0]
    assert all(float(t.log_prob) == -0.5 and float(t.value) == 0.25 for t in episodes[0].transitions)
    _, none = needs(play_episode, bb_dex, rules, {s: bot_policy_fn(bots[s]) for s in (0, 1)}, bb_indexer,
                    seed=6, teams=_bots(bb_dex, rules, seed=7)[1], record=())
    assert none == []


def test_collect_teacher_transitions(bb_dex, bb_indexer):
    data = needs(collect_teacher_transitions, bb_dex, 2, bb_indexer, seed=0)
    assert len(data) > 10
    assert all(t.features is not None for t in data)
    assert sum(t.done for t in data) == 4                                      # 2 games x 2 sides


def test_stack_transitions_shapes(bb_dex, bb_indexer):
    data = needs(collect_teacher_transitions, bb_dex, 1, bb_indexer, seed=1)
    batch = needs(stack_transitions, data)
    n = len(data)
    assert tuple(batch["obs_vec"].shape) == (n, OBS_DIM)
    assert tuple(batch["rules_vec"].shape) == (n, Rules.vector_size())
    assert tuple(batch["action_mask"].shape) == (n, bb_indexer.n_actions) and batch["action_mask"].dtype == torch.bool
    assert batch["action_index"].dtype == torch.long and tuple(batch["action_index"].shape) == (n,)
    assert tuple(batch["foe_action_index"].shape) == (n,)
    missing = [i for i, t in enumerate(data) if t.foe_action_index is None]
    assert all(int(batch["foe_action_index"][i]) == -100 for i in missing)     # cross_entropy ignore_index
    assert batch.get("old_log_prob") is None                                   # teacher data has no log-probs
