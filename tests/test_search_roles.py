"""battle_bot.search: what a network handed to the search may do (policy_role), and the opponent-guessing option."""

import argparse
import random

import pytest

from engine import Battle, Dex, Rules, random_team

from battle_bot.determinize import determinize, teammate_weights
from battle_bot.search import SearchConfig, add_search_arguments, base_action, config_from_args, search


def _midgame(seed=5, steps=4):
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


class Spy:
    """A stand-in network: always the last legal action (rarely Greedy's), counting how often it is asked."""

    def __init__(self):
        self.calls = 0

    def __call__(self, battle, side):
        self.calls += 1
        req = battle.request(side)
        return req.actions[-1] if req.kind not in ("wait", "end") and req.actions else None


def test_proposer_only_adds_a_candidate_and_never_plays_the_rollouts():
    b = _midgame()
    cfg = SearchConfig(rollouts=3, depth=2, candidates=2, skip_gap=0, stop_z=0)
    plain = search(b, 0, cfg, seed=4)
    spy = Spy()
    prop = search(b, 0, SearchConfig(**{**cfg.__dict__, "policy_role": "proposer"}), seed=4, own_policy=spy)
    assert spy.calls == 1                                    # asked once for its proposal, not inside the rollouts
    assert prop.default == plain.default                     # Greedy's move stays the default
    assert set(plain.actions) <= set(prop.actions)
    assert prop.q[: len(plain.q)] == plain.q                 # Greedy plays the rollouts: the same values as without it


def test_base_role_makes_the_network_the_default_and_the_rollout_policy():
    b = _midgame()
    spy = Spy()
    res = search(b, 0, SearchConfig(rollouts=3, depth=2, candidates=2, skip_gap=0, stop_z=0), seed=4, own_policy=spy)
    assert res.default == b.request(0).actions[-1]
    assert spy.calls > 1                                     # it also plays our side inside the rollouts


def test_unknown_roles_and_beliefs_are_rejected_and_the_flags_reach_the_config():
    with pytest.raises(ValueError):
        SearchConfig(policy_role="boss")
    with pytest.raises(ValueError):
        SearchConfig(belief="psychic")
    p = argparse.ArgumentParser()
    add_search_arguments(p)
    cfg = config_from_args(p.parse_args(["--search-preset", "sharp", "--policy-role", "proposer", "--belief", "teammates"]))
    assert (cfg.policy_role, cfg.belief, cfg.candidates, cfg.rollouts) == ("proposer", "teammates", 6, 8)
    assert config_from_args(p.parse_args([])).policy_role == "base"


def test_teammate_weights_follow_the_usage_teammate_lists():
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    prior = teammate_weights(dex, rules, set())
    assert prior and all(w > 0 for w in prior.values())     # nothing revealed: the plain usage pool
    w = teammate_weights(dex, rules, {"tyranitar"})
    assert set(w) == set(prior)                              # the same legal pool, re-weighted
    assert w["swampert"] > w["jolteon"]                      # Swampert is Tyranitar's most common teammate


def test_reveal_keeps_exactly_one_part_of_the_real_battle():
    b = _midgame(steps=6)
    real = b.sides[1].team
    seen = [i for i, p in enumerate(real) if p.revealed]
    unseen = [i for i, p in enumerate(real) if not p.revealed]
    assert seen and unseen
    sets = lambda team, idx: [(team[i].set.species, [m.id for m in team[i].moves], team[i].item, team[i].stats)
                              for i in idx]
    keep_seen = determinize(b, 0, random.Random(2), keep="seen").sides[1].team
    keep_bench = determinize(b, 0, random.Random(2), keep="bench").sides[1].team
    fair = determinize(b, 0, random.Random(2)).sides[1].team
    assert sets(keep_seen, seen) == sets(real, seen)                 # the revealed ones: their true sets
    assert sets(keep_bench, unseen) == sets(real, unseen)            # the bench: the true Pokemon
    assert [keep_seen[i].set.species for i in unseen] != [real[i].set.species for i in unseen]   # bench guessed
    assert sets(keep_bench, seen) != sets(real, seen)                # revealed ones guessed (spreads re-drawn)
    assert sets(fair, seen) != sets(real, seen)
    with pytest.raises(ValueError):
        SearchConfig(reveal="everything")


def test_reveal_parts_keep_one_attribute_and_guess_the_rest_exactly_as_the_fair_search():
    b = _midgame(steps=6)
    seen = [i for i, p in enumerate(b.sides[1].team) if p.revealed]
    real = b.sides[1].team
    fair = determinize(b, 0, random.Random(4)).sides[1].team
    attrs = {"moves": lambda p: [m.id for m in p.moves], "item": lambda p: (p.item, p.ability),
             "stats": lambda p: (p.stats, p.hp)}
    for part in attrs:
        team = determinize(b, 0, random.Random(4), keep=f"seen_{part}").sides[1].team
        for name, get in attrs.items():
            expect = real if name == part else fair          # the kept part is true, the rest is the fair guess
            assert [get(team[i]) for i in seen] == [get(expect[i]) for i in seen], (part, name)


def test_teammate_belief_keeps_what_was_seen_and_draws_new_distinct_species():
    b = _midgame(steps=6)
    opp = b.sides[1].team
    seen = {i: p.set.species for i, p in enumerate(opp) if p.revealed}
    for seed in range(5):
        w = determinize(b, 0, random.Random(seed), belief="teammates")
        team = w.sides[1].team
        assert {i: team[i].set.species for i in seen} == seen          # revealed Pokemon keep their species
        species = [p.set.species for p in team]
        assert len(set(species)) == len(species)                       # species clause: all distinct
    first = [p.set.species for p in determinize(b, 0, random.Random(3), belief="teammates").sides[1].team]
    assert first == [p.set.species for p in determinize(b, 0, random.Random(3), belief="teammates").sides[1].team]
    assert [p.set.species for p in b.sides[1].team] == [p.set.species for p in opp]   # the real battle untouched
