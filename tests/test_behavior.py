"""battle_bot.behavior: the behaviour policies of the RL training games."""

import random

import pytest

from engine import Battle

from battle_bot.behavior import DEFAULT_MIX, make_policy, sample_spec, spec_family
from battle_bot.records import play_game, replays_exactly
from battle_bot.rulesets import setup_game


@pytest.mark.parametrize("spec", ["greedy", "greedy_r1300", "greedy_r1800", "eps25", "maxdamage", "random"])
def test_cheap_policies_finish_a_random_rules_game(spec):
    rules, dex, teams = setup_game("gen3_ou", 1.0, 11 * 1_000_003, 11)
    rec = play_game(rules, teams, 11, [make_policy(spec, dex, rules, 1), make_policy("greedy", dex, rules, 2)],
                    [spec, "greedy"])
    assert rec.ended and replays_exactly(rec)            # every action was legal (Battle.step checks) and replays


def test_fast_search_policy_returns_a_legal_action():
    rules, dex, teams = setup_game("gen3_ou", 0.0, 0, 3)
    b = Battle(dex, teams[0], teams[1], seed=3, rules=rules)
    b.start()
    assert make_policy("search_fast", dex, rules, 0)(b, 0) in b.request(0).actions


def test_sampled_specs_cover_the_mix_and_all_build():
    rng = random.Random(0)
    specs = [sample_spec(rng) for _ in range(500)]
    assert {spec_family(s) for s in specs} == set(DEFAULT_MIX)
    rules, dex, _ = setup_game("gen3_ou", 0.0, 0, 0)
    for s in set(specs):
        make_policy(s, dex, rules, 0)
    with pytest.raises(ValueError):
        make_policy("nope", dex, rules, 0)