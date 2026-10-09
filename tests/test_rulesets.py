"""battle_bot.rulesets: the one definition of random rules every collector and evaluator shares."""

import random

from engine import Rules

from battle_bot import rulesets
from battle_bot.collect_bc import game_rules as bc_game_rules


def test_share_zero_is_the_preset_and_share_one_samples_per_game():
    assert all(rulesets.game_rules("gen3_ou", 0.0, k).values == Rules(preset="gen3_ou").values for k in range(5))
    sampled = [rulesets.game_rules("gen3_ou", 1.0, k).values for k in range(8)]
    assert any(v != sampled[0] for v in sampled[1:])
    assert all(rulesets.game_rules("gen3_ou", 1.0, k).values == sampled[k] for k in range(8))   # same key, same rules


def test_bag_items_stay_off_unless_the_action_layout_has_item_slots():
    rng_seeds = range(60)
    assert not any(rulesets.sampled_rules(random.Random(s))["bag_items"] for s in rng_seeds)
    with_slots = [rulesets.sampled_rules(random.Random(s), bag_item_kinds=3)["bag_items"] for s in rng_seeds]
    assert any(with_slots)                                   # Rules.sample does turn them on, given the slots


def test_collect_bc_still_draws_the_rules_it_drew_before():
    def old(preset, share, bag, seed, game):                 # collect_bc.game_rules before rulesets.py existed
        rng = random.Random(seed * 1_000_003 + game)
        if share <= 0 or rng.random() >= share:
            return Rules(preset=preset)
        rules = Rules.sample(rng)
        if rules["bag_items"] and not bag:
            rules = Rules(values={**rules.values, "bag_items": False})
        return rules
    for game in range(12):
        for share in (0.0, 0.3, 1.0):
            assert bc_game_rules("gen3_ou", share, None, 7, game).values == old("gen3_ou", share, None, 7, game).values


def test_setup_game_builds_two_legal_teams_under_sampled_rules():
    for key in range(6):
        rules, dex, teams = rulesets.setup_game("gen3_ou", 1.0, key * 1_000_003, key)
        assert dex.gen == rules.gen and len(teams) == 2
        assert all(1 <= len(t) <= rules["team_size"] for t in teams)
    same = rulesets.setup_game("gen3_ou", 1.0, 5 * 1_000_003, 5)
    again = rulesets.setup_game("gen3_ou", 1.0, 5 * 1_000_003, 5)
    assert same[0].values == again[0].values
    assert [p.species for p in same[2][0]] == [p.species for p in again[2][0]]
