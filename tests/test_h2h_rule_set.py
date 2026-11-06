"""battle_bot.h2h --rule-set: the default (v1) head-to-head draws the original rule list, and v2 also draws R1-R8.
The v1 path must be unchanged, because the Phase 4 engine results were run on it."""
from battle_bot.rulesets import game_rules, setup_game
from engine.rules import V2_FIELD_KEYS, FIELD_MAP


def _v2_fields_off(rules) -> bool:
    return all(rules.values[k] == FIELD_MAP[k].default for k in V2_FIELD_KEYS)


def test_v1_default_never_draws_v2_fields():
    for key in range(60):
        assert _v2_fields_off(game_rules("gen3_ou", 1.0, key)), key
        assert _v2_fields_off(setup_game("gen3_ou", 1.0, key * 1_000_003, key)[0]), key


def test_v2_draws_v2_fields_and_setup_builds_legal_teams():
    seen = {k: set() for k in V2_FIELD_KEYS}
    for key in range(40):
        rules = game_rules("gen3_ou", 1.0, key, v2=True)
        rules.validate()
        for k in V2_FIELD_KEYS:
            seen[k].add(rules.values[k])
    assert all(len(v) == 2 for v in seen.values()), seen
    rules, dex, teams = setup_game("gen3_ou", 1.0, 7 * 1_000_003, 7, v2=True)
    assert len(teams) == 2 and all(len(t) >= 1 for t in teams)


def test_v2_and_v1_share_the_same_v1_part_of_the_draw():
    same = 0
    for key in range(40):
        v1 = game_rules("gen3_ou", 1.0, key)
        v2 = game_rules("gen3_ou", 1.0, key, v2=True)
        same += all(v1.values[k] == v2.values[k] for k in v1.values if k not in V2_FIELD_KEYS)
    assert same >= 30   # a rejected draw shifts the stream, as in the rule sampler's own test
