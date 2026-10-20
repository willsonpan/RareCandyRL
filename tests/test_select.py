"""Heuristic team selection: legality under every ruleset, rule adaptation, and quality vs random."""

import random

import pytest

from engine import Dex, Rules, random_team, validate_team
from engine.team import validate_set
from heuristics.select import HeuristicSelector, ModelSelector, RandomSelector, build_team, heuristic_set, meta_profile, team_score


def _dex(rules):
    return Dex.load(rules.gen, rules.chart)


def test_heuristic_team_is_legal_under_sampled_rules():
    """The builder must produce a legal team whatever the rule selection is."""
    rng = random.Random(4)
    for _ in range(12):
        rules = Rules.sample(rng)
        dex = _dex(rules)
        team = build_team(dex, rules, rng)
        validate_team(dex, team, rules)                      # raises if illegal
        assert 1 <= len(team) <= rules["team_size"]
        assert len({p.species for p in team}) == len(team)    # Species Clause
        for p in team:
            assert any(dex.moves[m].category != "Status" and (dex.moves[m].base_power or dex.moves[m].damage)
                       for m in p.moves), (rules.summary(), p.species, p.moves)


@pytest.mark.parametrize("preset", ["gen3_ou", "gen3_ubers", "gen2_ou", "gen1_ou"])
def test_heuristic_team_is_legal_in_every_pool(preset):
    rules = Rules(preset=preset)
    dex = _dex(rules)
    team = build_team(dex, rules, random.Random(7))
    validate_team(dex, team, rules)
    # Low tiers of a top-usage pool can hold fewer species than a full team
    # (gen 3 NU has three), so the team is as large as the pool allows.
    legal = sum(1 for sid, sp in dex.species.items()
                if sp.tier not in rules.banlist()["tiers"] and sid in dex.pools["speciesUsage"])
    assert len(team) == min(rules["team_size"], legal)


def test_items_and_abilities_follow_the_rules():
    dex = Dex.load()
    no_items = Rules(values={"held_items": False})
    team = build_team(dex, no_items, random.Random(1))
    assert all(p.item is None for p in team)
    validate_team(dex, team, no_items)

    item_clause = Rules(values={"item_clause": True})
    team = build_team(dex, item_clause, random.Random(2))
    items = [p.item for p in team if p.item]
    assert len(set(items)) == len(items)
    validate_team(dex, team, item_clause)

    # Abilities off: a legal ability is still recorded (the engine ignores it),
    # and the ability ban list no longer applies.
    no_abil = Rules(values={"abilities": False})
    team = build_team(dex, no_abil, random.Random(3))
    for p in team:
        sp = dex.species[p.species]
        assert not sp.abilities or p.ability in sp.abilities


def test_banned_species_moves_and_items_are_never_proposed():
    dex = Dex.load()
    rules = Rules(values={"tier": "custom"}, banned_species=["tyranitar", "snorlax"],
                  banned_moves=["earthquake"], banned_items=["leftovers"])
    for seed in range(4):
        team = build_team(dex, rules, random.Random(seed))
        assert not {p.species for p in team} & {"tyranitar", "snorlax"}
        assert all("earthquake" not in p.moves for p in team)
        assert all(p.item != "leftovers" for p in team)
        validate_team(dex, team, rules)


def test_clause_bans_filter_the_move_pool():
    dex = Dex.load()
    rules = Rules(values={"sleep_moves_clause": True})
    for seed in range(3):
        for p in build_team(dex, rules, random.Random(seed)):
            assert all(dex.moves[m].status != "slp" for m in p.moves)


def test_heuristic_teams_score_better_than_random_teams():
    """The point of the baseline: better coverage / fewer stacked weaknesses than usage sampling."""
    rules = Rules(preset="gen3_ou")
    dex = _dex(rules)
    profile = meta_profile(dex, rules)
    heur = [team_score(dex, build_team(dex, rules, random.Random(s)), profile) for s in range(8)]
    rand = [team_score(dex, random_team(dex, rng=random.Random(s), rules=rules), profile) for s in range(8)]
    assert sum(heur) / len(heur) > sum(rand) / len(rand)


def test_gen12_spreads_are_refitted_to_the_gen3_ev_cap():
    """Gen 1-2 usage spreads are '252 everywhere' (maxed stat experience).

    Legal under the DV formula, illegal under the gen 3 cap of 510 -- which is
    exactly what a mixed ruleset asks for. Both builders must refit the spread.
    """
    rules = Rules(preset="gen2_ou", values={"stat_formula": "iv_ev_nature"})
    dex = _dex(rules)
    for build in (lambda: build_team(dex, rules, random.Random(1)),
                  lambda: random_team(dex, rng=random.Random(1), rules=rules)):
        team = build()
        for p in team:
            assert sum(p.evs.values()) <= 510, (p.species, p.evs)
        validate_team(dex, team, rules)


def test_heuristic_set_is_legal_and_uses_the_pool_chart():
    dex = Dex.load()
    rules = Rules()
    pset = heuristic_set(dex, "swampert", rules, random.Random(0))
    assert not validate_set(dex, pset, rules)
    assert 1 <= len(pset.moves) <= 4 and len(set(pset.moves)) == len(pset.moves)
    # Under the gen 1 chart Tyranitar is pure Rock, so the same call must stay legal there
    r1 = Rules(values={"type_chart": "gen1"})
    d1 = _dex(r1)
    pset = heuristic_set(d1, "tyranitar", r1, random.Random(0))
    assert not validate_set(d1, pset, r1)


def test_selector_classes_expose_the_protocol(tmp_path, monkeypatch):
    dex = Dex.load()
    rules = Rules()
    for cls in (RandomSelector, HeuristicSelector):
        team = cls().build(dex, rules, random.Random(5))
        validate_team(dex, team, rules)
    # without its checkpoint the Model selector is listed as unavailable and refuses to build
    # (the available path is tested in test_team_selector.py)
    monkeypatch.setenv("RARECANDY_TEAM", str(tmp_path / "missing.pt"))
    assert ModelSelector.available is False
    with pytest.raises(ValueError):
        ModelSelector().build(dex, rules, random.Random(0))