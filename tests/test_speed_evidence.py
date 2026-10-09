"""Turn-order evidence (engine Battle.speed_log -> battle_bot.determinize evidence="speed")."""

import random

import pytest

from engine import Battle, Dex, Rules, random_team

from battle_bot.determinize import _effective_speed, _fits, _speed_unknowable, determinize, speed_evidence
from battle_bot.rulesets import sampled_rules
from battle_bot.search import base_action


def _played(rules, seed, turns=40):
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed,
               rules=rules)
    b.start()
    srng = random.Random(seed)
    while not b.ended and b.turn < turns:
        b.step({s: a for s in (0, 1) if (a := base_action(b, s, "greedy", srng)) is not None})
    return b


@pytest.mark.parametrize("make_rules", [lambda s: Rules(preset="gen3_ou"), lambda s: sampled_rules(random.Random(s))])
def test_the_true_opponent_always_fits_its_own_turn_orders(make_rules):
    checked = 0
    for seed in range(6):
        rules = make_rules(seed)
        if rules["stat_formula"] == "dv_statexp":
            continue                                       # fixed stats: the evidence is never used
        b = _played(rules, seed)
        for me in (0, 1):
            foe_team = {p.position: p for p in b.sides[1 - me].team}
            for pos, entries in speed_evidence(b, me).items():
                p = foe_team[pos]
                for e in entries:
                    if e[5] != p.species.id or _speed_unknowable(p, e, rules):
                        continue
                    assert _fits(p.stats["spe"], e, rules), (seed, e)
                    checked += 1
    assert checked > 10


def test_the_formula_reproduces_the_engines_speed():
    rules = Rules(preset="gen3_ou")
    b = _played(rules, 3)
    assert b.speed_log
    for e in b.speed_log:
        for side in (0, 1):
            p = next(q for q in b.sides[side].team if q.position == e[side]["position"])
            got = _effective_speed(p.stats["spe"], e[side]["spe_boost"], e[side]["par"], rules)
            assert abs(got - e[side]["speed"]) <= 1, (e, got)


def test_the_evidence_holds_our_own_speed_never_the_opponents():
    rules = Rules(preset="gen3_ou")
    b = _played(rules, 5)
    for me in (0, 1):
        ours = sorted(e[me]["speed"] for e in b.speed_log)
        assert sorted(x[0] for xs in speed_evidence(b, me).values() for x in xs) == ours


def test_most_guesses_fit_when_the_evidence_is_on():
    rules = Rules(preset="gen3_ou")
    fit_on = fit_off = total = 0
    for gseed in range(4):
        b = _played(rules, 10 + gseed)
        ev = speed_evidence(b, 0)
        for seed in range(6):
            on = determinize(b, 0, random.Random(seed), evidence="speed").sides[1].team
            off = determinize(b, 0, random.Random(seed)).sides[1].team
            for q_on, q_off in zip(on, off):
                es = [e for e in ev.get(q_on.position, [])
                      if q_on.revealed and e[5] == q_on.species.id and not _speed_unknowable(q_on, e, rules)]
                if es:
                    total += 1
                    fit_on += all(_fits(q_on.stats["spe"], e, rules) for e in es)
                    fit_off += all(_fits(q_off.stats["spe"], e, rules) for e in es)
    assert total > 10 and fit_on >= fit_off and fit_on / total > 0.9
