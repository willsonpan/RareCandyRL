"""The hidden-team library (A3 closer test): with ``team_library`` set, the unseen opponent sets are drawn from one real
team of the library instead of the random generator. Off by default, so every existing search is unchanged."""
import random
from pathlib import Path

import pytest

from engine import Battle, Dex, Rules, random_team
from battle_bot import determinize as d
from battle_bot.adaptive import parse_spec
from battle_bot.search import SearchConfig

LIB = "paper_replays_rc"
needs_library = pytest.mark.skipif(not d.library_dir(LIB).is_dir(), reason="no metamon team library on this machine")


def _battle(seed=5):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed,
               rules=rules, log=False)
    b.start()
    return b


def test_library_is_off_by_default_everywhere():
    assert SearchConfig().team_library == ""
    acfg, scfg = parse_spec("adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt")
    assert scfg.team_library == ""


def test_spec_sets_the_library():
    _, scfg = parse_spec(f"adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced,team_library={LIB}"
                         ":checkpoints/vq100k.pt")
    assert scfg.team_library == LIB and scfg.fair


@needs_library
def test_a_library_draw_is_one_team_with_unique_species():
    dex, rules = Dex.load(3), Rules(preset="gen3_ou")
    rng = random.Random(1)
    for _ in range(20):
        team = d.library_team(LIB, dex, rules, rng)
        species = [s.species for s in team]
        assert species and len(species) == len(set(species)) <= 6


@needs_library
def test_guessed_opponent_sets_come_from_one_library_team():
    b = _battle()
    library = [[s.species for s in t] for t in d._LIBRARY.get(LIB) or []]
    if not library:
        d.library_team(LIB, b.dex, b.rules, random.Random(0))           # loads the library
        library = [[s.species for s in t] for t in d._LIBRARY[LIB]]
    teams = [set(t) for t in library]
    unseen = [p.position for p in b.sides[1].team if not p.revealed]       # the lead is revealed: its real set stays
    assert unseen, "the test battle must have unseen opponent positions"
    for k in range(20):
        w = d.determinize(b, 0, random.Random(k), library=LIB)
        species = {p.position: p.set.species for p in w.sides[1].team}
        guessed = [species[pos] for pos in unseen]
        assert len(guessed) == len(set(guessed))
        assert any(set(guessed) <= t for t in teams), f"world {k}: {guessed} is not one library team"
        assert species[0] == b.sides[1].team[0].set.species               # the revealed lead is untouched
