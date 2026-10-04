"""Gen 1 and gen 2 pools: data, type charts, and the mechanics added for them."""

import random

import pytest

from conftest import make_battle, mk, turn
from engine import Battle, Dex, Rules, random_team, validate_team


@pytest.fixture(scope="session")
def dex1():
    return Dex.load(1)


@pytest.fixture(scope="session")
def dex2():
    return Dex.load(2)


def r1(**v):
    return Rules(values=v, preset="gen1_ou")


def r2(**v):
    return Rules(values=v, preset="gen2_ou")


# ------------------------------------------------------------------ data
def test_pools_and_type_charts(dex1, dex2):
    assert dex1.gen == 1 and len(dex1.species) == 27 and len(dex1.moves) == 47 and not dex1.items and not dex1.abilities
    assert dex2.gen == 2 and len(dex2.species) == 56 and len(dex2.moves) == 102 and dex2.items and not dex2.abilities
    assert "Dark" not in dex1.typechart and "Steel" not in dex1.typechart and len(dex1.typechart) == 15
    assert dex1.type_immune("Ghost", ["Psychic"])                 # gen 1 quirk
    assert dex1.effectiveness("Bug", ["Poison"]) == 1 and dex1.effectiveness("Poison", ["Bug"]) == 1
    assert dex1.effectiveness("Ice", ["Fire"]) == 0                # Fire does not resist Ice in gen 1
    assert dex2.effectiveness("Ice", ["Fire"]) == -1 and dex2.type_code("Ghost", "Steel") == 2
    assert dex1.species["alakazam"].base_stats["spd"] == dex1.species["alakazam"].base_stats["spa"]
    assert dex1.species["tauros"].abilities == () and dex1.species["tauros"].learnset_pool
    assert "leftovers" in dex2.items and "miracleberry" in dex2.items


def test_type_chart_retypes_or_drops(dex1):
    # gen 3 pool under the gen 1 chart: historical typings where they exist, otherwise strip / drop
    d = Dex.load(3, "gen1")
    assert d.chart == "gen1" and len(d.typechart) == 15
    assert d.species["magneton"].types == ("Electric",)              # gen 1 typing (history)
    assert d.species["tyranitar"].types == ("Rock",)                 # no history: Dark stripped
    assert "umbreon" not in d.species and "registeel" not in d.species
    assert "crunch" not in d.moves and "hiddenpowersteel" not in d.moves and "struggle" in d.moves
    assert "crunch" not in d.species["tyranitar"].learnset_pool
    assert d.modifications["removedSpecies"] == ["registeel", "umbreon"]
    assert set(d.modifications["retypedSpecies"]) >= {"tyranitar", "skarmory", "metagross", "magneton"}
    assert d.type_immune("Ghost", ["Psychic"])                        # the chart itself is gen 1
    # native combinations change nothing; the gen 1 pool under the gen 2-5 chart just gains types
    assert Dex.load(3).modifications["removedSpecies"] == [] and Dex.load(3).chart == "gen2_5"
    d12 = Dex.load(1, "gen2_5")
    assert len(d12.species) == len(dex1.species) and len(d12.typechart) == 17 and not d12.type_immune("Ghost", ["Psychic"])
    # Dex objects are distinct per (pool, chart) and cached
    assert Dex.load(3, "gen1") is d and Dex.load(3) is not d
    with pytest.raises(FileNotFoundError):
        Dex.load(3, "gen6_plus")


def test_battle_under_modified_pool():
    d = Dex.load(3, "gen1")
    r = Rules(values={"type_chart": "gen1"})                          # gen 3 mechanics, gen 3 pool, gen 1 chart
    assert r.chart == "gen1"
    # Tyranitar is pure Rock here: Fighting is 2x (Rock) instead of 4x (Rock/Dark); Psychic hits it neutrally
    b = make_battle(d, [mk(d, "tyranitar", ["rockslide"])], [mk(d, "alakazam", ["psychic"])], rules=r)
    assert b.dex.effectiveness("Fighting", b.sides[0].active.types) == 1
    assert b.dex.effectiveness("Psychic", b.sides[0].active.types) == 0
    for seed in range(5):
        rng = random.Random(seed)
        b = Battle(d, random_team(d, rng=rng, rules=r), random_team(d, rng=rng, rules=r), seed=seed, log=False, rules=r)
        b.start()
        while not b.ended:
            ch = {}
            for s in (0, 1):
                q = b.request(s)
                if q.kind not in ("wait", "end"):
                    ch[s] = rng.choice(q.actions)
            b.step(ch)


def test_random_teams_legal_in_each_pool(dex1, dex2):
    for dex, preset in ((dex1, "gen1_ou"), (dex2, "gen2_ou"), (dex2, "gen2_ubers"), (dex1, "gen1_ubers")):
        r = Rules(preset=preset)
        for seed in range(5):
            team = random_team(dex, rng=random.Random(seed), rules=r)
            validate_team(dex, team, r)
            assert all(p.ability == "" for p in team)
            if dex.gen == 1:
                assert all(p.item is None for p in team)


def test_random_battles_terminate(dex1, dex2):
    for dex, preset in ((dex1, "gen1_ou"), (dex2, "gen2_ou")):
        r = Rules(preset=preset)
        for seed in range(15):
            rng = random.Random(seed)
            b = Battle(dex, random_team(dex, rng=rng, rules=r), random_team(dex, rng=rng, rules=r), seed=seed, log=False, rules=r)
            b.start()
            while not b.ended:
                ch = {}
                for s in (0, 1):
                    q = b.request(s)
                    if q.kind not in ("wait", "end"):
                        ch[s] = rng.choice(q.actions)
                b.step(ch)
                for side in b.sides:
                    for p in side.team:
                        assert 0 <= p.hp <= p.maxhp and p.fainted == (p.hp == 0)


# ------------------------------------------------------------------ gen 1 mechanics
def test_gen1_reflect_is_a_defense_doubling_volatile(dex1):
    b = make_battle(dex1, [mk(dex1, "tauros", ["bodyslam"])], [mk(dex1, "snorlax", ["reflect", "amnesia"])], rules=r1())
    lax = b.sides[1].active
    turn(b, "bodyslam", "reflect")                 # Tauros is faster: the hit lands before Reflect goes up
    first = lax.maxhp - lax.hp
    lax.hp = lax.maxhp
    turn(b, "bodyslam", "amnesia")                 # Reflect is active now
    second = lax.maxhp - lax.hp
    assert "reflect" in lax.volatiles and 0 < second < first and abs(first - 2 * second) <= 8


def test_gen1_counter_only_normal_or_fighting(dex1):
    b = make_battle(dex1, [mk(dex1, "snorlax", ["counter"])], [mk(dex1, "tauros", ["bodyslam", "blizzard"])], rules=r1())
    lax, tauros = b.sides[0].active, b.sides[1].active
    hp0 = lax.hp
    turn(b, "counter", "bodyslam")
    taken = hp0 - lax.hp
    assert taken > 0 and tauros.maxhp - tauros.hp == min(tauros.maxhp, 2 * taken)
    tauros.hp = tauros.maxhp
    turn(b, "counter", "blizzard")                 # Ice-type: not counterable in gen 1
    assert tauros.hp == tauros.maxhp


def test_gen1_partial_trap_locks_user_and_freezes_target(dex1):
    b = make_battle(dex1, [mk(dex1, "dragonite", ["wrap", "hyperbeam"])], [mk(dex1, "snorlax", ["bodyslam"])], rules=r1())
    nite, lax = b.sides[0].active, b.sides[1].active
    turn(b, "wrap", "bodyslam")                    # Wrap (85%) hits; Snorlax loses its turn immediately
    assert "partialtrappinglock" in nite.volatiles and "partiallytrapped" in lax.volatiles
    assert nite.hp == nite.maxhp
    assert [a.move_id for a in b.legal_actions(0)] == ["wrap"] and not any(a.kind == "switch" for a in b.legal_actions(0))
    assert any(a.kind == "switch" for a in b.legal_actions(1)) is False   # one Pokemon; but switching itself is allowed in gen 1
    turn(b, "wrap", "bodyslam")
    assert nite.hp == nite.maxhp                   # still cannot move on the final trapping turn
    assert "partialtrappinglock" not in nite.volatiles and "partiallytrapped" not in lax.volatiles   # 2-turn Wrap ended
    assert len([a for a in b.legal_actions(0) if a.kind == "move"]) == 2                              # Dragonite is free again
    turn(b, "hyperbeam", "bodyslam")
    assert nite.hp < nite.maxhp                    # Snorlax can act again


def test_gen1_body_slam_cannot_paralyze_normal_types(dex1):
    # gen 1 rolls a 30% secondary as ceil(30 * 256 / 100) = 77 out of 256
    force30 = lambda n, d=1: True if (n, d) == (77, 256) else n / d > 0.5
    b = make_battle(dex1, [mk(dex1, "tauros", ["bodyslam"])], [mk(dex1, "snorlax", ["amnesia"])], rules=r1())
    b.rng.chance = force30
    turn(b, "bodyslam", "amnesia")
    assert b.sides[1].active.status is None       # Normal-type target
    b2 = make_battle(dex1, [mk(dex1, "tauros", ["bodyslam"])], [mk(dex1, "starmie", ["recover"])], rules=r1())
    b2.rng.chance = force30
    turn(b2, "bodyslam", "recover")
    assert b2.sides[1].active.status == "par"


def test_confusion_counts_down(dex1):
    b = make_battle(dex1, [mk(dex1, "gengar", ["confuseray"])], [mk(dex1, "snorlax", ["bodyslam"])], rules=r1())
    lax = b.sides[1].active
    turn(b, "confuseray", "bodyslam")              # Gengar faster: confusion lands (time 2), Snorlax's move decrements it to 1
    assert lax.volatiles["confusion"]["time"] == 1
    turn(b, "confuseray", "bodyslam")              # 1 -> 0: snaps out
    assert "confusion" not in lax.volatiles and any("snapped out" in line for line in b.log_lines)


# ------------------------------------------------------------------ gen 2 mechanics
def test_gen2_belly_drum_super_fang_mirror_coat(dex2):
    b = make_battle(dex2, [mk(dex2, "snorlax", ["bellydrum", "bodyslam"], item="leftovers")], [mk(dex2, "cloyster", ["surf"])], rules=r2())
    lax = b.sides[0].active
    turn(b, "bellydrum", "surf")
    assert lax.boosts["atk"] == 6 and lax.hp < lax.maxhp
    b2 = make_battle(dex2, [mk(dex2, "cloyster", ["superfang"])], [mk(dex2, "snorlax", ["amnesia"])], rules=r2())
    lax2 = b2.sides[1].active
    turn(b2, "superfang", "amnesia")
    assert lax2.hp == lax2.maxhp - lax2.maxhp // 2
    b3 = make_battle(dex2, [mk(dex2, "blissey", ["mirrorcoat"])], [mk(dex2, "zapdos", ["thunderbolt", "drillpeck"])], rules=r2())
    bliss, zap = b3.sides[0].active, b3.sides[1].active
    hp0 = bliss.hp
    turn(b3, "mirrorcoat", "thunderbolt")
    taken = hp0 - bliss.hp
    assert taken > 0 and zap.maxhp - zap.hp == min(zap.maxhp, 2 * taken)
    zap.hp = zap.maxhp
    turn(b3, "mirrorcoat", "drillpeck")            # physical: Mirror Coat fails
    assert zap.hp == zap.maxhp


def test_gen2_nightmare_and_moonlight(dex2):
    b = make_battle(dex2, [mk(dex2, "gengar", ["nightmare", "hypnosis"])], [mk(dex2, "snorlax", ["rest", "bodyslam"])], rules=r2())
    lax = b.sides[1].active
    turn(b, "nightmare", "bodyslam")
    assert "nightmare" not in lax.volatiles and "But it failed!" in b.log_lines
    lax.status, lax.status_state = "slp", {"time": 5}
    hp = lax.hp
    turn(b, "nightmare", "bodyslam")
    assert "nightmare" in lax.volatiles and hp - lax.hp == lax.maxhp // 4
    b2 = make_battle(dex2, [mk(dex2, "umbreon", ["moonlight"])], [mk(dex2, "snorlax", ["rest"])], rules=r2())
    umb = b2.sides[0].active
    umb.hp = 1
    turn(b2, "moonlight", "rest")
    assert umb.hp == 1 + umb.maxhp // 2


def test_gen2_thief_and_gold_berry(dex2):
    b = make_battle(dex2, [mk(dex2, "gengar", ["thief"])], [mk(dex2, "snorlax", ["rest"], item="leftovers")], rules=r2())
    gengar, lax = b.sides[0].active, b.sides[1].active
    turn(b, "thief", "rest")
    assert gengar.item == "leftovers" and lax.item is None
    b2 = make_battle(dex2, [mk(dex2, "snorlax", ["amnesia"], item="goldberry")], [mk(dex2, "cloyster", ["surf"])], rules=r2())
    lax2 = b2.sides[0].active
    lax2.hp = lax2.maxhp // 2 + 1
    turn(b2, "amnesia", "surf")                    # drops below half: Gold Berry heals 30 immediately
    assert lax2.item is None and any("ate its Gold Berry" in line for line in b2.log_lines)
