"""Stat and damage formula checks against hand-computed gen 3 values."""

from conftest import make_battle, mk, turn


def test_stat_formulas(dex):
    # Adamant 252 Atk Tyranitar: floor((floor((2*134+31+63)*100/100)+5)*1.1) = 403
    t = mk(dex, "tyranitar", ["earthquake"], evs={"atk": 252}, nature="adamant")
    b = make_battle(dex, [t], [mk(dex, "metagross", ["meteormash"])])
    ttar = b.sides[0].active
    assert ttar.stats["atk"] == 403
    assert ttar.stats["hp"] == 341          # 0 HP EVs
    assert ttar.stats["spe"] == 158         # base 61, 0 EVs, neutral
    # Jolly 252 Spe Tyranitar = 243
    t2 = mk(dex, "tyranitar", ["earthquake"], evs={"spe": 252}, nature="jolly")
    b2 = make_battle(dex, [t2], [mk(dex, "metagross", ["meteormash"])])
    assert b2.sides[0].active.stats["spe"] == 243


def test_earthquake_damage_max_roll(dex):
    # 252+ Atk Tyranitar Earthquake vs 0/0 Metagross: base 114 (+2) = 116, x2 super effective = 232 max
    t = mk(dex, "tyranitar", ["earthquake"], evs={"atk": 252}, nature="adamant")
    m = mk(dex, "metagross", ["meteormash"])
    b = make_battle(dex, [t], [m])
    meta = b.sides[1].active
    hp0 = meta.hp
    turn(b, "earthquake", "meteormash")
    assert hp0 - meta.hp == 232
    assert "It's super effective!" in b.log_lines


def test_damage_roll_range(dex):
    # with real RNG the same attack spans 85%..100% of the max roll
    t = mk(dex, "tyranitar", ["earthquake"], evs={"atk": 252}, nature="adamant")
    m = mk(dex, "metagross", ["meteormash"])
    seen = set()
    for seed in range(60):
        b = make_battle(dex, [t], [m], luck=True, seed=seed)
        meta = b.sides[1].active
        hp0 = meta.hp
        turn(b, "earthquake", "meteormash")
        dmg = hp0 - meta.hp
        if "A critical hit!" in b.log_lines:
            continue
        seen.add(dmg)
    assert min(seen) >= 197 and max(seen) <= 232 and len(seen) > 5


def test_stab_choice_band_and_resistance(dex):
    # CB Rock Slide (75) from 403 Atk: atk 604 -> base 128+2=130, STAB 195, resisted by Steel -> 97
    t = mk(dex, "tyranitar", ["rockslide"], item="choiceband", evs={"atk": 252}, nature="adamant")
    m = mk(dex, "metagross", ["meteormash"])
    b = make_battle(dex, [t], [m])
    meta = b.sides[1].active
    hp0 = meta.hp
    turn(b, "rockslide", "meteormash")
    assert hp0 - meta.hp == 97
    assert "It's not very effective..." in b.log_lines


def test_type_immunity_and_levitate(dex):
    s = mk(dex, "swampert", ["earthquake", "surf"], evs={"atk": 252})
    g = mk(dex, "gengar", ["zapcannon"])          # Levitate; Zap Cannon always misses under NoLuckRNG
    b = make_battle(dex, [s], [g])
    gengar = b.sides[1].active
    turn(b, "earthquake", "zapcannon")
    assert gengar.hp == gengar.maxhp
    assert any("doesn't affect" in line for line in b.log_lines)
    b2 = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [g])   # Ghost immune to Normal
    turn(b2, "bodyslam", "zapcannon")
    assert b2.sides[1].active.hp == b2.sides[1].active.maxhp


def test_gen3_category_by_type(dex):
    # Crunch is Special in gen 3: physical Def boosts must not reduce it; Sp.Def boosts must.
    assert dex.moves["crunch"].category == "Special"
    assert dex.moves["shadowball"].category == "Physical"
    assert dex.moves["hiddenpowerfire"].category == "Special"
    assert dex.moves["hiddenpowerbug"].category == "Physical"


def test_burn_halves_physical_but_not_with_guts(dex):
    atk = mk(dex, "machamp", ["brickbreak"], ability="guts", evs={"atk": 252})
    tgt = mk(dex, "regirock", ["zapcannon"])
    b = make_battle(dex, [atk], [tgt])
    rock = b.sides[1].active
    hp0 = rock.hp
    turn(b, "brickbreak", "zapcannon")
    normal = hp0 - rock.hp
    b.sides[0].active.status = "brn"
    b.sides[0].active.status_state = {}
    rock.hp = rock.maxhp
    turn(b, "brickbreak", "zapcannon")
    guts_burned = rock.maxhp - rock.hp
    assert abs(guts_burned - normal * 1.5) <= 3     # Guts: 1.5x attack, no burn halving
    b2 = make_battle(dex, [atk], [tgt])
    b2.sides[0].active.ability = "illuminate"       # an ability without burn interaction
    b2.sides[0].active.status = "brn"
    rock2 = b2.sides[1].active
    turn(b2, "brickbreak", "zapcannon")
    burned = rock2.maxhp - rock2.hp
    assert abs(burned - normal / 2) <= 2
