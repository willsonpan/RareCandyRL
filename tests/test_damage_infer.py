"""N4 slice 1 (battle_bot/damage_infer.py): the Gen 3 hit arithmetic against the engine, and spread fitting."""
import pytest

from battle_bot.damage_infer import Hit, fitting_spreads, gen3_hit_range, observed_hp_loss, spread_fits
from conftest import make_battle, mk
from engine import Dex, PokemonSet
from engine.battle import ActiveMove, move_hooks


def engine_damage(b, user, target, mid):
    mv = ActiveMove(b.dex.move(mid), b.rules)
    hook = move_hooks(mv).get("on_modify_move")
    if hook:
        hook(b, user, mv)
    return b.get_damage(user, target, mv)


def test_range_is_ordered_and_eff_doubles():
    lo, hi = gen3_hit_range(100, 80, 200, 150, True, False, 0)
    assert 1 <= lo <= hi
    _, hi2 = gen3_hit_range(100, 80, 200, 150, True, False, 1)
    assert hi2 == pytest.approx(2 * hi, abs=2)


def test_stab_is_one_and_a_half_times():
    _, plain = gen3_hit_range(100, 80, 200, 150, True, False, 0)
    _, stab = gen3_hit_range(100, 80, 200, 150, True, True, 0)
    assert stab == pytest.approx(plain * 1.5, abs=2)


def test_observed_hp_loss_interval_from_one_decimal_percentages():
    lo, hi = observed_hp_loss(200, 100.0, 50.0)       # 100.0% -> 50.0% of 200 HP
    assert lo == pytest.approx(99.8, abs=1e-6)
    assert hi == pytest.approx(100.2, abs=1e-6)


@pytest.fixture(scope="module")
def dex():
    return Dex.load()


def _battle(dex, attacker, a_moves, defender, d_moves):
    return make_battle(dex, [mk(dex, attacker, list(a_moves))], [mk(dex, defender, list(d_moves))])


@pytest.mark.parametrize("attacker,move,defender", [
    ("tyranitar", "crunch", "celebi"),        # physical, STAB, super effective
    ("salamence", "dragonclaw", "entei"),     # physical, STAB
    ("jynx", "icebeam", "forretress"),        # special, STAB
])
def test_arithmetic_matches_engine_without_roll(dex, attacker, move, defender):
    b = _battle(dex, attacker, [move], defender, ["zapcannon"])
    user, target = b.sides[0].active, b.sides[1].active
    mv = ActiveMove(dex.move(move), b.rules)
    physical = mv.category == "Physical"
    atk = user.stats["atk" if physical else "spa"]
    dfn = target.stats["def" if physical else "spd"]
    stab = mv.type in user.types
    eff = dex.effectiveness(mv.type, target.types)
    lo, hi = gen3_hit_range(user.level, mv.base_power, atk, dfn, physical, stab, eff)
    engine = engine_damage(b, user, target, move)
    assert lo <= engine <= hi
    assert engine == hi                       # the engine returns the unrolled value under NoLuckRNG


def test_true_spread_fits_and_a_clearly_wrong_one_does_not(dex):
    attacker_set = PokemonSet(species="tyranitar", moves=["crunch"], ability="sandstream", item="", nature="hardy",
                              evs={"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                              ivs={s: 31 for s in ("hp", "atk", "def", "spa", "spd", "spe")}, level=100)
    b = _battle(dex, "tyranitar", ["crunch"], "celebi", ["zapcannon"])
    user, target = b.sides[0].active, b.sides[1].active
    mv = ActiveMove(dex.move("crunch"), b.rules)
    dmg = engine_damage(b, user, target, "crunch")
    maxhp = target.maxhp
    pct_after = round(100 * (maxhp - dmg) / maxhp, 1)
    hit = Hit(move_type=mv.type, bp=mv.base_power, physical=mv.category == "Physical", defender_types=tuple(target.types),
              defender_stat=target.stats["def" if mv.category == "Physical" else "spd"],
              defender_maxhp=maxhp, pct_before=100.0, pct_after=pct_after)
    assert spread_fits(dex, attacker_set, hit)
    # a far stronger attacker for THIS move (crunch is Special in Gen 3: 252 Special Attack, +Special Attack nature)
    # deals clearly more damage than was observed
    strong = PokemonSet(species="tyranitar", moves=["crunch"], ability="sandstream", item="", nature="modest",
                        evs={"hp": 0, "atk": 0, "def": 0, "spa": 252, "spd": 0, "spe": 0},
                        ivs={s: 31 for s in ("hp", "atk", "def", "spa", "spd", "spe")}, level=100)
    assert not spread_fits(dex, strong, hit)
    assert fitting_spreads(dex, [strong, attacker_set], [hit]) == [attacker_set]
    assert fitting_spreads(dex, [strong, attacker_set], []) == [strong, attacker_set]
