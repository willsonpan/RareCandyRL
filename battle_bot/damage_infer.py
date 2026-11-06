"""N4 (damage-based inference of an opponent's spread), slice 1: the arithmetic only.

Each damaging hit an opponent makes on one of our Pokemon constrains the attack stat its attacker can have, and so
constrains the EV / IV / nature spread that could have produced it. This module provides:

* ``gen3_hit_range``: the damage range of one hit, mirroring the Gen 3 path of ``Battle.get_damage`` (engine/battle.py)
  for a CLEAN hit: no boosts, no burn, no screens, no weather, no crit, no ability or item modifier. Callers must pass
  only clean hits; the others are skipped, not modelled.
* ``observed_hp_loss``: the HP the defender lost, as an interval, from the one-decimal ``hpPct`` that ``observe()``
  reports (engine/observe.py rounds to 0.1 percent).
* ``spread_fits``: whether one candidate PokemonSet (a draw from the prior) could have produced the observed hit.

Not here yet (slice 2): recording clean hits in the belief state, and using ``spread_fits`` to weight or reject the
candidate spreads that ``determinize.draw_hidden`` draws for a revealed Pokemon.

The arithmetic is checked against the engine in tests/test_damage_infer.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from engine.stats import calc_stat, modify

ROLL_MIN = 85          # engine/rng.py damage_roll: floor(base * (100 - r) / 100), r in 0..15
ROLL_MAX = 100


def gen3_hit_range(level: int, bp: int, attack: int, defense: int, physical: bool, stab: bool,
                   eff: int) -> tuple[int, int]:
    """(lowest, highest) damage of a clean Gen 3 hit. ``eff`` is the type-effectiveness exponent of
    ``Dex.effectiveness`` (1 = x2, 2 = x4, -1 = x1/2, -2 = x1/4, 0 = neutral)."""
    attack, defense = max(1, attack), max(1, defense)
    base = (((2 * level) // 5 + 2) * bp * attack // defense) // 50
    if physical and base == 0:
        base = 1
    base += 2
    if stab:
        base = modify(base, 1.5)
    base = base << eff if eff >= 0 else base >> -eff
    hi = max(1, base)
    lo = max(1, base * ROLL_MIN // ROLL_MAX)
    return lo, hi


def observed_hp_loss(maxhp: int, pct_before: float, pct_after: float) -> tuple[float, float]:
    """(lowest, highest) HP the defender lost, from two one-decimal hp percentages. Each percentage is the rounded
    value of 100 * hp / maxhp, so the true value lies within 0.05 percentage points of it."""
    def hp_band(pct: float) -> tuple[float, float]:
        return (pct - 0.05) * maxhp / 100.0, (pct + 0.05) * maxhp / 100.0
    lo_b, hi_b = hp_band(pct_before)
    lo_a, hi_a = hp_band(pct_after)
    return lo_b - hi_a, hi_b - lo_a


@dataclass(frozen=True)
class Hit:
    """One clean damaging hit an opponent made on our Pokemon (everything here is known to us)."""
    move_type: str
    bp: int
    physical: bool
    defender_types: tuple[str, ...]
    defender_stat: int          # our defender's Defense (physical) or Special Defense, its current stat
    defender_maxhp: int
    pct_before: float           # the defender's hpPct before the hit (observe())
    pct_after: float            # and after it


def _fits(predicted: tuple[int, int], observed: tuple[float, float]) -> bool:
    return predicted[0] <= observed[1] and observed[0] <= predicted[1]


def attacker_stat(dex, pset, physical: bool) -> int:
    """The attacker's Attack (physical) or Special Attack stat under a candidate spread, unboosted."""
    stat = "atk" if physical else "spa"
    species = dex.species[pset.species]
    nature = dex.natures[pset.nature]
    return calc_stat(species.base_stats[stat], pset.ivs[stat], pset.evs[stat], pset.level, nature.multiplier(stat))


def spread_fits(dex, pset, hit: Hit) -> bool:
    """True when a candidate set of the attacker could have dealt the observed damage to ``hit.defender``."""
    species = dex.species[pset.species]
    stab = hit.move_type in species.types
    eff = dex.effectiveness(hit.move_type, list(hit.defender_types))
    predicted = gen3_hit_range(pset.level, hit.bp, attacker_stat(dex, pset, hit.physical), hit.defender_stat,
                               hit.physical, stab, eff)
    return _fits(predicted, observed_hp_loss(hit.defender_maxhp, hit.pct_before, hit.pct_after))


def fitting_spreads(dex, candidates: Sequence, hits: Sequence[Hit]) -> list:
    """The candidate sets consistent with every hit (all of them when ``hits`` is empty)."""
    return [c for c in candidates if all(spread_fits(dex, c, h) for h in hits)]
