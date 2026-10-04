"""Stat formulas (gen 3)."""

from __future__ import annotations

# Stage multipliers for atk/def/spa/spd/spe, index = stage + 6
STAGE_NUM = (2, 2, 2, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8)
STAGE_DEN = (8, 7, 6, 5, 4, 3, 2, 2, 2, 2, 2, 2, 2)
# Accuracy / evasion stage table (Showdown boostTable)
ACC_TABLE = (1.0, 4 / 3, 5 / 3, 2.0, 7 / 3, 8 / 3, 3.0)


def calc_hp(base: int, iv: int, ev: int, level: int) -> int:
    if base == 1:  # Shedinja
        return 1
    return ((2 * base + iv + ev // 4) * level) // 100 + level + 10


def calc_stat(base: int, iv: int, ev: int, level: int, nature_mult: float) -> int:
    raw = ((2 * base + iv + ev // 4) * level) // 100 + 5
    return int(raw * nature_mult)


def calc_stat_dv(base: int, dv: int, level: int, hp: bool = False) -> int:
    """Gen 1-2 formula with DVs (0-15) and maxed stat experience.

    The cartridge adds floor(min(255, ceil(sqrt(stat exp))) / 4): 65535 stat experience gives sqrt -> 256, capped
    at 255, so +63 (Showdown: EVs 255 -> 63, with DVs stored as even IVs)."""
    if hp and base == 1:
        return 1
    raw = (((base + dv) * 2 + 63) * level) // 100
    return raw + level + 10 if hp else raw + 5


def apply_stage(stat: int, stage: int) -> int:
    stage = max(-6, min(6, stage))
    return (stat * STAGE_NUM[stage + 6]) // STAGE_DEN[stage + 6]


def modifier_4096(multiplier) -> int:
    """Showdown's fixed-point modifier: ``trunc(numerator * 4096 / denominator)``.

    *multiplier* is a number or a ``(numerator, denominator)`` pair.  Truncation matters:
    x1.1 is 4505/4096 (not 4506), which is what Showdown's type items use.
    """
    if isinstance(multiplier, tuple):
        num, den = multiplier
        return (num * 4096) // den
    return int(multiplier * 4096)


def chain_modifiers(previous: int, nxt: int) -> int:
    """Showdown's ``chainModify``: fold two 4096-based modifiers into one."""
    return (previous * nxt + 2048) >> 12


def apply_modifier(value: int, modifier: int) -> int:
    """Apply a 4096-based modifier to *value*, rounding half down (Showdown ``modify``)."""
    return (value * modifier + 2048 - 1) // 4096


def modify(value: int, multiplier) -> int:
    """Showdown's ``modify``: multiply with a truncated 4096-based modifier, rounding half down."""
    return apply_modifier(value, modifier_4096(multiplier))


def clamp_int(value: int, lo: int | None = None, hi: int | None = None) -> int:
    if lo is not None and value < lo:
        return lo
    if hi is not None and value > hi:
        return hi
    return value
