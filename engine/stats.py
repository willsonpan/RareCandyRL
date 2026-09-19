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
    """Gen 1-2 formula with DVs (0-15) and maxed stat experience (65535 -> +64)."""
    if hp and base == 1:
        return 1
    raw = (((base + dv) * 2 + 64) * level) // 100
    return raw + level + 10 if hp else raw + 5


def apply_stage(stat: int, stage: int) -> int:
    stage = max(-6, min(6, stage))
    return (stat * STAGE_NUM[stage + 6]) // STAGE_DEN[stage + 6]


def modify(value: int, multiplier: float) -> int:
    """Showdown's ``modify``: multiply with a 4096-based modifier, rounding half down."""
    m = int(round(multiplier * 4096))
    return (value * m + 2048 - 1) // 4096


def clamp_int(value: int, lo: int | None = None, hi: int | None = None) -> int:
    if lo is not None and value < lo:
        return lo
    if hi is not None and value > hi:
        return hi
    return value
