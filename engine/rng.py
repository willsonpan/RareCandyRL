"""Seeded random number generator with Showdown-like helpers."""

from __future__ import annotations

import random
from typing import Sequence, TypeVar

T = TypeVar("T")


class BattleRNG:
    def __init__(self, seed: int | None = None):
        self._r = random.Random(seed)
        self.seed = seed

    def chance(self, numerator: int | float, denominator: int | float = 1) -> bool:
        """True with probability numerator/denominator."""
        if numerator <= 0:
            return False
        if numerator >= denominator:
            return True
        return self._r.random() * denominator < numerator

    def range(self, lo: int, hi: int) -> int:
        """Integer in [lo, hi) like Showdown's ``this.random(lo, hi)``."""
        return self._r.randrange(lo, hi)

    def randint(self, lo: int, hi: int) -> int:
        """Integer in [lo, hi] inclusive."""
        return self._r.randint(lo, hi)

    def sample(self, seq: Sequence[T]) -> T:
        return seq[self._r.randrange(len(seq))]

    def shuffle(self, lst: list) -> None:
        self._r.shuffle(lst)

    def damage_roll(self, base: int) -> int:
        """Gen 3 randomizer: floor(base * (100 - r) / 100), r in 0..15."""
        return (base * (100 - self._r.randrange(16))) // 100
