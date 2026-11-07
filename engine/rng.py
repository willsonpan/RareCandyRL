"""Seeded random number generator with Showdown-like helpers."""

from __future__ import annotations

import random
from typing import Any, Callable, Sequence, TypeVar

T = TypeVar("T")


def speed_sort(items: Sequence[T], key: Callable[[T], Any], rng: "BattleRNG") -> list[T]:
    """Pokemon Showdown's ``Battle.speedSort`` (sim/battle.ts): a selection sort by *key* (lowest first) that
    shuffles each run of exact ties with *rng* (Fisher-Yates from the front, ``PRNG.shuffle``).

    The algorithm, not only the distribution, is Showdown's: the selection sort's swaps move the unsorted items
    around before each tied run is shuffled, so a stable sort followed by a shuffle permutes the same draw into a
    different order (Showdown differential case gen3ou 1984: two equal-Speed Toxic handlers at the end of a turn).
    With an unpinned RNG both give a uniformly random order of each tied run.
    """
    lst = list(items)
    keys = [key(x) for x in lst]
    done = 0
    while done + 1 < len(lst):
        nxt = [done]
        for i in range(done + 1, len(lst)):
            if keys[i] < keys[nxt[0]]:
                nxt = [i]
            elif keys[i] == keys[nxt[0]]:
                nxt.append(i)
        for k, idx in enumerate(nxt):           # increasing indexes: an earlier swap never disturbs a later one
            if idx != done + k:
                lst[done + k], lst[idx] = lst[idx], lst[done + k]
                keys[done + k], keys[idx] = keys[idx], keys[done + k]
        if len(nxt) > 1:
            group = lst[done:done + len(nxt)]
            rng.shuffle(group)
            lst[done:done + len(nxt)] = group
        done += len(nxt)
    return lst


def insert_order(items: Sequence[T], key: Callable[[T], Any], rng: "BattleRNG") -> list[T]:
    """Pokemon Showdown's ``BattleQueue.insertChoice`` applied to *items* in turn: each goes before the first queued
    one it beats (lower *key*), at a random position among those it ties with (``random(first, last + 1)``).

    Showdown queues the leads' entry effects (runSwitch) this way at the start of a battle, so a speed tie there is
    resolved by this insertion, not by ``speed_sort``'s shuffle: with the same draw the two give opposite orders
    (--observe pass: which of two mirror Sand Streams sets the weather)."""
    out: list[T] = []
    keys: list[Any] = []
    for x in items:
        k = key(x)
        first = next((i for i, kk in enumerate(keys) if k <= kk), None)
        if first is None:
            out.append(x)
            keys.append(k)
            continue
        last = next((i for i, kk in enumerate(keys) if k < kk), len(keys))
        idx = first if first == last else rng.range(first, last + 1)
        out.insert(idx, x)
        keys.insert(idx, k)
    return out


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
