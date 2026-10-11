"""Deterministic cost counters for decision procedures (per process).

Wall-clock time depends on whatever else runs on the machine; these counts do not. qbench.py records, for every
procedure and position, how many of each unit one decision used:
    greedy    Greedy evaluations (base_action, the search's candidate scoring)
    step      Battle.step calls inside rollouts and exact look-aheads
    world     guessed worlds built (determinize, or the opponent filter)
    encode    positions encoded for the V network;  vq_batch: V network calls
    pf_like   opponent-filter likelihoods (one Greedy scoring each);  pf_draw: filter guesses drawn
profile_leaf.py measures microseconds per unit once on an idle machine, to turn counts into time.
"""

from __future__ import annotations

from collections import Counter

COUNTS: Counter = Counter()


def snapshot() -> dict[str, int]:
    return dict(COUNTS)


def since(before: dict[str, int]) -> dict[str, int]:
    """Counts added since ``snapshot()`` returned ``before``."""
    return {k: v - before.get(k, 0) for k, v in COUNTS.items() if v - before.get(k, 0)}