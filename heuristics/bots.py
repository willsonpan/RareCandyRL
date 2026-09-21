"""Bot-protocol wrappers around ``heuristics.score``.

Protocol (same as ``web.bots.RandomBot``): ``team(dex, rules)`` first, then
``choose(observation, request) -> Action`` every decision. ``observation`` is
``engine.observe.observe(battle, side)``; the raw ``Battle`` is never passed in.
"""

from __future__ import annotations

import random

from engine import Action, Dex, PokemonSet, Request, random_team

from .score import Mode, pick


class HeuristicBot:
    """Random usage-based team; actions chosen by ``score.pick`` in ``mode``."""

    id = "heuristic"
    name = "Heuristic Bot"
    description = "Scores every legal action and picks the best."
    available = True
    mode: Mode = "greedy"

    def __init__(self, seed: int | None = None, mode: Mode | None = None):
        self.rng = random.Random(seed)
        if mode is not None:
            self.mode = mode
        self.dex: Dex | None = None
        self.rules = None

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        self.dex, self.rules = dex, rules
        return random_team(dex, rng=self.rng, rules=rules)

    def choose(self, observation: dict, request: Request) -> Action:
        if self.dex is None:
            raise RuntimeError("call team(dex, rules) before choose()")
        return pick(observation, request, self.dex, mode=self.mode, rng=self.rng, rules=self.rules)


class MaxDamageBot(HeuristicBot):
    id = "maxdamage"
    name = "Max Damage Bot"
    description = "Always uses the move expected to deal the most damage; only switches when forced."
    mode = "maxdamage"


class GreedyBot(HeuristicBot):
    id = "greedy"
    name = "Greedy Bot"
    description = "Rule-aware damage, KO odds, survival, and switch-in trades; never peeks at hidden state."
    mode = "greedy"
