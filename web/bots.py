"""Opponent bots for the web interface.

A bot is anything with ``choose(battle, side) -> Action`` and a ``team(dex, rng)``
method.  ``TrainedBot`` is a placeholder until a trained policy exists.
"""

from __future__ import annotations

import random

from engine import Action, Battle, Dex, PokemonSet, random_team


class RandomBot:
    id = "random"
    name = "Random Bot"
    description = "Random team, random legal move or switch every turn."

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        return random_team(dex, rng=self.rng, rules=rules)

    def choose(self, battle: Battle, side: int) -> Action:
        req = battle.request(side)
        return self.rng.choice(req.actions)


class TrainedBot:
    id = "trained"
    name = "Trained Bot"
    description = "Plays with a trained policy. Not available yet."
    available = False

    def __init__(self, seed: int | None = None):
        raise NotImplementedError("No trained policy has been integrated yet.")


BOTS = {RandomBot.id: RandomBot, TrainedBot.id: TrainedBot}
