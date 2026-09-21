"""Opponent bots for the web interface.

Bot protocol: ``team(dex, rules)`` then ``choose(observation, request) -> Action``.
``observation`` is ``engine.observe.observe(battle, side)`` — the bot must not
read the raw ``Battle``. Own team is complete; the opponent is start-of-game
``open_info`` plus anything already sent out, used or activated.

Heuristic baselines live in ``heuristics/`` and are registered here.
"""

from __future__ import annotations

import random

from engine import Action, Dex, PokemonSet, Request, random_team
from heuristics import GreedyBot, MaxDamageBot


class RandomBot:
    id = "random"
    name = "Random Bot"
    description = "Random team, random legal move or switch every turn."
    available = True

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        return random_team(dex, rng=self.rng, rules=rules)

    def choose(self, observation: dict, request: Request) -> Action:
        return self.rng.choice(request.actions)


class TrainedBot:
    id = "trained"
    name = "Trained Bot"
    description = "Plays with a trained policy. Not available yet."
    available = False

    def __init__(self, seed: int | None = None):
        raise NotImplementedError("No trained policy has been integrated yet.")


# Lobby order.
BOTS = {b.id: b for b in (RandomBot, MaxDamageBot, GreedyBot, TrainedBot)}


def bot_catalog() -> list[dict]:
    """What the lobby shows: one card per registered bot."""
    return [{"id": b.id, "name": b.name, "description": b.description, "available": getattr(b, "available", True)}
            for b in BOTS.values()]
