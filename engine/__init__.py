"""Gen 3 singles battle engine (rules core / simulator).

Public entry points:

    from engine import Dex, Battle, PokemonSet, Action, observe

    dex = Dex.load()
    battle = Battle(dex, team_a, team_b, seed=1)
    battle.start()
    while not battle.ended:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind != "wait":
                obs = observe(battle, side)         # never read the raw Battle from a policy
                choices[side] = req.actions[0]      # or a policy's choice given obs + req
        battle.step(choices)

No model / interface code lives here; this package only implements how a
battle works: legal actions, turn order, damage, statuses, abilities, items,
and the Smogon [Gen 3] OU clauses that affect play (Sleep/Freeze Clause).
Mechanics follow Pokemon Showdown's ``mods/gen3`` implementation, which is kept
under ``data/raw/showdown/data/mods/gen3`` as the reference.
"""

from .actions import Action, Request
from .battle import Battle
from .dex import Dex
from .observe import observe
from .rules import PRESETS, Rules
from .state import PokemonSet
from .team import TeamValidationError, random_set, random_team, validate_team

__all__ = [
    "Action",
    "Battle",
    "Dex",
    "PRESETS",
    "PokemonSet",
    "Request",
    "Rules",
    "TeamValidationError",
    "observe",
    "random_set",
    "random_team",
    "validate_team",
]
