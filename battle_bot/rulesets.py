"""The one definition of "random rules" that every collector and evaluator uses.

A sampled rule set (``Rules.sample``) has bag items switched off unless the action layout has bag-item slots
(``bag_item_kinds``): a network without those slots can not choose an item, so training on item rule sets would bias
its data and evaluating on them would hand the opponent a move the network can not answer. Search-only evaluations
use the same rule sets, so a search and a network are always measured on the same distribution.
"""

from __future__ import annotations

import random

from engine import Dex, Rules, random_team

REDRAW_STRIDE = 9_176_081          # seed offset between re-draws of a rule set that could not build a team
MAX_REDRAWS = 12


def sampled_rules(rng: random.Random, bag_item_kinds: int | None = None, v2: bool = False) -> Rules:
    """``Rules.sample(rng)``, with bag items off unless the action layout has bag-item slots. ``v2`` also draws R1-R8
    (the v2 rule list); the default is the v1 list, which draws exactly what it always drew."""
    rules = Rules.sample(rng, v2=v2)
    if rules["bag_items"] and not bag_item_kinds:
        rules = Rules(values={**rules.values, "bag_items": False})
    return rules


def game_rules(preset: str, random_share: float, key: int, bag_item_kinds: int | None = None,
               attempt: int = 0, v2: bool = False) -> Rules:
    """The rules of one game: ``preset``, or with probability ``random_share`` a sampled rule set.

    ``key`` identifies the game (the same key always gives the same rules, so both sides of a team pair play under the
    same rules); ``attempt`` re-draws when a sampled pool turns out too small to build a team."""
    rng = random.Random(key + REDRAW_STRIDE * attempt)
    if random_share <= 0 or rng.random() >= random_share:
        return Rules(preset=preset)
    return sampled_rules(rng, bag_item_kinds, v2=v2)


def setup_game(preset: str, random_share: float, key: int, team_seed: int,
               bag_item_kinds: int | None = None, v2: bool = False) -> tuple[Rules, Dex, list]:
    """(rules, dex, both teams) of one game. Teams come from ``random.Random(team_seed)``; a sampled rule set whose
    pool can not fill two teams is re-drawn (a preset that can not is a bug, and raises)."""
    for attempt in range(MAX_REDRAWS):
        rules = game_rules(preset, random_share, key, bag_item_kinds, attempt, v2=v2)
        dex = Dex.load(rules.gen, rules.chart)
        rng = random.Random(team_seed)
        try:
            teams = [random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules)]
        except Exception:
            if random_share <= 0:
                raise
            continue
        return rules, dex, teams
    raise RuntimeError(f"no sampled rule set could build two teams for game {key}")
