"""Bot-protocol wrapper around a trained ``BattleNet`` (web / eval).

Protocol matches ``web.bots`` / ``heuristics.bots``:
  ``team(dex, rules)`` then ``choose(observation, request) -> Action``.
Never pass a raw ``Battle`` in.
"""

from __future__ import annotations

import random
from typing import Any

from engine import Action, Dex, PokemonSet, Request, random_team

from .features import ActionIndexer, build_features
from .model import BattleNet


class LearnedBot:
    """Rule-conditioned neural policy for lobby / eval scripts.

    Important attrs:
      ``id``, ``name``, ``available``, ``net``, ``indexer``, ``dex``, ``rules``,
      ``deterministic``
    """

    id = "trained"
    name = "Trained Bot"
    description = "Rule-conditioned policy/value/belief net (battle_bot)."
    available = True

    def __init__(self, checkpoint: str | None = None, *, seed: int | None = None,
                 deterministic: bool = True) -> None:
        self.rng = random.Random(seed)
        self.deterministic = deterministic
        self.dex: Dex | None = None
        self.rules = None
        self.indexer: ActionIndexer | None = None
        self.net: BattleNet | None = None
        # Pseudo:
        #   if checkpoint: self.net = BattleNet.load(checkpoint)
        raise NotImplementedError("LearnedBot.__init__")

    def team(self, dex: Dex, rules: Any = None) -> list[PokemonSet]:
        """Sample a usage team; stash dex/rules/indexer for ``choose``.

        Pseudo:
          self.dex, self.rules = dex, rules
          self.indexer = ActionIndexer(dex, ...)
          return random_team(dex, rng=self.rng, rules=rules)
        """
        raise NotImplementedError("LearnedBot.team")

    def choose(self, observation: dict[str, Any], request: Request) -> Action:
        """Encode obs+rules, ``net.act``, map index -> ``Action``.

        Pseudo:
          assert self.net and self.indexer and self.dex
          feats = build_features(observation, request, self.dex, self.indexer,
                                 rules=self.rules or observation.get("rules"))
          idx, _, _, _ = self.net.act(feats.obs_vec, feats.rules_vec,
                                      feats.action_mask,
                                      deterministic=self.deterministic)
          return self.indexer.index_to_action(idx, request)
        """
        raise NotImplementedError("LearnedBot.choose")
