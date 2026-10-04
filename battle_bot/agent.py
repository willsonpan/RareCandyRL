"""Step 7 - ``LearnedBot``: the trained net behind the same bot protocol as the heuristic bots.

Protocol (``web/bots.py``, ``heuristics/bots.py``): ``team(dex, rules) -> list[PokemonSet]`` once per game, then
``choose(observation, request) -> Action`` for every decision. Never pass a ``Battle`` in.
"""

from __future__ import annotations

import random
from typing import Any

from engine import Action, Dex, PokemonSet, Request, random_team

from .features import ActionIndexer, build_features
from .model import BattleNet


class LearnedBot:
    """Neural battle bot for the lobby and the evaluation scripts.

    Attributes:
        id, name, description, available     shown in the lobby (web/bots.py catalogue)
        net        BattleNet loaded from a checkpoint
        indexer    ActionIndexer built for the dex in ``team``
        dex, rules set in ``team``
        deterministic  True: always the most likely action; False: sample from the policy
        rng        team sampling
    """

    id = "trained"
    name = "Trained Bot"
    description = "Rule-conditioned policy/value/belief net (battle_bot)."
    available = True

    def __init__(self, checkpoint: str | None = None, *, seed: int | None = None,
                 deterministic: bool = True) -> None:
        """Load the network.

        Pseudo-code:
            self.rng = random.Random(seed)
            self.deterministic = deterministic
            self.dex = self.rules = self.indexer = None
            self.net = BattleNet.load(checkpoint or DEFAULT_CHECKPOINT)       # e.g. "checkpoints/ppo/latest.pt"
            self.net.eval()

        Names:
            uses      BattleNet.load
            produces  self.net, self.rng, self.deterministic
        """
        self.rng = random.Random(seed)
        self.deterministic = deterministic
        self.dex: Dex | None = None
        self.rules = None
        self.indexer: ActionIndexer | None = None
        self.net: BattleNet | None = None
        raise NotImplementedError("LearnedBot.__init__")

    def team(self, dex: Dex, rules: Any = None) -> list[PokemonSet]:
        """Pick a team for this game and remember the dex / rules for ``choose``.

        Pseudo-code:
            self.dex, self.rules = dex, rules
            self.indexer = ActionIndexer(dex)          # same layout as in training
            return random_team(dex, rng=self.rng, rules=rules)       # later: a learned team selector

        Names:
            uses      ActionIndexer, random_team
            produces  self.dex, self.rules, self.indexer, the team
        """
        raise NotImplementedError("LearnedBot.team")

    def choose(self, observation: dict[str, Any], request: Request) -> Action:
        """Encode the decision, run the net, return the chosen legal ``Action``.

        Pseudo-code:
            feats = build_features(observation, request, self.dex, self.indexer,
                                   rules=self.rules or observation["rules"])
            index, _, _, _ = self.net.act(feats.obs_vec, feats.rules_vec, feats.action_mask,
                                          deterministic=self.deterministic)
            return self.indexer.index_to_action(index, request)

        Names:
            uses      features.build_features, BattleNet.act, ActionIndexer.index_to_action
            produces  Action (always one of request.actions)
        """
        raise NotImplementedError("LearnedBot.choose")
