"""Step 7 - LearnedBot: the trained net behind the same bot protocol as the heuristic bots.

Protocol (see web/bots.py and heuristics/bots.py): ``team(dex, rules)`` once per game, then
``choose(observation, request) -> Action`` for each decision. Never give it the Battle.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from engine import Action, Dex, PokemonSet, Request, random_team

from .features import MAX_MOVES, MAX_TEAM, OBS_DIM, ActionIndexer, build_features
from .model import BattleNet

# where PPOTrainer.train writes its newest checkpoint (repo root / checkpoints / ppo / latest.pt)
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "ppo" / "latest.pt"


class LearnedBot:
    """Neural battle bot for the lobby and the evaluation scripts.

    Attributes: id / name / description / available (shown in the lobby), net, indexer, dex, rules,
    deterministic (always the top action, or sample), rng (team drawing).
    """

    id = "trained"
    name = "Trained Bot"
    description = "Rule-conditioned policy/value/belief net (battle_bot)."
    available = DEFAULT_CHECKPOINT.exists()          # the lobby greys the bot out until a checkpoint exists

    def __init__(self, checkpoint: str | None = None, *, seed: int | None = None,
                 deterministic: bool = True) -> None:
        """Load the net (``checkpoint`` or the default path) in evaluation mode."""
        self.rng = random.Random(seed)
        self.deterministic = deterministic
        path = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        if not path.exists():
            raise FileNotFoundError(f"no battle_bot checkpoint at {path}; train one or pass checkpoint=...")
        self.net = BattleNet.load(str(path), map_location="cpu")
        if self.net.config["obs_dim"] != OBS_DIM:
            raise ValueError(f"{path} was trained with {self.net.config['obs_dim']} observation numbers but "
                             f"features.py now gives {OBS_DIM}; collect the teacher data and clone again")
        self.net.eval()
        self.dex: Dex | None = None
        self.rules: Any = None
        self.indexer: ActionIndexer | None = None

    def team(self, dex: Dex, rules: Any = None) -> list[PokemonSet]:
        """Remember dex / rules, build the action layout the net was trained with, return a random team."""
        self.dex, self.rules = dex, rules
        n_actions = self.net.config["n_actions"]
        base = ActionIndexer(dex, max_moves=MAX_MOVES, max_team=MAX_TEAM).n_actions
        kinds = (n_actions - base) // MAX_TEAM                    # bag-item kinds the trained layout has
        self.indexer = ActionIndexer(dex, max_moves=MAX_MOVES, max_team=MAX_TEAM,
                                     max_bag_item_kinds=kinds or None)
        if self.indexer.n_actions != n_actions:
            raise ValueError(f"checkpoint has {n_actions} actions, which no ActionIndexer layout with "
                             f"max_moves={MAX_MOVES}, max_team={MAX_TEAM} produces")
        return random_team(dex, rng=self.rng, rules=rules)

    def choose(self, observation: dict[str, Any], request: Request) -> Action:
        """Encode the decision, run the net, return the matching legal Action."""
        if self.indexer is None:
            raise RuntimeError("call team(dex, rules) before choose()")
        f = build_features(observation, request, self.dex, self.indexer, self.rules)
        index, *_ = self.net.act(f.obs_vec, f.rules_vec, f.action_mask, deterministic=self.deterministic)
        return self.indexer.index_to_action(index, request)