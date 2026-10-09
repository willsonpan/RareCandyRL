"""Opponent bots for the web interface.

Bot protocol: ``team(dex, rules)`` then ``choose(observation, request) -> Action``.
``observation`` is ``engine.observe.observe(battle, side)`` — the bot must not
read the raw ``Battle``. Own team is complete; the opponent is start-of-game
``open_info`` plus anything already sent out, used or activated.

Heuristic baselines live in ``heuristics/`` and are registered here.
"""

from __future__ import annotations

import importlib.util
import os
import random
from pathlib import Path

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


class _Available:
    """Class-level ``available`` that is re-checked on every access (a checkpoint may appear while running)."""

    def __get__(self, obj, owner):
        return owner.is_available()


class TrainedBot:
    """The learned battle bot (battle_bot.LearnedBot) behind the lobby's protocol.

    Checkpoint: ``$RARECANDY_CHECKPOINT`` if set, else ``checkpoints/ppo/latest.pt`` (what train_ppo writes), else
    ``checkpoints/best/net.pt`` (what ``python -m battle_bot.pipeline`` exports).
    Available when PyTorch is installed and the checkpoint exists; PyTorch is only imported when the bot is used.
    """

    id = "trained"
    name = "Trained Bot"
    description = "Plays with the trained policy network (battle_bot)."
    available = _Available()

    @staticmethod
    def checkpoint_path() -> Path:
        env = os.environ.get("RARECANDY_CHECKPOINT")
        if env:
            return Path(env)
        root = Path(__file__).resolve().parents[1] / "checkpoints"
        latest, exported = root / "ppo" / "latest.pt", root / "best" / "net.pt"
        return exported if exported.exists() and not latest.exists() else latest

    @classmethod
    def is_available(cls) -> bool:
        return importlib.util.find_spec("torch") is not None and cls.checkpoint_path().exists()

    def __init__(self, seed: int | None = None):
        from battle_bot.agent import LearnedBot          # imported lazily: the server runs without PyTorch
        self._bot = LearnedBot(str(self.checkpoint_path()), seed=seed, deterministic=True)

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        return self._bot.team(dex, rules)

    def choose(self, observation: dict, request: Request) -> Action:
        return self._bot.choose(observation, request)


class SearchBot:
    """Trained pieces + rollout search: the strongest bot (battle_bot/search.py).

    At every decision it guesses the opponent's hidden information (everything the bot has not seen is re-drawn, see
    battle_bot/determinize.py), plays each of Greedy's top candidate moves a few turns ahead in every guess, and judges
    where each ends up - by the HP rule, or a learned position value if the pipeline's Phase 1 gate approved one. The
    trained network, when there is one, joins in as ``overrides.policy_role`` says (the default move and our side
    inside the look-ahead, or just one more candidate). Only the opponent's visible information decides the move: the
    search needs the ``Battle`` object only to copy and simulate it (``needs_battle``; the room passes it to
    ``choose_in_battle``).

    Config: ``$RARECANDY_BOT`` or ``checkpoints/best/bot.json`` (written by ``python -m battle_bot.pipeline``)::

        {"preset": "sharp", "deep_preset": "sharp_deep", "value": "",
         "policy_checkpoint": "checkpoints/best/net.pt", "overrides": {"policy_role": "proposer"}}

    Without the file it plays the ``sharp`` preset with the HP rule: the strongest search measured (Phase 1 found no
    learned judge that beats the HP rule).
    """

    id = "search"
    name = "Search Bot"
    description = "Looks a few turns ahead in many guesses of your hidden information, over Greedy's six best moves."
    available = True
    needs_battle = True
    preset_key = "preset"

    @staticmethod
    def root() -> Path:
        return Path(__file__).resolve().parents[1]

    @classmethod
    def config_path(cls) -> Path:
        env = os.environ.get("RARECANDY_BOT")
        return Path(env) if env else cls.root() / "checkpoints" / "best" / "bot.json"

    @classmethod
    def load_config(cls) -> dict:
        import json
        path = cls.config_path()
        if path.exists():
            return json.loads(path.read_text())
        return {"preset": "sharp", "deep_preset": "sharp_deep", "value": "", "policy_checkpoint": None, "overrides": {}}

    def _path(self, value: str | None) -> str:
        if not value:
            return ""
        p = Path(value)
        return str(p if p.is_absolute() else self.root() / p)

    def __init__(self, seed: int | None = None):
        from battle_bot.search import make_config
        self.rng = random.Random(seed)
        self.config = self.load_config()
        preset = self.config.get(self.preset_key) or self.config.get("preset", "fast")
        self.cfg = make_config(preset, value_path=self._path(self.config.get("value")), **(self.config.get("overrides") or {}))
        self.dex: Dex | None = None
        self.rules = None
        self.own_policy = None

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        self.dex, self.rules = dex, rules
        checkpoint = self._path(self.config.get("policy_checkpoint"))
        if checkpoint and Path(checkpoint).exists() and importlib.util.find_spec("torch") is not None:
            from battle_bot.collect_search import own_policy_from      # the trained network plays our side in the look-ahead
            self.own_policy = own_policy_from(checkpoint, dex, rules, self.rng.randrange(2 ** 31))
        return random_team(dex, rng=self.rng, rules=rules)

    def choose(self, observation: dict, request: Request) -> Action:
        """Without the battle there is nothing to simulate: play Greedy's choice."""
        if self.dex is None:
            raise RuntimeError("call team(dex, rules) before choose()")
        from heuristics.score import pick
        return pick(observation, request, self.dex, mode="greedy", rng=self.rng, rules=self.rules)

    def choose_in_battle(self, battle, side: int, request: Request) -> Action:
        from battle_bot.search import search_action
        try:
            action, _ = search_action(battle, side, self.cfg, seed=self.rng.randrange(2 ** 31), rng=self.rng,
                                      own_policy=self.own_policy)
            return action
        except Exception:                                                # a bug in the bot must not freeze the room
            import logging
            logging.getLogger(__name__).exception("search failed; playing Greedy's choice")
            from engine import observe
            return self.choose(observe(battle, side), request)


class DeepSearchBot(SearchBot):
    """The same bot with the deeper add-on budget (``deep_preset``): slower, a little stronger."""

    id = "search_deep"
    name = "Search Bot (deep)"
    description = "The Search Bot with a larger look-ahead budget; takes longer to move."
    preset_key = "deep_preset"


# Lobby order.
BOTS = {b.id: b for b in (RandomBot, MaxDamageBot, GreedyBot, TrainedBot, SearchBot, DeepSearchBot)}


def bot_catalog() -> list[dict]:
    """What the lobby shows: one card per registered bot."""
    return [{"id": b.id, "name": b.name, "description": b.description, "available": getattr(b, "available", True)}
            for b in BOTS.values()]
