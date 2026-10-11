"""Opponent bots for the web interface.

Bot protocol: ``team(dex, rules)`` then ``choose(observation, request) -> Action``.
``observation`` is ``engine.observe.observe(battle, side)`` — the bot must not
read the raw ``Battle``. Own team is complete; the opponent is start-of-game
``open_info`` plus anything already sent out, used or activated. Bots with
``needs_battle`` (the search bots) also get ``choose_in_battle(battle, side, request)``:
they copy and simulate the battle, but decide only from what their side can see.

Heuristic baselines live in ``heuristics/`` and are registered here.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import os
import random
from pathlib import Path

from engine import Action, Dex, PokemonSet, Request, random_team
from heuristics import GreedyBot, MaxDamageBot

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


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
    """The policy network from the original plan: imitate Greedy (behaviour cloning), then improve with PPO.

    Kept in the lobby for comparison: it never beat Greedy (44-49%), which is why the project moved to search with
    a learned position value (the Search Bot). Checkpoint: ``$RARECANDY_CHECKPOINT`` if set, else
    ``checkpoints/ppo/latest.pt`` (what train_ppo writes), else ``checkpoints/best/net.pt`` (exported by the removed
    distillation pipeline; still used if present). Available when PyTorch is installed and the checkpoint exists;
    PyTorch is only imported when the bot is used.
    """

    id = "trained"
    name = "Trained Bot"
    description = "The policy network from the original training plan (imitating Greedy, then PPO); weaker than Greedy."
    available = _Available()

    @staticmethod
    def checkpoint_path() -> Path:
        env = os.environ.get("RARECANDY_CHECKPOINT")
        if env:
            return Path(env)
        root = ROOT / "checkpoints"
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
    """The strongest bot: rollout search with a learned position value (battle_bot/search.py).

    At every decision it guesses the opponent's hidden information (everything its side has not seen is re-drawn,
    see battle_bot/determinize.py), plays Greedy's top candidate moves a few turns ahead in each guess, and scores
    where each line ends with the learned position value V (battle_bot/vq_net.py). Without PyTorch or the checkpoint
    it scores with the HP rule instead. The search needs the ``Battle`` object only to copy and simulate it
    (``needs_battle``; the room passes it to ``choose_in_battle``).

    Config: ``$RARECANDY_BOT`` or ``checkpoints/bot.json``, a JSON object of search specs; missing keys use
    ``DEFAULTS``::

        {"spec": "sharp:checkpoints/vq100k.pt", "deep_spec": "sharp_deep:checkpoints/vq100k.pt"}

    A spec is ``<preset>[@field=value,...][:checkpoint]`` (battle_bot.search.config_from_spec); a relative checkpoint
    path is resolved from the repo root. Privileged specs (``+priv``) are refused: they read hidden information.
    Measured in Phase C: ``sharp`` + vq100k wins 73.7% (random rules) and 86.8% (Gen 3 OU) against Greedy, and
    about 55% head-to-head against ``sharp`` with the HP rule.
    """

    id = "search"
    name = "Search Bot"
    description = ("Looks a few turns ahead in many guesses of your hidden information and scores each line with a "
                   "learned position value.")
    available = True
    needs_battle = True
    spec_key = "spec"
    DEFAULTS = {"spec": "sharp:checkpoints/vq100k.pt", "deep_spec": "sharp_deep:checkpoints/vq100k.pt"}
    search_failures = 0          # searches that raised and fell back to Greedy, all search bots in this process

    @staticmethod
    def root() -> Path:
        return ROOT

    @classmethod
    def config_path(cls) -> Path:
        env = os.environ.get("RARECANDY_BOT")
        return Path(env) if env else ROOT / "checkpoints" / "bot.json"

    @classmethod
    def load_config(cls) -> dict:
        config = dict(cls.DEFAULTS)
        path = cls.config_path()
        if path.exists():
            config.update(json.loads(path.read_text()))
        return config

    @classmethod
    def make_search_config(cls, spec: str):
        """(SearchConfig, leaf name) for a spec; the leaf falls back to the HP rule if the checkpoint can't be used."""
        from battle_bot.search import config_from_spec
        base, _, checkpoint = spec.partition(":")
        if "+priv" in base:
            raise ValueError(f"search spec {spec!r}: a privileged search reads hidden information")
        cfg = config_from_spec(base)
        if not checkpoint:
            return cfg, "HP rule"
        path = Path(checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists() or importlib.util.find_spec("torch") is None:
            log.warning("search bot: %s unavailable (missing file or PyTorch); scoring with the HP rule", path)
            return cfg, "HP rule (checkpoint unavailable)"
        try:
            cfg = dataclasses.replace(cfg, vq_path=str(path))
        except TypeError:                                    # SearchConfig is not a dataclass
            cfg.vq_path = str(path)
        return cfg, path.name

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.config = self.load_config()
        self.spec = self.config.get(self.spec_key) or self.config.get("spec") or "sharp"
        self.cfg, self.leaf = self.make_search_config(self.spec)
        self.dex: Dex | None = None
        self.rules = None

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        self.dex, self.rules = dex, rules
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
            action, _ = search_action(battle, side, self.cfg, seed=self.rng.randrange(2 ** 31))
            return action
        except Exception:                                    # a bug in the bot must not freeze the room
            SearchBot.search_failures += 1
            log.exception("search failed; playing Greedy's choice")
            from engine import observe
            return self.choose(observe(battle, side), request)


class DeepSearchBot(SearchBot):
    """The same bot with the larger look-ahead budget (``deep_spec``): slower, meant to be a little stronger."""

    id = "search_deep"
    name = "Search Bot (deep)"
    description = "The Search Bot with a larger look-ahead budget; takes longer to move."
    spec_key = "deep_spec"


# Lobby order.
BOTS = {b.id: b for b in (RandomBot, MaxDamageBot, GreedyBot, TrainedBot, SearchBot, DeepSearchBot)}


def bot_catalog() -> list[dict]:
    """What the lobby shows: one card per registered bot."""
    return [{"id": b.id, "name": b.name, "description": b.description, "available": getattr(b, "available", True)}
            for b in BOTS.values()]