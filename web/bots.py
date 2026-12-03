"""Opponent bots for the web interface.

Bot protocol: ``team(dex, rules)`` then ``choose(observation, request) -> Action``.
``observation`` is ``engine.observe.observe(battle, side)`` — the bot must not
read the raw ``Battle``. Own team is complete; the opponent is start-of-game
``open_info`` plus anything already sent out, used or activated. Bots with
``needs_battle`` (the search bots) also get ``choose_in_battle(battle, side, request)``:
they copy and simulate the battle, but decide only from what their side can see.

Lobby order: Random, Max Damage, Greedy, Search Bot (rollout search, nothing learned), Trained Search Bot (the
same search with a trained position judge), Frozen Bot (the final research bot: the search plus the opponent belief and
the learned opponent model), and Kakuna (imitation), a stand-in for Metamon's Kakuna agent. The policy network of the original plan (behaviour cloning + PPO,
``battle_bot.agent.LearnedBot``) is no longer listed: it never beat Greedy, and its code stays in ``battle_bot/``
for comparison.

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


class SearchBot:
    """Rollout search, algorithm only (battle_bot/search.py): nothing in it is learned.

    At every decision it guesses the opponent's hidden information (everything its side has not seen is re-drawn,
    see battle_bot/determinize.py), plays Greedy's best candidate moves a few turns ahead in each guess, and judges
    where each line ends by remaining HP (the HP rule). It needs the ``Battle`` object only to copy and simulate it
    (``needs_battle``; the room passes it to ``choose_in_battle``) and decides only from what its side can see.

    Config: ``$RARECANDY_BOT`` or ``checkpoints/bot.json``, a JSON object mapping bot ids to search specs; a missing
    entry uses the class's ``DEFAULT_SPEC``::

        {"search": "sharp", "search_trained": "sharp:checkpoints/vq100k.pt"}

    A spec is ``<preset>[@field=value,...][:checkpoint]`` (battle_bot.search.config_from_spec); a relative checkpoint
    path is resolved from the repo root. This bot ignores a checkpoint, so it stays learning-free. Privileged specs
    (``+priv``) are refused: they read hidden information.
        exists, so it never quietly plays as the Search Bot. Measured with random teams: ``sharp`` + vq100k wins 73.7%
    (random rules) and 86.8% ([Gen 3] OU) against Greedy, and about 55% head-to-head against the Search Bot.

    It brings the team model's team (heuristics.select.ModelSelector) when that model is available, and a random team
    otherwise (logged); ``TEAM_FROM_MODEL = False`` switches back to random teams. With the model's teams it won 92.1%
    against Greedy with random teams, vs 82.5% with random teams of its own (400 paired seeds, half OU and half random
    rules: +9.6 +- 3.5 points; gen 1 mechanics -4.4 +- 9.9, not significant).
    """

    id = "search"
    name = "Search Bot"
    description = ("Plans by simulation, with nothing learned: tries Greedy's best moves a few turns ahead in many "
                   "guesses of your hidden team and judges each outcome by remaining HP.")
    available = True
    needs_battle = True
    learned = False
    DEFAULT_SPEC = "sharp"
    search_failures = 0          # searches that raised and fell back to Greedy, all search bots in this process
    team_source = "random"

    @staticmethod
    def root() -> Path:
        return ROOT

    @classmethod
    def config_path(cls) -> Path:
        env = os.environ.get("RARECANDY_BOT")
        return Path(env) if env else ROOT / "checkpoints" / "bot.json"

    @classmethod
    def configured_spec(cls) -> str:
        """This bot's search spec: its entry (keyed by bot id) in the config file, else ``DEFAULT_SPEC``."""
        path = cls.config_path()
        if path.exists():
            try:
                value = json.loads(path.read_text()).get(cls.id)
            except (OSError, ValueError, AttributeError):
                log.exception("search bots: cannot read %s; using the default specs", path)
                value = None
            if value:
                return value
        return cls.DEFAULT_SPEC

    @staticmethod
    def checkpoint_of(spec: str) -> Path | None:
        """The checkpoint named after the first ':' of a spec, resolved from the repo root; None if there is none."""
        from battle_bot.spec_split import split_spec
        _, _, checkpoint = split_spec(spec)
        if not checkpoint:
            return None
        path = Path(checkpoint)
        return path if path.is_absolute() else ROOT / path

    @classmethod
    def make_search_config(cls, spec: str):
        """(SearchConfig, leaf name) for a spec. The leaf is the HP rule unless this bot is ``learned`` and the
        spec's checkpoint can be used."""
        from battle_bot.search import config_from_spec
        from battle_bot.spec_split import split_spec
        base = split_spec(spec)[0]
        if "+priv" in base:
            raise ValueError(f"search spec {spec!r}: a privileged search reads hidden information")
        cfg = config_from_spec(base)
        path = cls.checkpoint_of(spec)
        if path is None:
            return cfg, "HP rule"
        if not cls.learned:
            log.warning("%s plays without learned parts; ignoring checkpoint %s", cls.name, path)
            return cfg, "HP rule"
        if not path.exists() or importlib.util.find_spec("torch") is None:
            log.warning("%s: %s unavailable (missing file or PyTorch); scoring with the HP rule", cls.name, path)
            return cfg, "HP rule (checkpoint unavailable)"
        try:
            cfg = dataclasses.replace(cfg, vq_path=str(path))
        except TypeError:                                    # SearchConfig is not a dataclass
            cfg.vq_path = str(path)
        return cfg, path.name

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.spec = self.configured_spec()
        self.cfg, self.leaf = self.make_search_config(self.spec)
        self.dex: Dex | None = None
        self.rules = None

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        """A random usage-based team: the learning-free bot brings nothing learned."""
        self.dex, self.rules = dex, rules
        self.team_source = "random"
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


class TrainedSearchBot(SearchBot):
    """The same search with a trained judge: line ends are scored by the position value V (battle_bot/vq_net.py).

    V is a neural network trained on 100,000 games (checkpoints/vq100k.pt); a newer network replaces it once it
    beats this one in paired games. Listed as available only when PyTorch is installed and the checkpoint in its spec
    exists, so it never quietly plays as the Search Bot. Measured: ``sharp`` + vq100k wins 73.7% (random rules) and
    86.8% ([Gen 3] OU) against Greedy, and about 55% head-to-head against the Search Bot.

    It brings the team model's team (heuristics.select.ModelSelector) when that model is available, and a random team
    otherwise (logged); ``TEAM_FROM_MODEL = False`` switches back to random teams.

        Against the Search Bot exactly as both appear in the lobby (its model team vs the Search Bot's random team) it
    won 74.1% +- 3.4 over 400 paired seeds; with a random team of its own it won 57.1% +- 3.9 (V alone).
    """

    id = "search_trained"
    name = "Trained Search Bot"
    description = ("The same planning, with each outcome judged by a neural network trained on 100,000 games, and a "
                   "team chosen by a second network trained on 200,000 games. The strongest bot.")
    available = _Available()
    learned = True
    DEFAULT_SPEC = "sharp:checkpoints/vq100k.pt"
    TEAM_FROM_MODEL = True

    @classmethod
    def is_available(cls) -> bool:
        if importlib.util.find_spec("torch") is None:
            return False
        path = cls.checkpoint_of(cls.configured_spec())
        return path is not None and path.exists()

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        self.dex, self.rules = dex, rules
        if self.TEAM_FROM_MODEL:
            from heuristics.select import ModelSelector
            if ModelSelector.available:
                try:
                    team = ModelSelector().build(dex, rules, self.rng)
                    self.team_source = "model"
                    return team
                except ValueError:
                    log.exception("%s: the team model failed; bringing a random team", self.name)
            else:
                log.warning("%s: team model unavailable (PyTorch or checkpoints/team_v1.pt); bringing a random team",
                            self.name)
        self.team_source = "random"
        return random_team(dex, rng=self.rng, rules=rules)


FROZEN_SPEC = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"


class FrozenBot(TrainedSearchBot):
    """The final frozen bot of the research (README, section 16): the rollout search with an adaptive belief over the
    opponent's type, the learned opponent model ``opp_v2``, the value network V100k at the leaves and forced rollout
    switches, and the team model's team. The spec can be overridden by the ``frozen`` entry of the bot config.

    Measured: 81.5% against Greedy and 25.0% against Kakuna on a real Showdown server (200 battles each); 31.9% against
    Kakuna on fixed rules and 45.9% on random rules on the 1,500-pair bench. Listed only when PyTorch and its checkpoints
    are present. A search that raises falls back to Greedy for that decision (counted in ``search_failures``).
    """

    id = "frozen"
    name = "Frozen Bot (final)"
    description = ("The final research bot: the planning of the Trained Search Bot, plus a running guess of what kind "
                   "of player you are and a model of how opponents choose moves. Beats Greedy about 80% of the time.")
    available = _Available()
    learned = True
    DEFAULT_SPEC = FROZEN_SPEC
    CHECKPOINTS = ("checkpoints/opp_v2.pt", "checkpoints/vq100k.pt")

    @classmethod
    def is_available(cls) -> bool:
        if importlib.util.find_spec("torch") is None:
            return False
        return all((ROOT / c).exists() for c in cls.CHECKPOINTS)

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.spec = self.configured_spec()
        self.leaf = "V100k (adaptive)"
        self.dex: Dex | None = None
        self.rules = None
        self.policy = None
        self.step = 0
        self._battle_id = None

    def choose_in_battle(self, battle, side: int, request: Request) -> Action:
        if self.policy is None or id(battle) != self._battle_id:
            from battle_bot.h2h import make_bot
            self.policy = make_bot(self.spec, battle.dex, battle.rules, self.rng.randrange(2 ** 31))
            self._battle_id, self.step = id(battle), 0
        try:
            action = self.policy(battle, side, self.step)
            self.step += 1
            if action is not None:
                return action
        except Exception:                                    # a bug in the bot must not freeze the room
            SearchBot.search_failures += 1
            log.exception("%s: search failed; playing Greedy's choice", self.name)
        from engine import observe
        return self.choose(observe(battle, side), request)


class KakunaLikeBot:
    """A stand-in for Kakuna, Metamon's strongest public agent, which itself only plays through the Showdown protocol.

    It plays by the learned opponent model ``opp_v2`` (battle_bot/opp_model.py LearnedPlayer), a network trained on
    Kakuna's decisions in our bench games: it samples from that distribution, as Kakuna samples its actions. On those
    games it matches Kakuna's actual move about half the time (top-1 49.2%), so it is an imitation, not Kakuna. It brings a
    team from Kakuna's evaluation team set (Metamon's ``competitive_rc``) when one is legal under the rules, and a random
    team otherwise. Listed only when PyTorch and the checkpoint are present.
    """

    id = "kakuna_like"
    name = "Kakuna (imitation)"
    description = ("A stand-in for Kakuna, Metamon's strongest public agent: a network trained on Kakuna's moves picks "
                   "its actions, and it brings a team from Kakuna's own team set. It imitates Kakuna; it is not Kakuna.")
    available = _Available()
    needs_battle = True
    learned = True
    MODEL = "checkpoints/opp_v2.pt"
    TEAM_SET = "competitive_rc"
    team_source = "random"

    @classmethod
    def is_available(cls) -> bool:
        return importlib.util.find_spec("torch") is not None and (ROOT / cls.MODEL).exists()

    def __init__(self, seed: int | None = None):
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.rng = random.Random(self.seed)
        self.player = None
        self.step = 0
        self._battle_id = None
        self.dex: Dex | None = None
        self.rules = None

    def team(self, dex: Dex, rules=None) -> list[PokemonSet]:
        self.dex, self.rules = dex, rules
        os.environ.setdefault("METAMON_CACHE_DIR", str(ROOT / "metamon_cache"))
        try:
            from bridge.rule_sweep import set_team
            team, _ = set_team(self.TEAM_SET, dex, rules, f"web-{self.seed}")
            if team:
                self.team_source = self.TEAM_SET
                return team
        except Exception:                                    # no team set on this machine, or not for these rules
            log.exception("%s: no team from %s; bringing a random team", self.name, self.TEAM_SET)
        self.team_source = "random"
        return random_team(dex, rng=self.rng, rules=rules)

    def choose(self, observation: dict, request: Request) -> Action:
        """Without the battle the model has nothing to read: play Greedy's choice."""
        from heuristics.score import pick
        return pick(observation, request, self.dex, mode="greedy", rng=self.rng, rules=self.rules)

    def choose_in_battle(self, battle, side: int, request: Request) -> Action:
        if self.player is None or id(battle) != self._battle_id:
            from battle_bot.opp_model import LearnedPlayer
            self.player = LearnedPlayer(str(ROOT / self.MODEL), 1.0, self.rng.randrange(2 ** 31))
            self._battle_id, self.step = id(battle), 0
        try:
            action = self.player(battle, side, self.step)
            self.step += 1
            if action is not None:
                return action
        except Exception:                                    # a bug in the bot must not freeze the room
            log.exception("%s: the model failed; playing Greedy's choice", self.name)
        from engine import observe
        return self.choose(observe(battle, side), request)

BOTS = {b.id: b for b in (RandomBot, MaxDamageBot, GreedyBot, SearchBot, TrainedSearchBot, FrozenBot, KakunaLikeBot)}


def bot_catalog() -> list[dict]:
    """What the lobby shows: one card per registered bot."""
    return [{"id": b.id, "name": b.name, "description": b.description, "available": getattr(b, "available", True)}
            for b in BOTS.values()]