"""Step 5 - opponents for self-play, so the learner doesn't only learn to beat its current self.

An opponent is the current net, a saved past checkpoint, or a fixed heuristic bot
(GreedyBot / MaxDamageBot from heuristics.bots, RandomBot from web.bots).

Opponents are first drawn as small picklable *specs* - ``("current",)``, ``("bot", name, seed)``,
``("ckpt", path)`` - so worker processes can rebuild them; ``resolve`` turns a spec into the opponent itself.
"""

from __future__ import annotations

import dataclasses
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import BattleNet

HEURISTIC_BOTS = ("greedy", "maxdamage", "random")
# curriculum opponents: Greedy that plays a random legal action this often (easier to beat, so RL sees a clearer signal)
EPSILON_BOTS = ("greedy_eps10", "greedy_eps25", "greedy_eps50")
BOT_CHOICES = HEURISTIC_BOTS + EPSILON_BOTS


class NoisyBot:
    """Wraps a heuristic bot: a random legal action with probability ``eps``, else the bot's own choice."""

    def __init__(self, inner: Any, eps: float, seed: int):
        self.inner, self.eps, self.rng = inner, eps, random.Random(seed * 7919 + 1)

    def team(self, dex: Any, rules: Any = None) -> Any:
        return self.inner.team(dex, rules)

    def choose(self, observation: dict, request: Any) -> Any:
        if request.actions and self.rng.random() < self.eps:
            return self.rng.choice(list(request.actions))
        return self.inner.choose(observation, request)


def make_bot(name: str, seed: int) -> Any:
    """A heuristic bot by id: greedy, maxdamage, random, or greedy_eps10 / 25 / 50 (Greedy with random moves)."""
    from heuristics.bots import GreedyBot, MaxDamageBot      # imported here to keep module imports light
    from web.bots import RandomBot
    classes = {"greedy": GreedyBot, "maxdamage": MaxDamageBot, "random": RandomBot}
    if name in EPSILON_BOTS:
        return NoisyBot(GreedyBot(seed=seed), int(name[len("greedy_eps"):]) / 100.0, seed)
    if name not in classes:
        raise ValueError(f"unknown heuristic bot {name!r} (choose from {', '.join(classes)})")
    return classes[name](seed=seed)


def load_opponent(path: str, cache: dict[str, BattleNet]) -> BattleNet:
    """A past checkpoint, loaded once per process on the CPU in evaluation mode."""
    if path not in cache:
        net = BattleNet.load(path, map_location="cpu")
        net.eval()
        cache[path] = net
    return cache[path]


@dataclass
class PoolEntry:
    """One saved opponent: checkpoint ``path``, the PPO update ``step`` it came from, a free ``tag``."""

    path: str
    step: int
    tag: str = ""


@dataclass
class OpponentPool:
    """Chooses the opponent for each self-play game.

    ``current_prob`` of the games: the current net; the next ``heuristic_prob``: a bot drawn from
    ``heuristic_bots`` (repeat a name to weight it); the rest: a past checkpoint (the current net while there are
    none yet). At most ``max_size`` checkpoints are kept; loaded checkpoints are cached.
    """

    max_size: int = 20
    current_prob: float = 0.5
    heuristic_prob: float = 0.1
    entries: list[PoolEntry] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)
    heuristic_bots: tuple[str, ...] = HEURISTIC_BOTS
    _cache: dict[str, BattleNet] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.current_prob < 0 or self.heuristic_prob < 0 or self.current_prob + self.heuristic_prob > 1.0 + 1e-9:
            raise ValueError("current_prob and heuristic_prob must be >= 0 and add up to at most 1")

    def add_checkpoint(self, path: str, net: BattleNet | None = None, *,
                       step: int = 0, tag: str = "") -> None:
        """Save ``net`` to ``path`` (if given), add an entry, drop the oldest entries when over ``max_size``."""
        if net is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            net.save(path)
        self.entries.append(PoolEntry(path, step, tag))
        while len(self.entries) > self.max_size:
            self._cache.pop(self.entries.pop(0).path, None)

    def sample_spec(self) -> tuple:
        """Draw the next opponent as a picklable spec: ("current",), ("bot", name, seed) or ("ckpt", path)."""
        r = self.rng.random()
        if r < self.current_prob:
            return ("current",)
        if r < self.current_prob + self.heuristic_prob and self.heuristic_bots:
            return ("bot", self.rng.choice(list(self.heuristic_bots)), self.rng.randrange(2 ** 31))
        if not self.entries:
            return ("current",)                                   # no past checkpoints yet
        return ("ckpt", self.rng.choice(self.entries).path)

    def resolve(self, spec: tuple, current_net: BattleNet) -> Any:
        """The opponent a spec stands for (``current_net`` for "current")."""
        if spec[0] == "current":
            return current_net
        if spec[0] == "bot":
            return make_bot(spec[1], spec[2])
        return load_opponent(spec[1], self._cache)

    def sample_opponent(self, current_net: BattleNet) -> Any:
        """Return the next opponent: ``current_net``, a fresh heuristic bot, or a cached past checkpoint."""
        return self.resolve(self.sample_spec(), current_net)

    def save_manifest(self, path: str) -> None:
        """Write the entries as JSON so a stopped run can resume."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump([dataclasses.asdict(e) for e in self.entries], f, indent=2)

    def load_manifest(self, path: str) -> None:
        """Read the JSON back into ``entries`` (weights load only when an entry is first used)."""
        with open(path) as f:
            self.entries = [PoolEntry(**e) for e in json.load(f)]
        self._cache.clear()
