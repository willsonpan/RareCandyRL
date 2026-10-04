"""Step 5 - a pool of opponents for self-play, so the learner does not only learn to beat its current self.

Opponents are either the current net, a saved past checkpoint, or a fixed heuristic bot
(``GreedyBot``, ``MaxDamageBot``, ``RandomBot``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .model import BattleNet


@dataclass
class PoolEntry:
    """One saved opponent.

    Fields:
        path  checkpoint file written by ``BattleNet.save`` (or "" for a heuristic bot)
        step  PPO update number when it was saved
        tag   free label, e.g. "ppo-0400", or a heuristic bot id ("greedy", "maxdamage", "random")
    """

    path: str
    step: int
    tag: str = ""


@dataclass
class OpponentPool:
    """Chooses who the learner plays each game.

    Description:
        With probability ``current_prob`` play the current net (pure self-play); with probability
        ``heuristic_prob`` play a heuristic bot; otherwise a random past checkpoint. Keep at most ``max_size``
        checkpoints (drop the oldest). Cache loaded nets so a checkpoint is read from disk once.

    Fields:
        max_size, current_prob, heuristic_prob, entries, rng, _cache (path -> BattleNet)
    """

    max_size: int = 20
    current_prob: float = 0.5
    heuristic_prob: float = 0.1
    entries: list[PoolEntry] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)

    def add_checkpoint(self, path: str, net: BattleNet | None = None, *,
                       step: int = 0, tag: str = "") -> None:
        """Save ``net`` (if given) and add it to the pool.

        Pseudo-code:
            if net is not None:
                net.save(path)
            self.entries.append(PoolEntry(path, step, tag))
            if len(self.entries) > self.max_size:
                self.entries.pop(0)

        Names:
            uses      BattleNet.save, PoolEntry
            produces  self.entries
        """
        raise NotImplementedError("OpponentPool.add_checkpoint")

    def sample_opponent(self, current_net: BattleNet) -> Any:
        """Return the opponent for the next game: a ``BattleNet`` or a heuristic bot instance.

        Pseudo-code:
            r = self.rng.random()
            if not self.entries or r < self.current_prob:
                return current_net
            if r < self.current_prob + self.heuristic_prob:
                return self.rng.choice([GreedyBot, MaxDamageBot, RandomBot])(seed=self.rng.randrange(1 << 30))
            entry = self.rng.choice(self.entries)
            if entry.path not in self._cache:
                self._cache[entry.path] = BattleNet.load(entry.path)
            return self._cache[entry.path]

        Names:
            uses      BattleNet.load, heuristics.bots.GreedyBot / MaxDamageBot, web.bots.RandomBot
            produces  opponent (BattleNet or bot)
        """
        raise NotImplementedError("OpponentPool.sample_opponent")

    def save_manifest(self, path: str) -> None:
        """Write the entries (path, step, tag) as JSON so training can resume.

        Pseudo-code:
            Path(path).write_text(json.dumps([asdict(e) for e in self.entries], indent=2))
        """
        raise NotImplementedError("OpponentPool.save_manifest")

    def load_manifest(self, path: str) -> None:
        """Read the JSON from ``save_manifest`` back into ``entries`` (weights load lazily on first use).

        Pseudo-code:
            self.entries = [PoolEntry(**d) for d in json.loads(Path(path).read_text())]
        """
        raise NotImplementedError("OpponentPool.load_manifest")
