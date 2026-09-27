"""Pool of past policy checkpoints for self-play.

Important names:
  ``OpponentPool``, ``add_checkpoint``, ``sample_opponent``, ``load_index``
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .model import BattleNet


@dataclass
class PoolEntry:
    """One saved foe.

    Important fields: ``path``, ``step`` (update index), optional ``elo`` / tag
    """

    path: str
    step: int
    tag: str = ""


@dataclass
class OpponentPool:
    """Mixture of current learner and past checkpoints.

    Important methods:
      ``add_checkpoint``, ``sample_opponent``, ``maybe_include_current``,
      ``save_manifest``, ``load_manifest``

    Sampling knobs:
      ``max_size``, ``current_prob`` (play vs latest weights), ``rng``
    """

    max_size: int = 20
    current_prob: float = 0.5
    entries: list[PoolEntry] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)

    def add_checkpoint(self, path: str, net: BattleNet | None = None, *,
                       step: int = 0, tag: str = "") -> None:
        """Save ``net`` to ``path`` (if given) and append ``PoolEntry``.

        Pseudo:
          if net is not None: net.save(path)
          self.entries.append(PoolEntry(path, step, tag))
          if len(self.entries) > max_size: drop oldest (or random)
        """
        raise NotImplementedError("OpponentPool.add_checkpoint")

    def sample_opponent(self, current_net: BattleNet) -> BattleNet:
        """Return ``current_net`` or a loaded past checkpoint.

        Pseudo:
          if not entries or rng.random() < current_prob:
              return current_net
          entry = rng.choice(self.entries)
          return BattleNet.load(entry.path)
        """
        raise NotImplementedError("OpponentPool.sample_opponent")

    def save_manifest(self, path: str) -> None:
        """JSON list of ``PoolEntry`` paths/steps for resume."""
        raise NotImplementedError("OpponentPool.save_manifest")

    def load_manifest(self, path: str) -> None:
        """Restore ``entries`` from JSON (does not load all weights into RAM)."""
        raise NotImplementedError("OpponentPool.load_manifest")
