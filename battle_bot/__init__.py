"""Rule-conditioned learned battle policy (model A).

Pipeline (implement in order):
  features -> model -> rollout/clone -> ppo + pool -> eval/agent

Bots only see ``engine.observe.observe`` + ``Request``; never a raw ``Battle``.
"""

from __future__ import annotations

from .agent import LearnedBot
from .model import BattleNet
from .pool import OpponentPool

__all__ = ["BattleNet", "LearnedBot", "OpponentPool"]
