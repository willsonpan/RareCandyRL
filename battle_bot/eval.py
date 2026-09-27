"""Win-rate evaluation for the learned bot.

Important names:
  ``evaluate_matchup``, ``evaluate_vs_greedy``, ``evaluate_random_rules``
"""

from __future__ import annotations

from typing import Any, Callable

from engine.dex import Dex
from engine.rules import Rules

from .agent import LearnedBot
from .features import ActionIndexer
from .rollout import play_episode


def evaluate_matchup(dex: Dex, bot_a: Any, bot_b: Any, n_games: int,
                     rules_sampler: Callable[[], Rules],
                     indexer: ActionIndexer,
                     *, seed: int = 0) -> dict[str, float]:
    """Play ``n_games``; return win rate for side 0 (bot_a).

    Pseudo:
      wins = draws = 0
      for i in range(n_games):
          rules = rules_sampler()
          bot_a.team(dex, rules); bot_b.team(dex, rules)
          policies = {
              0: lambda obs, req, side: bot_a.choose(obs, req),
              1: lambda obs, req, side: bot_b.choose(obs, req),
          }
          b, _ = play_episode(dex, rules, policies, indexer, seed=seed+i)
          if b.winner == 0: wins += 1
          elif b.winner is None: draws += 1
      return {"win_rate": wins/n_games, "draw_rate": draws/n_games, "n": n_games}
    """
    raise NotImplementedError("evaluate_matchup")


def evaluate_vs_greedy(dex: Dex, learned: LearnedBot, n_games: int = 500,
                       *, preset: str = "gen3_ou") -> dict[str, float]:
    """Fixed-preset head-to-head vs ``GreedyBot``.

    Pseudo:
      from heuristics.bots import GreedyBot
      return evaluate_matchup(..., learned, GreedyBot(...),
                              rules_sampler=lambda: Rules(preset=preset), ...)
    """
    raise NotImplementedError("evaluate_vs_greedy")


def evaluate_random_rules(dex: Dex, learned: LearnedBot, n_games: int = 500,
                          ) -> dict[str, float]:
    """Held-out style check: ``Rules.sample`` each game vs greedy.

    Pseudo:
      return evaluate_matchup(..., rules_sampler=lambda: Rules.sample(...), ...)
    """
    raise NotImplementedError("evaluate_random_rules")
