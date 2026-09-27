"""Battle rollouts for cloning and PPO (observe-only policies).

Important names:
  ``Transition``, ``Episode``, ``PolicyFn``, ``play_episode``,
  ``collect_greedy_transitions``, ``stack_transitions``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from engine import Action, Battle, Dex, Request, Rules, observe, random_team
from engine.actions import Request as RequestType
from heuristics.bots import GreedyBot

from .features import ActionIndexer, FeatureBatch, build_features


@dataclass
class Transition:
    """One decision step stored for BC / PPO.

    Important fields:
      obs, rules, request / legal snapshot
      features (FeatureBatch) or tensors
      action, action_index
      reward (0 mid-game; +/-1 at terminal for the acting side's return)
      done
      foe_action_index  -- label for BeliefHead (optional)
      log_prob, value   -- filled during PPO rollouts
    """

    obs: dict[str, Any]
    rules: Any
    action: Action
    action_index: int
    reward: float = 0.0
    done: bool = False
    foe_action_index: int | None = None
    log_prob: Any = None
    value: Any = None
    features: FeatureBatch | None = None


@dataclass
class Episode:
    """Full game from one side's perspective (or both, stored separately).

    Important fields: ``transitions``, ``winner`` (0/1/None), ``side``
    """

    side: int
    transitions: list[Transition] = field(default_factory=list)
    winner: int | None = None


class PolicyFn(Protocol):
    """Callable used inside ``play_episode``: (obs, request, side) -> Action."""

    def __call__(self, obs: dict[str, Any], request: RequestType, side: int) -> Action: ...


def make_battle(dex: Dex, rules: Rules, rng: Any,
                team0: list | None = None, team1: list | None = None,
                seed: int | None = None) -> Battle:
    """Construct and ``start()`` a battle.

    Pseudo:
      t0 = team0 or random_team(dex, rng=..., rules=rules)
      t1 = team1 or random_team(...)
      b = Battle(dex, t0, t1, seed=seed, rules=rules); b.start(); return b
    """
    raise NotImplementedError("make_battle")


def play_episode(dex: Dex, rules: Rules, policies: dict[int, PolicyFn],
                 indexer: ActionIndexer, *, seed: int | None = None,
                 max_turns: int = 400) -> tuple[Battle, list[Episode]]:
    """Run one game; record ``Episode`` per side that uses a logging policy.

    Pseudo:
      b = make_battle(...)
      episodes = {0: Episode(0), 1: Episode(1)}
      while not b.ended:
          choices = {}
          pending = {}  # side -> Transition draft
          for side in (0, 1):
              req = b.request(side)
              if req is None or not req.actions: continue
              obs = observe(b, side)
              action = policies[side](obs, req, side)
              # optional: build_features, action_index, store partial Transition
              choices[side] = action
          b.step(choices)
          # after step: fill foe_action_index on the other side's last transition
      # assign terminal reward +/-1 from b.winner onto last transitions
      return b, [episodes[0], episodes[1]]
    """
    raise NotImplementedError("play_episode")


def greedy_policy_fn(bot: GreedyBot) -> PolicyFn:
    """Wrap ``GreedyBot.choose`` as a ``PolicyFn``.

    Pseudo:
      def fn(obs, request, side): return bot.choose(obs, request)
      return fn
    """
    raise NotImplementedError("greedy_policy_fn")


def collect_greedy_transitions(dex: Dex, n_games: int, indexer: ActionIndexer,
                               *, rules_sampler: Callable[[], Rules] | None = None,
                               seed: int = 0) -> list[Transition]:
    """Behavior-cloning dataset: both sides greedy under sampled rules.

    Pseudo:
      transitions = []
      for i in range(n_games):
          rules = rules_sampler() if rules_sampler else Rules(preset="gen3_ou")
          bots = {0: GreedyBot(seed=...), 1: GreedyBot(seed=...)}
          for s, bot in bots.items(): bot.team(dex, rules)
          policies = {s: greedy_policy_fn(bots[s]) for s in (0, 1)}
          _, episodes = play_episode(dex, rules, policies, indexer, seed=...)
          for ep in episodes: transitions.extend(ep.transitions)
      return transitions
    """
    raise NotImplementedError("collect_greedy_transitions")


def stack_transitions(transitions: list[Transition]) -> dict[str, Any]:
    """Collate a list of ``Transition`` into a training batch dict.

    Important keys: ``obs_vec``, ``rules_vec``, ``action_mask``, ``action_index``,
    ``reward``, ``done``, ``foe_action_index``, ``log_prob``, ``value``
    """
    raise NotImplementedError("stack_transitions")
