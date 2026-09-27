"""Self-play PPO with shared policy/value (and optional belief aux loss).

Important names:
  ``PPOConfig``, ``compute_gae``, ``ppo_loss``, ``PPOTrainer``,
  ``collect_selfplay_batch``, ``train_ppo``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

from engine.dex import Dex
from engine.rules import Rules

from .features import ActionIndexer
from .model import BattleNet
from .pool import OpponentPool
from .rollout import Episode, Transition, play_episode, stack_transitions


@dataclass
class PPOConfig:
    """Hyperparameters for PPO self-play.

    Important fields:
      gamma, gae_lambda, clip_eps, entropy_coef, value_coef, belief_coef,
      lr, n_games_per_update, ppo_epochs, minibatch_size, max_turns
    """

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    belief_coef: float = 0.0
    lr: float = 3e-4
    n_games_per_update: int = 64
    ppo_epochs: int = 4
    minibatch_size: int = 256
    max_turns: int = 400


def compute_gae(rewards: list[float], values: list[float], dones: list[bool],
                *, gamma: float, gae_lambda: float) -> tuple[list[float], list[float]]:
    """Generalized Advantage Estimation.

    Pseudo (Sutton/Barto / Schulman):
      advantages, returns = [], []
      gae = 0
      next_value = 0
      for t in reversed(range(len(rewards))):
          mask = 1.0 - float(dones[t])
          delta = rewards[t] + gamma * next_value * mask - values[t]
          gae = delta + gamma * gae_lambda * mask * gae
          advantages.insert(0, gae)
          returns.insert(0, gae + values[t])
          next_value = values[t]
      return advantages, returns
    """
    raise NotImplementedError("compute_gae")


def ppo_loss(net: BattleNet, batch: dict[str, Any], cfg: PPOConfig) -> tuple[Any, dict[str, float]]:
    """Clipped policy loss + value loss + entropy (+ optional belief CE).

    Important batch keys from rollouts:
      ``obs_vec``, ``rules_vec``, ``action_mask``, ``action_index``,
      ``old_log_prob``, ``advantage``, ``return_``, ``foe_action_index``

    Pseudo:
      out = net.forward(...)
      log_prob = log_softmax(out.policy_logits)[action_index]
      ratio = exp(log_prob - old_log_prob)
      unclipped = ratio * advantage
      clipped = clamp(ratio, 1-eps, 1+eps) * advantage
      loss_pi = -mean(min(unclipped, clipped))
      loss_v = mean((out.value - return_)**2)
      entropy = -mean(sum(probs * log_probs))
      loss = loss_pi + value_coef*loss_v - entropy_coef*entropy (+ belief)
      return loss, metrics
    """
    raise NotImplementedError("ppo_loss")


def net_policy_fn(net: BattleNet, indexer: ActionIndexer, dex: Dex,
                  *, deterministic: bool = False) -> Callable:
    """Build a ``PolicyFn`` that calls ``net.act`` then ``indexer.index_to_action``.

    Pseudo:
      def fn(obs, request, side):
          feats = build_features(obs, request, dex, indexer, rules=obs.get("rules"))
          idx, log_prob, value, _ = net.act(..., deterministic=deterministic)
          # stash log_prob/value on a side-channel if collecting PPO data
          return indexer.index_to_action(idx, request)
      return fn
    """
    raise NotImplementedError("net_policy_fn")


class PPOTrainer:
    """Owns net, optimizer, opponent pool, and the update loop.

    Important attrs/methods:
      ``net``, ``cfg``, ``pool``, ``indexer``, ``dex``,
      ``collect_selfplay_batch``, ``update``, ``train``
    """

    def __init__(self, net: BattleNet, dex: Dex, indexer: ActionIndexer,
                 pool: OpponentPool, cfg: PPOConfig | None = None) -> None:
        self.net = net
        self.dex = dex
        self.indexer = indexer
        self.pool = pool
        self.cfg = cfg or PPOConfig()
        # Pseudo: self.opt = Adam(net.parameters(), lr=cfg.lr)
        raise NotImplementedError("PPOTrainer.__init__")

    def collect_selfplay_batch(self, rules_sampler: Callable[[], Rules],
                               ) -> list[Transition]:
        """Play ``cfg.n_games_per_update`` games vs current net and/or ``pool``.

        Pseudo:
          transitions = []
          for _ in range(cfg.n_games_per_update):
              rules = rules_sampler()
              foe_net = self.pool.sample_opponent(self.net)  # current or past
              policies = {
                  0: net_policy_fn(self.net, ...),   # learner (stores log_prob/value)
                  1: net_policy_fn(foe_net, ..., deterministic=False),
              }
              _, episodes = play_episode(..., policies, self.indexer)
              # compute_gae on learner side episode; attach advantage/return_
              transitions.extend(learner_transitions)
          return transitions
        """
        raise NotImplementedError("PPOTrainer.collect_selfplay_batch")

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        """One PPO optimization phase over the collected batch.

        Pseudo:
          batch = stack_transitions(transitions)  # includes advantages
          metrics_acc = {}
          for _ in range(cfg.ppo_epochs):
              for minibatch in shuffle_minibatches(batch, cfg.minibatch_size):
                  loss, metrics = ppo_loss(self.net, minibatch, self.cfg)
                  opt.zero_grad(); loss.backward(); opt.step()
          return metrics_acc
        """
        raise NotImplementedError("PPOTrainer.update")

    def train(self, n_updates: int, rules_sampler: Callable[[], Rules],
              *, checkpoint_every: int = 50,
              checkpoint_dir: str = "checkpoints/ppo") -> BattleNet:
        """Main PPO loop; periodically ``pool.add(self.net)`` and save.

        Pseudo:
          for u in range(n_updates):
              traj = self.collect_selfplay_batch(rules_sampler)
              metrics = self.update(traj)
              if u % checkpoint_every == 0:
                  path = save net; self.pool.add_checkpoint(path, self.net)
          return self.net
        """
        raise NotImplementedError("PPOTrainer.train")
