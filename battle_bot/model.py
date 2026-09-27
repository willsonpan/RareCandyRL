"""Shared encoder + policy / value / belief heads.

Important names:
  ``BattleEncoder``, ``RuleEncoder``, ``PolicyHead``, ``ValueHead``, ``BeliefHead``,
  ``BattleNet``, ``BattleNetOutput``, ``forward``, ``masked_policy_logits``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BattleNetOutput:
    """Forward-pass outputs for one batch.

    Important fields:
      policy_logits -- raw logits (masked illegal = -inf before softmax)
      policy_probs  -- softmax over legal actions
      value         -- V(s) win-probability or expected return in [-1, 1]
      belief_logits -- foe-action or set-belief distribution (optional targets)
      latent        -- shared encoder embedding (for debugging / aux losses)
    """

    policy_logits: Any
    policy_probs: Any
    value: Any
    belief_logits: Any | None
    latent: Any


class RuleEncoder:
    """Embeds ``rules_vec`` from ``features.encode_rules``.

    Important: ``forward(rules_vec) -> rules_embed``
    Pseudo: Linear/MLP or EmbeddingBag over categorical rule ids + bools.
    """

    def __init__(self, rules_dim: int, embed_dim: int) -> None:
        self.rules_dim = rules_dim
        self.embed_dim = embed_dim
        raise NotImplementedError("RuleEncoder.__init__")

    def forward(self, rules_vec: Any) -> Any:
        raise NotImplementedError("RuleEncoder.forward")


class BattleEncoder:
    """Shared trunk over observation features (+ optional rules embed).

    Important: ``forward(obs_vec, rules_embed=None) -> latent``
    Pseudo: MLP or small transformer over per-mon tokens, then pool + concat rules.
    """

    def __init__(self, obs_dim: int, latent_dim: int, rules_dim: int = 0) -> None:
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.rules_dim = rules_dim
        raise NotImplementedError("BattleEncoder.__init__")

    def forward(self, obs_vec: Any, rules_embed: Any | None = None) -> Any:
        raise NotImplementedError("BattleEncoder.forward")


class PolicyHead:
    """Maps latent -> logits over ``ActionIndexer.n_actions``.

    Important: ``forward(latent) -> logits``
    """

    def __init__(self, latent_dim: int, n_actions: int) -> None:
        raise NotImplementedError("PolicyHead.__init__")

    def forward(self, latent: Any) -> Any:
        raise NotImplementedError("PolicyHead.forward")


class ValueHead:
    """Maps latent -> scalar value V(s).

    Important: ``forward(latent) -> value``  (shape [B] or [B, 1])
    """

    def __init__(self, latent_dim: int) -> None:
        raise NotImplementedError("ValueHead.__init__")

    def forward(self, latent: Any) -> Any:
        raise NotImplementedError("ValueHead.forward")


class BeliefHead:
    """Opponent / belief head (closest to helper C, but attached to A).

    Predict foe next-action distribution and/or hidden-set summary.
    Important: ``forward(latent) -> belief_logits``
    Pseudo targets when training: foe's actual chosen action index, or
    revealed move/item/ability labels from the simulator (labels only; policy
    still must not peek at Battle at decision time).
    """

    def __init__(self, latent_dim: int, belief_dim: int) -> None:
        raise NotImplementedError("BeliefHead.__init__")

    def forward(self, latent: Any) -> Any:
        raise NotImplementedError("BeliefHead.forward")


class BattleNet:
    """Full network: RuleEncoder + BattleEncoder + policy/value/belief.

    Important methods:
      ``forward(obs_vec, rules_vec, action_mask) -> BattleNetOutput``
      ``masked_policy_logits(logits, action_mask)``
      ``act(features, deterministic=False) -> (action_index, log_prob, value, ...)``
      ``save(path)`` / ``load(path)``
    """

    def __init__(self, obs_dim: int, rules_dim: int, n_actions: int,
                 latent_dim: int = 256, belief_dim: int | None = None) -> None:
        self.obs_dim = obs_dim
        self.rules_dim = rules_dim
        self.n_actions = n_actions
        self.latent_dim = latent_dim
        self.belief_dim = belief_dim
        # Pseudo:
        #   self.rule_encoder = RuleEncoder(rules_dim, ...)
        #   self.encoder = BattleEncoder(obs_dim, latent_dim, ...)
        #   self.policy = PolicyHead(latent_dim, n_actions)
        #   self.value = ValueHead(latent_dim)
        #   self.belief = BeliefHead(...) if belief_dim else None
        raise NotImplementedError("BattleNet.__init__")

    def masked_policy_logits(self, logits: Any, action_mask: Any) -> Any:
        """Set illegal logits to -inf (or large negative) before softmax.

        Pseudo:
          return logits.masked_fill(~action_mask.bool(), float("-inf"))
        """
        raise NotImplementedError("BattleNet.masked_policy_logits")

    def forward(self, obs_vec: Any, rules_vec: Any, action_mask: Any) -> BattleNetOutput:
        """One forward pass.

        Pseudo:
          rules_embed = self.rule_encoder(rules_vec)
          latent = self.encoder(obs_vec, rules_embed)
          logits = self.masked_policy_logits(self.policy(latent), action_mask)
          probs = softmax(logits)
          value = self.value(latent)
          belief = self.belief(latent) if self.belief else None
          return BattleNetOutput(...)
        """
        raise NotImplementedError("BattleNet.forward")

    def act(self, obs_vec: Any, rules_vec: Any, action_mask: Any, *,
            deterministic: bool = False) -> tuple[int, Any, Any, Any]:
        """Sample or argmax an action index; return index, log_prob, value, probs.

        Pseudo:
          out = self.forward(...)
          dist = Categorical(out.policy_probs)
          idx = argmax if deterministic else dist.sample()
          return idx, dist.log_prob(idx), out.value, out.policy_probs
        """
        raise NotImplementedError("BattleNet.act")

    def save(self, path: str) -> None:
        """torch.save state_dict (+ config)."""
        raise NotImplementedError("BattleNet.save")

    @classmethod
    def load(cls, path: str, map_location: str | None = None) -> "BattleNet":
        """Load checkpoint into a new ``BattleNet``."""
        raise NotImplementedError("BattleNet.load")
