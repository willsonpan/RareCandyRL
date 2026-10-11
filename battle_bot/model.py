"""Step 2 - the network: rule encoder + battle encoder + policy, value and (optional) belief heads.

Part of the original behaviour-cloning + PPO bot. Input sizes come from step 1: ``features.OBS_DIM`` (observation),
``Rules.vector_size()`` (rules), ``ActionIndexer.n_actions`` (actions).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

RULES_EMBED = 32          # size of the rules embedding fed into the battle encoder


@dataclass
class BattleNetOutput:
    """Everything one forward pass returns (all batched along dim 0).

    Fields:
        policy_logits  one score per action; illegal actions are -inf
        policy_probs   probabilities over actions (illegal ones 0)
        value          predicted result for the side to move, between -1 (loss) and +1 (win)
        belief_logits  prediction of the opponent's next action, or None when there is no belief head
        latent         the shared embedding the heads read from
    """

    policy_logits: Any
    policy_probs: Any
    value: Any
    belief_logits: Any | None
    latent: Any


class RuleEncoder(nn.Module):
    """Compress the rules vector into a small embedding: [B, rules_dim] -> [B, embed_dim]."""

    def __init__(self, rules_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(rules_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim))

    def forward(self, rules_vec: Any) -> Any:
        return self.net(rules_vec)


class BattleEncoder(nn.Module):
    """Shared trunk: observation (+ rules embedding) -> latent vector used by every head."""

    def __init__(self, obs_dim: int, latent_dim: int, rules_dim: int = 0) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(obs_dim + rules_dim, latent_dim),
                                 nn.ReLU(), nn.Linear(latent_dim, latent_dim),
                                 nn.ReLU(), nn.Linear(latent_dim, latent_dim))

    def forward(self, obs_vec: Any, rules_embed: Any | None = None) -> Any:
        return self.mlp(torch.cat([obs_vec, rules_embed], dim=-1) if rules_embed is not None else obs_vec)


class PolicyHead(nn.Module):
    """latent -> one raw score (logit) per action. No masking here; BattleNet does that."""

    def __init__(self, latent_dim: int, n_actions: int) -> None:
        super().__init__()
        self.policy = nn.Linear(latent_dim, n_actions)

    def forward(self, latent: Any) -> Any:
        return self.policy(latent)


class ValueHead(nn.Module):
    """latent -> one number per row, kept within (-1, 1) by tanh."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(latent_dim, latent_dim),
                                 nn.ReLU(), nn.Linear(latent_dim, 1))

    def forward(self, latent: Any) -> Any:
        return torch.tanh(self.mlp(latent)).squeeze(-1)


class BeliefHead(nn.Module):
    """Optional: latent -> scores over the opponent's possible actions (same shape as the policy head)."""

    def __init__(self, latent_dim: int, belief_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(latent_dim, belief_dim),
                                 nn.ReLU(), nn.Linear(belief_dim, belief_dim),
                                 nn.ReLU(), nn.Linear(belief_dim, belief_dim))

    def forward(self, latent: Any) -> Any:
        return self.mlp(latent)


class BattleNet(nn.Module):
    """The full network used by cloning, PPO and LearnedBot."""

    def __init__(self, obs_dim: int, rules_dim: int, n_actions: int,
                 latent_dim: int = 256, belief_dim: int | None = None) -> None:
        """Create the encoders and heads; ``self.config`` lets ``load`` rebuild the same shapes."""
        super().__init__()
        self.config = dict(obs_dim=obs_dim, rules_dim=rules_dim, n_actions=n_actions,
                           latent_dim=latent_dim, belief_dim=belief_dim)
        self.rule_encoder = RuleEncoder(rules_dim, RULES_EMBED)
        self.encoder = BattleEncoder(obs_dim, latent_dim, RULES_EMBED)
        self.policy, self.value_head = PolicyHead(latent_dim, n_actions), ValueHead(latent_dim)
        self.belief = BeliefHead(latent_dim, belief_dim) if belief_dim else None

    def masked_policy_logits(self, logits: Any, action_mask: Any) -> Any:
        """Set illegal actions' logits to -inf so softmax gives them probability 0."""
        return logits.masked_fill(~action_mask, float("-inf"))

    def forward(self, obs_vec: Any, rules_vec: Any, action_mask: Any) -> BattleNetOutput:
        """Run the encoders and heads on a batch; illegal actions get probability 0."""
        embed = self.rule_encoder(rules_vec)
        latent = self.encoder(obs_vec, embed)
        logits = self.masked_policy_logits(self.policy(latent), action_mask)
        probs = F.softmax(logits, dim=-1)
        value = self.value_head(latent)
        belief = self.belief(latent) if self.belief is not None else None
        return BattleNetOutput(logits, probs, value, belief, latent)

    def act(self, obs_vec: Any, rules_vec: Any, action_mask: Any, *,
            deterministic: bool = False) -> tuple[int, Any, Any, Any]:
        """Pick an action for ONE decision; returns (index as int, log_prob, value, probs) without gradients."""
        with torch.no_grad():
            out = self.forward(obs_vec.unsqueeze(0), rules_vec.unsqueeze(0), action_mask.unsqueeze(0))
            probs = out.policy_probs[0]
            # sampling by hand: same distribution as torch.distributions.Categorical, without its overhead
            index = int(torch.argmax(probs)) if deterministic else int(torch.multinomial(probs, 1))
            log_prob = torch.log_softmax(out.policy_logits[0], dim=-1)[index]
        return index, log_prob, out.value[0], probs

    def save(self, path: str) -> None:
        """Save the constructor config and the weights in one file."""
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str, map_location: str | None = None) -> "BattleNet":
        """Rebuild the net from ``save``'s config and load its weights (returned in training mode)."""
        ckpt = torch.load(path, map_location=map_location)
        net = cls(**ckpt["config"])
        net.load_state_dict(ckpt["state_dict"])
        return net