"""Step 2 - the network: rule encoder + battle encoder + policy, value and (optional) belief heads.

All classes should subclass ``torch.nn.Module`` when implemented (call ``super().__init__()`` first).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BattleNetOutput:
    """What one forward pass returns.

    Fields:
        policy_logits  [B, n_actions]; illegal actions already set to -inf
        policy_probs   [B, n_actions]; softmax of policy_logits (0 for illegal actions)
        value          [B]; predicted outcome for the side to move, in [-1, 1] (+1 = win)
        belief_logits  [B, belief_dim] or None; prediction of the opponent's next action (auxiliary task)
        latent         [B, latent_dim]; shared embedding (debugging, auxiliary losses)
    """

    policy_logits: Any
    policy_probs: Any
    value: Any
    belief_logits: Any | None
    latent: Any


class RuleEncoder:
    """Embed the rules vector so the same network can play under different rules.

    Description:
        A small MLP: rules_vec [B, rules_dim] -> rules_embed [B, embed_dim].

    Pseudo-code:
        __init__: self.mlp = nn.Sequential(nn.Linear(rules_dim, embed_dim), nn.ReLU(),
                                           nn.Linear(embed_dim, embed_dim))
        forward:  return self.mlp(rules_vec)

    Names:
        inputs    rules_dim (= Rules.vector_size()), embed_dim, rules_vec
        produces  self.mlp, rules_embed
    """

    def __init__(self, rules_dim: int, embed_dim: int) -> None:
        self.rules_dim = rules_dim
        self.embed_dim = embed_dim
        raise NotImplementedError("RuleEncoder.__init__")

    def forward(self, rules_vec: Any) -> Any:
        raise NotImplementedError("RuleEncoder.forward")


class BattleEncoder:
    """Shared trunk: observation (+ rules embedding) -> latent vector used by every head.

    Description:
        Start simple: concat(obs_vec, rules_embed) -> 2-3 layer MLP. Later option: split obs_vec into the 12
        Pokemon blocks + field block, encode each block with a shared MLP ("tokens") and mix them with a small
        transformer, then pool.

    Pseudo-code:
        __init__: self.mlp = nn.Sequential(nn.Linear(obs_dim + rules_dim, latent_dim), nn.ReLU(),
                                           nn.Linear(latent_dim, latent_dim), nn.ReLU())
        forward:  x = obs_vec if rules_embed is None else torch.cat([obs_vec, rules_embed], dim=-1)
                  return self.mlp(x)

    Names:
        inputs    obs_dim (= features.OBS_DIM), rules_dim (embedding size), latent_dim, obs_vec, rules_embed
        produces  self.mlp, latent
    """

    def __init__(self, obs_dim: int, latent_dim: int, rules_dim: int = 0) -> None:
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.rules_dim = rules_dim
        raise NotImplementedError("BattleEncoder.__init__")

    def forward(self, obs_vec: Any, rules_embed: Any | None = None) -> Any:
        raise NotImplementedError("BattleEncoder.forward")


class PolicyHead:
    """latent -> one logit per action (``ActionIndexer.n_actions``).

    Pseudo-code:
        __init__: self.linear = nn.Linear(latent_dim, n_actions)
        forward:  return self.linear(latent)                      # masking happens in BattleNet

    Names:
        inputs    latent_dim, n_actions, latent
        produces  logits [B, n_actions]
    """

    def __init__(self, latent_dim: int, n_actions: int) -> None:
        raise NotImplementedError("PolicyHead.__init__")

    def forward(self, latent: Any) -> Any:
        raise NotImplementedError("PolicyHead.forward")


class ValueHead:
    """latent -> expected outcome of the game for the side to move, in [-1, 1].

    Pseudo-code:
        __init__: self.mlp = nn.Sequential(nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        forward:  return torch.tanh(self.mlp(latent)).squeeze(-1)

    Names:
        inputs    latent_dim, latent
        produces  value [B]
    """

    def __init__(self, latent_dim: int) -> None:
        raise NotImplementedError("ValueHead.__init__")

    def forward(self, latent: Any) -> Any:
        raise NotImplementedError("ValueHead.forward")


class BeliefHead:
    """Optional auxiliary head: predict the opponent's next action from the same latent.

    Description:
        Training target = the index (``ActionIndexer.action_to_index``) of the action the opponent actually took
        on the same turn, recorded by ``rollout.play_episode`` as ``Transition.foe_action_index``. It is a label
        only; at decision time the policy never sees it. Helps the trunk learn about the opponent.

    Pseudo-code:
        __init__: self.linear = nn.Linear(latent_dim, belief_dim)        # belief_dim = n_actions
        forward:  return self.linear(latent)

    Names:
        inputs    latent_dim, belief_dim, latent
        produces  belief_logits [B, belief_dim]
    """

    def __init__(self, latent_dim: int, belief_dim: int) -> None:
        raise NotImplementedError("BeliefHead.__init__")

    def forward(self, latent: Any) -> Any:
        raise NotImplementedError("BeliefHead.forward")


class BattleNet:
    """The full network used by cloning, PPO and ``LearnedBot``.

    Description:
        Holds the encoders and heads, masks illegal actions, samples actions and saves / loads checkpoints
        (weights + the constructor arguments, so ``load`` can rebuild the same shape).
    """

    def __init__(self, obs_dim: int, rules_dim: int, n_actions: int,
                 latent_dim: int = 256, belief_dim: int | None = None) -> None:
        """Create the sub-modules.

        Pseudo-code:
            super().__init__()
            self.config = dict(obs_dim=obs_dim, rules_dim=rules_dim, n_actions=n_actions,
                               latent_dim=latent_dim, belief_dim=belief_dim)
            self.rule_encoder = RuleEncoder(rules_dim, RULES_EMBED_DIM)            # e.g. 32
            self.encoder = BattleEncoder(obs_dim, latent_dim, rules_dim=RULES_EMBED_DIM)
            self.policy = PolicyHead(latent_dim, n_actions)
            self.value_head = ValueHead(latent_dim)
            self.belief = BeliefHead(latent_dim, belief_dim) if belief_dim else None

        Names:
            inputs    obs_dim (features.OBS_DIM), rules_dim (Rules.vector_size()), n_actions (indexer.n_actions)
            produces  self.config, self.rule_encoder, self.encoder, self.policy, self.value_head, self.belief
        """
        self.obs_dim = obs_dim
        self.rules_dim = rules_dim
        self.n_actions = n_actions
        self.latent_dim = latent_dim
        self.belief_dim = belief_dim
        raise NotImplementedError("BattleNet.__init__")

    def masked_policy_logits(self, logits: Any, action_mask: Any) -> Any:
        """Set the logits of illegal actions to -inf so softmax gives them probability 0.

        Pseudo-code:
            return logits.masked_fill(~action_mask.bool(), float("-inf"))

        Names:
            inputs    logits [B, n_actions], action_mask [B, n_actions]
        """
        raise NotImplementedError("BattleNet.masked_policy_logits")

    def forward(self, obs_vec: Any, rules_vec: Any, action_mask: Any) -> BattleNetOutput:
        """Run the whole network on a batch.

        Pseudo-code:
            rules_embed = self.rule_encoder.forward(rules_vec)
            latent = self.encoder.forward(obs_vec, rules_embed)
            logits = self.masked_policy_logits(self.policy.forward(latent), action_mask)
            probs = torch.softmax(logits, dim=-1)
            value = self.value_head.forward(latent)
            belief = self.belief.forward(latent) if self.belief is not None else None
            return BattleNetOutput(logits, probs, value, belief, latent)

        Names:
            uses      self.rule_encoder, self.encoder, self.policy, self.value_head, self.belief,
                      self.masked_policy_logits
            produces  BattleNetOutput
        """
        raise NotImplementedError("BattleNet.forward")

    def act(self, obs_vec: Any, rules_vec: Any, action_mask: Any, *,
            deterministic: bool = False) -> tuple[int, Any, Any, Any]:
        """Choose one action index for a single decision (no gradients).

        Pseudo-code:
            with torch.no_grad():
                out = self.forward(obs_vec.unsqueeze(0), rules_vec.unsqueeze(0), action_mask.unsqueeze(0))
            dist = torch.distributions.Categorical(probs=out.policy_probs[0])
            index = int(out.policy_probs[0].argmax()) if deterministic else int(dist.sample())
            return index, dist.log_prob(torch.tensor(index)), out.value[0], out.policy_probs[0]

        Names:
            uses      self.forward, torch.distributions.Categorical
            produces  index (int), log_prob, value, probs   (log_prob and value are stored for PPO)
        """
        raise NotImplementedError("BattleNet.act")

    def save(self, path: str) -> None:
        """Write weights and constructor arguments.

        Pseudo-code:
            torch.save({"config": self.config, "state_dict": self.state_dict()}, path)
        """
        raise NotImplementedError("BattleNet.save")

    @classmethod
    def load(cls, path: str, map_location: str | None = None) -> "BattleNet":
        """Rebuild a ``BattleNet`` from ``save``.

        Pseudo-code:
            ckpt = torch.load(path, map_location=map_location)
            net = cls(**ckpt["config"])
            net.load_state_dict(ckpt["state_dict"])
            return net
        """
        raise NotImplementedError("BattleNet.load")
