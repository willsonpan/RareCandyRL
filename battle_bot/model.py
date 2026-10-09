"""Step 2 - the network: rule encoder + battle encoder + policy, value and (optional) belief heads.

Input sizes come from step 1: ``features.OBS_DIM`` (observation), ``Rules.vector_size()`` (rules),
``ActionIndexer.n_actions`` (actions).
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


def slot_feature_index() -> tuple[list[list[int]], list[list[int]]]:
    """Positions in ``obs_vec`` of each move slot's and each switch slot's own facts: its mechanics numbers
    (damage, KO chance, move order ... / the switch-in's matchup), Greedy's relative score and choice flag for that
    slot, plus the current matchup numbers shared by all slots."""
    from .features import (GREEDY_SLOTS, MAX_MOVES, MAX_TEAM, MECH_BENCH_KEYS, MECH_CTX_KEYS, MECH_DIM,
                           MECH_MOVE_KEYS, STATE_DIM)
    mech = STATE_DIM - MECH_DIM
    n_ctx, n_move, n_bench = len(MECH_CTX_KEYS), len(MECH_MOVE_KEYS), 1 + len(MECH_BENCH_KEYS)
    ctx = [mech] + [mech + 1 + k for k in range(n_ctx)]                  # valid flag + matchup numbers
    moves_start = mech + 1 + n_ctx
    bench_start = moves_start + MAX_MOVES * n_move
    rel, best, sw = STATE_DIM, STATE_DIM + GREEDY_SLOTS, MAX_MOVES + 2
    move_idx = [[moves_start + j * n_move + k for k in range(n_move)] + [rel + j, best + j] + ctx
                for j in range(MAX_MOVES)]
    switch_idx = [[bench_start + p * n_bench + k for k in range(n_bench)] + [rel + sw + p, best + sw + p] + ctx
                  for p in range(MAX_TEAM)]
    return move_idx, switch_idx


class SlotScorer(nn.Module):
    """One small MLP shared by every slot of a kind: score = f(latent, the slot's own facts). Its last layer starts
    at zero, so a fresh scorer adds nothing until it is trained."""

    def __init__(self, latent_dim: int, in_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim + in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, latent: Any, feats: Any) -> Any:                  # [B, L], [B, S, F] -> [B, S]
        x = torch.cat([latent.unsqueeze(1).expand(-1, feats.shape[1], -1), feats], dim=-1)
        return self.net(x).squeeze(-1)


class ActionScorer(nn.Module):
    """Per-action scores added to the policy head's logits (moves 0-3 and switches to team positions 0-5).

    The plain policy head must learn every slot's preference from one shared summary; here the same weights score
    each move from that move's own numbers, so "the second-best move is better when it moves first and KOs" is
    learned once for all slots, from far fewer examples. Starts as a no-op (see SlotScorer)."""

    def __init__(self, latent_dim: int, n_actions: int) -> None:
        super().__init__()
        move_idx, switch_idx = slot_feature_index()
        self.register_buffer("move_idx", torch.tensor(move_idx, dtype=torch.long), persistent=False)
        self.register_buffer("switch_idx", torch.tensor(switch_idx, dtype=torch.long), persistent=False)
        self.moves = SlotScorer(latent_dim, len(move_idx[0]))
        self.switches = SlotScorer(latent_dim, len(switch_idx[0]))
        self.n_actions = n_actions

    def forward(self, latent: Any, obs_vec: Any) -> Any:                 # -> [B, n_actions]
        m = self.moves(latent, obs_vec[:, self.move_idx])               # [B, 4]
        s = self.switches(latent, obs_vec[:, self.switch_idx])          # [B, 6]
        b = obs_vec.shape[0]
        rest = self.n_actions - (m.shape[1] + 2 + s.shape[1])           # bag items: no extra score
        return torch.cat([m, latent.new_zeros(b, 2), s, latent.new_zeros(b, rest)], dim=-1)


class BattleNet(nn.Module):
    """The full network used by cloning, PPO and LearnedBot."""

    def __init__(self, obs_dim: int, rules_dim: int, n_actions: int,
                 latent_dim: int = 256, belief_dim: int | None = None, action_head: bool = False,
                 greedy_anchor: float = 0.0) -> None:
        """Create the encoders and heads; ``self.config`` lets ``load`` rebuild the same shapes.
        ``action_head``: add the per-action scorer (ActionScorer) to the policy.
        ``greedy_anchor``: add ``greedy_anchor`` x (Greedy's choice flag + its relative score) to every move and
        switch logit, so the network starts from Greedy's own ranking and has to be pushed off it by consistent
        labels. Measured: no effect on the Greedy clone, which already plays a top-scored Greedy move at every
        decision (and Greedy's exact move 94.9% of the time - the rest are ties); trained on search labels it keeps
        the network a little closer to Greedy (held-out agreement with the search 57% instead of 55%) without lifting
        its play. No weights: it can be switched on for any checkpoint (``load(path, greedy_anchor=...)``)."""
        super().__init__()
        self.config = dict(obs_dim=obs_dim, rules_dim=rules_dim, n_actions=n_actions,
                           latent_dim=latent_dim, belief_dim=belief_dim)
        if action_head or greedy_anchor:
            from .features import GREEDY_SLOTS, OBS_DIM
            if obs_dim != OBS_DIM or n_actions < GREEDY_SLOTS:
                raise ValueError(f"the action head and the Greedy anchor read the current observation layout "
                                 f"({OBS_DIM} numbers, >= {GREEDY_SLOTS} actions), got {obs_dim} / {n_actions}")
        if action_head:
            self.config["action_head"] = True
        self.greedy_anchor = float(greedy_anchor)
        if self.greedy_anchor:
            self.config["greedy_anchor"] = self.greedy_anchor
        self.rule_encoder = RuleEncoder(rules_dim, RULES_EMBED)
        self.encoder = BattleEncoder(obs_dim, latent_dim, RULES_EMBED)
        self.policy, self.value_head = PolicyHead(latent_dim, n_actions), ValueHead(latent_dim)
        self.belief = BeliefHead(latent_dim, belief_dim) if belief_dim else None
        self.scorer = ActionScorer(latent_dim, n_actions) if action_head else None

    def masked_policy_logits(self, logits: Any, action_mask: Any) -> Any:
        """Set illegal actions' logits to -inf so softmax gives them probability 0."""
        return logits.masked_fill(~action_mask, float("-inf"))

    def greedy_prior(self, obs_vec: Any) -> Any:
        """[B, n_actions]: per base action slot, Greedy's choice flag + its score relative to its best (in [-1, 0]),
        read from the observation's Greedy block (features.greedy_block); 0 for bag items, which have no slot."""
        from .features import GREEDY_SLOTS, STATE_DIM
        rel = obs_vec[:, STATE_DIM:STATE_DIM + GREEDY_SLOTS]
        best = obs_vec[:, STATE_DIM + GREEDY_SLOTS:STATE_DIM + 2 * GREEDY_SLOTS]
        rest = self.config["n_actions"] - GREEDY_SLOTS
        return torch.cat([best + rel, obs_vec.new_zeros(obs_vec.shape[0], rest)], dim=-1)

    def forward(self, obs_vec: Any, rules_vec: Any, action_mask: Any) -> BattleNetOutput:
        """Run the encoders and heads on a batch; illegal actions get probability 0."""
        embed = self.rule_encoder(rules_vec)
        latent = self.encoder(obs_vec, embed)
        raw = self.policy(latent)
        if self.scorer is not None:
            raw = raw + self.scorer(latent, obs_vec)
        if self.greedy_anchor:
            raw = raw + self.greedy_anchor * self.greedy_prior(obs_vec)
        logits = self.masked_policy_logits(raw, action_mask)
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
    def load(cls, path: str, map_location: str | None = None, **overrides: Any) -> "BattleNet":
        """Rebuild the net from ``save``'s config and load its weights (returned in training mode).
        ``overrides`` change the config, e.g. ``action_head=True`` adds a fresh (no-op) action scorer to a
        checkpoint trained without one, ``greedy_anchor=2.0`` anchors it to Greedy; every other weight must still
        fit."""
        ckpt = torch.load(path, map_location=map_location)
        net = cls(**{**ckpt["config"], **overrides})
        if not overrides:
            net.load_state_dict(ckpt["state_dict"])
            return net
        missing, unexpected = net.load_state_dict(ckpt["state_dict"], strict=False)
        bad = [k for k in missing if not k.startswith("scorer.")] + list(unexpected)
        if bad:
            raise ValueError(f"{path}: weights do not fit the changed net: {bad[:5]}")
        return net