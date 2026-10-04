"""Step 6 - self-play PPO: improve the cloned net by playing against itself, past versions and heuristic bots.

Reward is only at the end of the game (+1 win, -1 loss, 0 draw), so the value head and GAE do the credit
assignment. Track the win rate against Greedy (eval.py) every few dozen updates.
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
from .features import build_features
from .rollout import Episode, Transition, bot_policy_fn, play_episode, stack_transitions


@dataclass
class PPOConfig:
    """PPO hyperparameters.

    Fields:
        gamma            discount per decision (0.99-1.0; games are short)
        gae_lambda       GAE smoothing
        clip_eps         PPO ratio clip
        entropy_coef     exploration bonus
        value_coef       weight of the value loss
        belief_coef      weight of the belief (foe-action) loss; 0 disables it
        lr               Adam learning rate
        n_games_per_update  games collected before each update
        ppo_epochs       passes over the collected batch
        minibatch_size   decisions per gradient step
        max_grad_norm    gradient clipping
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
    max_grad_norm: float = 0.5


def compute_gae(rewards: list[float], values: list[float], dones: list[bool],
                *, gamma: float, gae_lambda: float) -> tuple[list[float], list[float]]:
    """Advantages and value targets for one side's episode (Generalized Advantage Estimation).

    Pseudo-code:
        advantages, returns = [0.0] * len(rewards), [0.0] * len(rewards)
        gae, next_value = 0.0, 0.0
        for t in reversed(range(len(rewards))):
            not_done = 1.0 - float(dones[t])
            delta = rewards[t] + gamma * next_value * not_done - values[t]
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[t] = gae
            returns[t] = gae + values[t]
            next_value = values[t]
        return advantages, returns

    Names:
        inputs    rewards, values, dones (from Episode.transitions), gamma, gae_lambda
        produces  advantages, returns (written to Transition.advantage / Transition.return_)
    """
    raise NotImplementedError("compute_gae")


def ppo_loss(net: BattleNet, batch: dict[str, Any], cfg: PPOConfig) -> tuple[Any, dict[str, float]]:
    """Clipped PPO loss for one minibatch.

    Pseudo-code:
        out = net.forward(batch["obs_vec"], batch["rules_vec"], batch["action_mask"])
        log_probs = torch.log_softmax(out.policy_logits, dim=-1)
        new_log_prob = log_probs.gather(1, batch["action_index"].unsqueeze(1)).squeeze(1)
        adv = (batch["advantage"] - batch["advantage"].mean()) / (batch["advantage"].std() + 1e-8)
        ratio = torch.exp(new_log_prob - batch["old_log_prob"])
        loss_pi = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
        loss_v = F.mse_loss(out.value, batch["return_"])
        entropy = -(out.policy_probs * log_probs.nan_to_num(neginf=0.0)).sum(-1).mean()    # masked -inf -> 0
        loss = loss_pi + cfg.value_coef * loss_v - cfg.entropy_coef * entropy
        if cfg.belief_coef and out.belief_logits is not None:
            loss = loss + cfg.belief_coef * F.cross_entropy(out.belief_logits, batch["foe_action_index"],
                                                            ignore_index=-100)
        return loss, {"loss_pi": ..., "loss_v": ..., "entropy": ..., "clip_frac": ((ratio - 1).abs() > eps).mean()}

    Names:
        inputs    batch keys obs_vec, rules_vec, action_mask, action_index, old_log_prob, advantage, return_,
                  foe_action_index; cfg
        uses      net.forward
        produces  loss, metrics
    """
    raise NotImplementedError("ppo_loss")


def net_policy_fn(net: BattleNet, indexer: ActionIndexer, dex: Dex, *, deterministic: bool = False,
                  stash: dict | None = None) -> Callable:
    """Wrap a net as a ``PolicyFn``; optionally remember log_prob / value of each choice for PPO.

    Pseudo-code:
        def fn(obs, request, side):
            feats = build_features(obs, request, dex, indexer)
            index, log_prob, value, _ = net.act(feats.obs_vec, feats.rules_vec, feats.action_mask,
                                                deterministic=deterministic)
            if stash is not None:
                stash[side] = (log_prob, value)        # play_episode copies these onto the Transition
            return indexer.index_to_action(index, request)
        return fn

    Names:
        uses      features.build_features, net.act, indexer.index_to_action
        produces  fn (PolicyFn), stash[side] = (log_prob, value)
    """
    raise NotImplementedError("net_policy_fn")


class PPOTrainer:
    """Owns the learner net, the optimizer and the opponent pool, and runs collect -> update cycles.

    Attributes:
        net, dex, indexer, pool, cfg, opt (torch.optim.Adam), update_count
    """

    def __init__(self, net: BattleNet, dex: Dex, indexer: ActionIndexer,
                 pool: OpponentPool, cfg: PPOConfig | None = None) -> None:
        """Store the parts and create the optimizer.

        Pseudo-code:
            self.net, self.dex, self.indexer, self.pool = net, dex, indexer, pool
            self.cfg = cfg or PPOConfig()
            self.opt = torch.optim.Adam(net.parameters(), lr=self.cfg.lr)
            self.update_count = 0
        """
        self.net = net
        self.dex = dex
        self.indexer = indexer
        self.pool = pool
        self.cfg = cfg or PPOConfig()
        raise NotImplementedError("PPOTrainer.__init__")

    def collect_selfplay_batch(self, rules_sampler: Callable[[], Rules]) -> list[Transition]:
        """Play ``cfg.n_games_per_update`` games, learner vs a pool opponent, and return the learner's steps.

        Description:
            Alternate the learner between side 0 and side 1. Only the learner's transitions are trained on.
            After each game compute GAE on the learner's episode.

        Pseudo-code:
            transitions = []
            for g in range(self.cfg.n_games_per_update):
                rules = rules_sampler()
                learner_side = g % 2
                opponent = self.pool.sample_opponent(self.net)
                stash = {}
                policies = {learner_side: net_policy_fn(self.net, self.indexer, self.dex, stash=stash),
                            1 - learner_side: (net_policy_fn(opponent, self.indexer, self.dex)
                                               if isinstance(opponent, BattleNet)
                                               else bot_policy_fn(opponent))}  # heuristic bot: call .team() first
                _, episodes = play_episode(self.dex, rules, policies, self.indexer, record=(learner_side,),
                                           stash=stash)
                ep = episodes[0]
                adv, ret = compute_gae([t.reward for t in ep.transitions], [float(t.value) for t in ep.transitions],
                                       [t.done for t in ep.transitions], gamma=self.cfg.gamma,
                                       gae_lambda=self.cfg.gae_lambda)
                for t, a, r in zip(ep.transitions, adv, ret):
                    t.advantage, t.return_ = a, r
                transitions.extend(ep.transitions)
            return transitions

        Names:
            uses      self.pool.sample_opponent, net_policy_fn, rollout.bot_policy_fn, rollout.play_episode,
                      compute_gae
            produces  transitions with log_prob, value, advantage, return_ filled in
        """
        raise NotImplementedError("PPOTrainer.collect_selfplay_batch")

    def update(self, transitions: list[Transition]) -> dict[str, float]:
        """Several PPO epochs over the collected batch.

        Pseudo-code:
            batch = stack_transitions(transitions)
            n = len(transitions)
            for _ in range(self.cfg.ppo_epochs):
                for idx in torch.randperm(n).split(self.cfg.minibatch_size):
                    mb = {k: v[idx] for k, v in batch.items() if v is not None}
                    loss, metrics = ppo_loss(self.net, mb, self.cfg)
                    self.opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                    self.opt.step()
            self.update_count += 1
            return averaged metrics

        Names:
            uses      rollout.stack_transitions, ppo_loss, self.opt
            produces  metrics dict
        """
        raise NotImplementedError("PPOTrainer.update")

    def train(self, n_updates: int, rules_sampler: Callable[[], Rules],
              *, checkpoint_every: int = 50,
              checkpoint_dir: str = "checkpoints/ppo") -> BattleNet:
        """Main loop: collect, update, and every ``checkpoint_every`` updates save + add to the pool.

        Pseudo-code:
            for u in range(1, n_updates + 1):
                transitions = self.collect_selfplay_batch(rules_sampler)
                metrics = self.update(transitions)
                log(u, metrics)
                if u % checkpoint_every == 0:
                    path = f"{checkpoint_dir}/ppo-{u:05d}.pt"
                    self.pool.add_checkpoint(path, self.net, step=u, tag=f"ppo-{u:05d}")
                    self.net.save(f"{checkpoint_dir}/latest.pt")
                    self.pool.save_manifest(f"{checkpoint_dir}/pool.json")
            return self.net

        Names:
            uses      self.collect_selfplay_batch, self.update, self.pool.add_checkpoint,
                      self.pool.save_manifest, BattleNet.save
            produces  checkpoint files, the trained net
        """
        raise NotImplementedError("PPOTrainer.train")
