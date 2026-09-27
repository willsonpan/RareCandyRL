"""Behavior cloning: imitate greedy (or other teacher) actions.

Important names:
  ``CloneDataset``, ``behavior_clone_loss``, ``train_behavior_clone``,
  ``save_clone_checkpoint``
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from engine.dex import Dex

from .features import ActionIndexer
from .model import BattleNet
from .rollout import Transition, collect_greedy_transitions, stack_transitions


class CloneDataset:
    """torch Dataset over ``Transition`` list (implement ``__len__`` / ``__getitem__``).

    Pseudo:
      __getitem__(i) -> dict with obs_vec, rules_vec, action_mask, action_index,
                       optional foe_action_index
    """

    def __init__(self, transitions: list[Transition]) -> None:
        self.transitions = transitions
        raise NotImplementedError("CloneDataset.__init__")

    def __len__(self) -> int:
        raise NotImplementedError("CloneDataset.__len__")

    def __getitem__(self, index: int) -> dict[str, Any]:
        raise NotImplementedError("CloneDataset.__getitem__")


def behavior_clone_loss(net: BattleNet, batch: dict[str, Any], *,
                        belief_weight: float = 0.0) -> tuple[Any, dict[str, float]]:
    """Cross-entropy on teacher ``action_index`` (+ optional belief CE).

    Pseudo:
      out = net.forward(batch["obs_vec"], batch["rules_vec"], batch["action_mask"])
      # use masked logits; CE vs batch["action_index"]
      loss_pi = F.cross_entropy(out.policy_logits, batch["action_index"])
      loss_b = 0
      if belief_weight and out.belief_logits is not None:
          loss_b = F.cross_entropy(out.belief_logits, batch["foe_action_index"])
      loss = loss_pi + belief_weight * loss_b
      return loss, {"loss": ..., "loss_pi": ..., "loss_belief": ...}
    """
    raise NotImplementedError("behavior_clone_loss")


def train_behavior_clone(net: BattleNet, transitions: list[Transition], *,
                         epochs: int = 5, batch_size: int = 256,
                         lr: float = 3e-4, belief_weight: float = 0.0,
                         device: str = "cpu") -> BattleNet:
    """SGD/Adam loop over ``CloneDataset``.

    Pseudo:
      ds = CloneDataset(transitions); loader = DataLoader(...)
      opt = Adam(net.parameters(), lr=lr)
      for epoch in range(epochs):
          for batch in loader:
              loss, metrics = behavior_clone_loss(net, batch, belief_weight=...)
              opt.zero_grad(); loss.backward(); opt.step()
      return net
    """
    raise NotImplementedError("train_behavior_clone")


def run_bc_pipeline(dex: Dex, indexer: ActionIndexer, net: BattleNet, *,
                    n_games: int = 50_000, epochs: int = 5,
                    out_path: str = "checkpoints/bc.pt") -> BattleNet:
    """Collect greedy data -> clone -> save.

    Pseudo:
      transitions = collect_greedy_transitions(dex, n_games, indexer, rules_sampler=...)
      net = train_behavior_clone(net, transitions, epochs=epochs)
      net.save(out_path)
      return net
    """
    raise NotImplementedError("run_bc_pipeline")
