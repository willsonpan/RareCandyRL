"""Step 4 - behaviour cloning: train the network to copy the Greedy bot (warm start for PPO).

Success check: the cloned net, played greedily, should come close to Greedy's own results
(about 66% against Max Damage and 90% against Random on the gen 3 OU preset).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from engine.dex import Dex

from .features import ActionIndexer
from .model import BattleNet
from .rollout import Transition, collect_teacher_transitions, stack_transitions


class CloneDataset:
    """A ``torch.utils.data.Dataset`` over recorded transitions.

    Description:
        Subclass ``Dataset``. Each item is one decision: the inputs, the teacher's action index and the
        belief label.

    Pseudo-code:
        __init__(transitions):  self.transitions = transitions
        __len__():              return len(self.transitions)
        __getitem__(i):         t = self.transitions[i]
                                return {"obs_vec": t.features.obs_vec, "rules_vec": t.features.rules_vec,
                                        "action_mask": t.features.action_mask, "action_index": t.action_index,
                                        "foe_action_index": t.foe_action_index if t.foe_action_index is not None
                                                            else -100}

    Names:
        inputs    list[Transition] from rollout.collect_teacher_transitions
        produces  item dicts with keys obs_vec, rules_vec, action_mask, action_index, foe_action_index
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
    """Loss for one batch: cross-entropy towards the teacher's action (+ optional belief loss).

    Pseudo-code:
        out = net.forward(batch["obs_vec"], batch["rules_vec"], batch["action_mask"])
        loss_pi = F.cross_entropy(out.policy_logits, batch["action_index"])
        loss_belief = torch.tensor(0.0)
        if belief_weight and out.belief_logits is not None:
            loss_belief = F.cross_entropy(out.belief_logits, batch["foe_action_index"], ignore_index=-100)
        loss = loss_pi + belief_weight * loss_belief
        accuracy = (out.policy_logits.argmax(-1) == batch["action_index"]).float().mean()
        return loss, {"loss": loss.item(), "loss_pi": loss_pi.item(),
                      "loss_belief": loss_belief.item(), "accuracy": accuracy.item()}

    Names:
        inputs    batch keys obs_vec, rules_vec, action_mask, action_index, foe_action_index; belief_weight
        uses      net.forward, F.cross_entropy
        produces  loss (tensor), metrics (dict)
    """
    raise NotImplementedError("behavior_clone_loss")


def train_behavior_clone(net: BattleNet, transitions: list[Transition], *,
                         epochs: int = 5, batch_size: int = 256,
                         lr: float = 3e-4, belief_weight: float = 0.0,
                         device: str = "cpu") -> BattleNet:
    """Standard supervised training loop over the cloning dataset.

    Description:
        Hold out ~5% of the transitions (by game, not by step) to watch for over-fitting; report teacher-action
        accuracy on it each epoch.

    Pseudo-code:
        train_set, val_set = split_by_game(transitions, 0.95)
        loader = DataLoader(CloneDataset(train_set), batch_size=batch_size, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        net.to(device)
        for epoch in range(epochs):
            net.train()
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                loss, metrics = behavior_clone_loss(net, batch, belief_weight=belief_weight)
                opt.zero_grad(); loss.backward(); opt.step()
            print(epoch, evaluate_accuracy(net, val_set))
        return net

    Names:
        inputs    net, transitions, epochs, batch_size, lr, belief_weight, device
        uses      CloneDataset, DataLoader, torch.optim.Adam, behavior_clone_loss, helpers split_by_game and
                  evaluate_accuracy (write them here)
        produces  the trained net
    """
    raise NotImplementedError("train_behavior_clone")


def run_bc_pipeline(dex: Dex, indexer: ActionIndexer, net: BattleNet, *,
                    n_games: int = 50_000, epochs: int = 5,
                    out_path: str = "checkpoints/bc.pt") -> BattleNet:
    """Collect teacher games, train, save the checkpoint.

    Pseudo-code:
        transitions = collect_teacher_transitions(dex, n_games, indexer, rules_sampler=None)   # gen 3 OU first
        net = train_behavior_clone(net, transitions, epochs=epochs)
        net.save(out_path)
        return net

    Names:
        uses      rollout.collect_teacher_transitions, train_behavior_clone, BattleNet.save
        produces  checkpoint file at out_path
    """
    raise NotImplementedError("run_bc_pipeline")
