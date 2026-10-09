"""Step 4 - behaviour cloning: train the network to copy GreedyBot, as a starting point for PPO.

Goal: the clone, playing its most likely action, gets close to Greedy's own results
(about 66% against Max Damage and 90% against Random on gen 3 OU, ~50% against Greedy itself).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from engine.dex import Dex

from . import data as bc_data
from .features import ActionIndexer
from .model import BattleNet
from .rollout import IGNORE_INDEX, Transition, collect_teacher_transitions

VAL_FRACTION = 0.05          # share of games held out for validation
VAL_BATCH = 4096             # validation batch size (no gradients, so it can be large)
VALUE_WEIGHT = 0.5           # weight of the value-head loss during cloning


def teacher_returns(transitions: list[Transition], gamma: float = bc_data.VALUE_GAMMA) -> list[float]:
    """Value targets for in-memory teacher data: each side's final result discounted by the steps left."""
    reward = np.array([t.reward for t in transitions], dtype=np.float32)
    done = np.array([t.done for t in transitions], dtype=bool)
    return bc_data.discounted_outcomes(reward, done, gamma).tolist()


class CloneDataset(Dataset):
    """A ``torch.utils.data.Dataset`` over recorded decisions (one item = one decision).

    For data on disk, ``data.ShardStream`` streams ready-made batches instead (constant RAM).
    """

    def __init__(self, transitions: list[Transition]) -> None:
        self.transitions = transitions
        self.returns = teacher_returns(transitions)

    def __len__(self) -> int:
        return len(self.transitions)

    def __getitem__(self, index: int) -> dict[str, Any]:
        t = self.transitions[index]
        return {"obs_vec": t.features.obs_vec, "rules_vec": t.features.rules_vec,
                "action_mask": t.features.action_mask, "action_index": t.action_index,
                "foe_action_index": IGNORE_INDEX if t.foe_action_index is None else t.foe_action_index,
                "return_": torch.tensor(self.returns[index], dtype=torch.float32)}


def behavior_clone_loss(net: BattleNet, batch: dict[str, Any], *,
                        belief_weight: float = 0.0, value_weight: float = VALUE_WEIGHT) -> tuple[Any, dict[str, float]]:
    """Cross-entropy towards the teacher's action, plus the value head on the game outcome (so PPO starts with a
    useful critic) and the optional belief (opponent-action) loss.

    Search data (collect_search.py) carries soft labels: the policy is fitted to ``target_probs`` (softmax of the
    rollout values) and the value head to ``search_value`` (the searched position's value, far less noisy than the
    game result). ``action_index`` is then the best searched action, which the accuracy measures."""
    out = net(batch["obs_vec"], batch["rules_vec"], batch["action_mask"])
    target = batch.get("target_probs")
    if target is not None:
        log_probs = torch.log_softmax(out.policy_logits, dim=-1).masked_fill(target <= 0, 0.0)
        loss_pi = -(target * log_probs).sum(dim=-1).mean()
    else:
        loss_pi = F.cross_entropy(out.policy_logits, batch["action_index"])
    loss_v = torch.zeros((), device=loss_pi.device)
    value_target = batch.get("search_value", batch.get("return_"))
    if value_weight and value_target is not None:
        loss_v = F.mse_loss(out.value, value_target)
    loss_belief = torch.zeros((), device=loss_pi.device)
    foe = batch["foe_action_index"]
    if belief_weight and out.belief_logits is not None and bool((foe != IGNORE_INDEX).any()):
        loss_belief = F.cross_entropy(out.belief_logits, foe, ignore_index=IGNORE_INDEX)
    loss = loss_pi + value_weight * loss_v + belief_weight * loss_belief
    accuracy = (out.policy_logits.argmax(dim=-1) == batch["action_index"]).float().mean()
    return loss, {"loss": loss.item(), "loss_pi": loss_pi.item(), "loss_v": loss_v.item(),
                  "loss_belief": loss_belief.item(), "accuracy": accuracy.item()}


def split_by_game(transitions: list[Transition], val_fraction: float = VAL_FRACTION
                  ) -> tuple[list[Transition], list[Transition]]:
    """Hold out the last games (each game = its sides' episodes, ending with two ``done`` steps).

    Fewer than two games: everything is training data and validation is skipped.
    """
    ends = [i + 1 for i, t in enumerate(transitions) if t.done]
    games = ends[1::2]                                   # index just after each complete game
    if len(games) < 2:
        return transitions, []
    n_val = max(1, round(len(games) * val_fraction))
    cut = games[-n_val - 1]
    return transitions[:cut], transitions[cut:]


def _to(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {k: v.to(device) for k, v in batch.items()}


def evaluate(net: BattleNet, batches: Iterable[dict[str, Any]], device: str = "cpu") -> tuple[float, float]:
    """(accuracy, value loss) on held-out data: share of decisions where the top action is the teacher's, and the
    value head's mean squared error against the discounted outcome (NaN without data)."""
    was_training = net.training
    net.eval()
    right = total = 0
    sq = 0.0
    with torch.no_grad():
        for batch in batches:
            batch = _to(batch, device)
            out = net(batch["obs_vec"], batch["rules_vec"], batch["action_mask"])
            right += int((out.policy_logits.argmax(dim=-1) == batch["action_index"]).sum())
            total += len(batch["action_index"])
            if "return_" in batch:
                sq += float(((out.value - batch["return_"]) ** 2).sum())
    net.train(was_training)
    if not total:
        return float("nan"), float("nan")
    return right / total, sq / total


def evaluate_accuracy(net: BattleNet, batches: Iterable[dict[str, Any]], device: str = "cpu") -> float:
    """Share of decisions where the net's top action is the teacher's (NaN without data)."""
    return evaluate(net, batches, device)[0]


def epoch_lr(lr: float, epoch: int, epochs: int, floor: float = 0.05) -> float:
    """Cosine decay from ``lr`` (first epoch) towards ``floor`` x ``lr`` (last epoch): the late epochs settle the
    clone instead of bouncing around (validation accuracy otherwise jumps by several points between epochs)."""
    if epochs <= 1:
        return lr
    return lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * epoch / (epochs - 1))))


def fit(net: BattleNet, train_batches: Callable[[], Iterable], val_batches: Callable[[], Iterable], *,
        epochs: int, lr: float, belief_weight: float, device: str,
        set_epoch: Callable[[int], None] | None = None, value_weight: float = VALUE_WEIGHT,
        history: list[dict[str, float]] | None = None) -> BattleNet:
    """The shared training loop: ``train_batches()`` / ``val_batches()`` give one epoch's batches. ``history``: gets
    one record per epoch (train / validation accuracy, validation value loss)."""
    net.to(device)
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for epoch in range(epochs):
        for group in opt.param_groups:
            group["lr"] = epoch_lr(lr, epoch, epochs)
        if set_epoch is not None:
            set_epoch(epoch)                             # ShardStream: a new order every epoch
        loss_sum = acc_sum = v_sum = steps = 0
        for batch in train_batches():
            loss, metrics = behavior_clone_loss(net, _to(batch, device), belief_weight=belief_weight,
                                                value_weight=value_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum, acc_sum, steps = loss_sum + metrics["loss"], acc_sum + metrics["accuracy"], steps + 1
            v_sum += metrics["loss_v"]
        val_acc, val_v = evaluate(net, val_batches(), device)
        print(f"epoch {epoch + 1}/{epochs}: train loss {loss_sum / max(steps, 1):.4f}, "
              f"train accuracy {acc_sum / max(steps, 1):.3f}, value loss {v_sum / max(steps, 1):.3f}, "
              f"validation accuracy {val_acc:.3f}, validation value loss {val_v:.3f}", flush=True)
        if history is not None:
            history.append({"epoch": epoch + 1, "train_accuracy": acc_sum / max(steps, 1),
                            "val_accuracy": val_acc, "val_value_loss": val_v})
    return net


def train_behavior_clone(net: BattleNet, transitions: list[Transition], *,
                         epochs: int = 5, batch_size: int = 256,
                         lr: float = 3e-4, belief_weight: float = 0.0,
                         device: str = "cpu", value_weight: float = VALUE_WEIGHT) -> BattleNet:
    """Train on in-memory transitions (split by game, ~95/5)."""
    train, val = split_by_game(transitions)
    train_loader = DataLoader(CloneDataset(train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(CloneDataset(val), batch_size=VAL_BATCH) if val else []
    return fit(net, lambda: train_loader, lambda: val_loader, epochs=epochs, lr=lr,
               belief_weight=belief_weight, device=device, value_weight=value_weight)


def train_from_shards(net: BattleNet, data_dir: str, *, epochs: int = 5, batch_size: int = 256,
                      lr: float = 3e-4, belief_weight: float = 0.0, device: str = "cpu",
                      num_workers: int = 0, value_weight: float = VALUE_WEIGHT,
                      split: tuple[list[Path], list[Path]] | None = None,
                      history: list[dict[str, float]] | None = None) -> BattleNet:
    """Train on ``collect_bc`` shards: stream the training shards, keep the (small) validation shards in RAM.
    ``split``: (training files, validation files) instead of the folder's own split, e.g. to train on a part of the
    data and still validate on the same games."""
    train_files, val_files = split or bc_data.split_files(data_dir, val_fraction=VAL_FRACTION)
    stream = bc_data.ShardStream(train_files, batch_size=batch_size)
    train_loader = DataLoader(stream, batch_size=None, num_workers=num_workers)
    val = bc_data.load_shards(data_dir, files=val_files, expand_rules=False) if val_files else None

    def val_batches() -> list[dict[str, Any]]:
        if val is None:
            return []
        n = len(val["action_index"])
        return [bc_data.take(val, torch.arange(i, min(n, i + VAL_BATCH))) for i in range(0, n, VAL_BATCH)]

    return fit(net, lambda: train_loader, val_batches, epochs=epochs, lr=lr, belief_weight=belief_weight,
               device=device, set_epoch=stream.set_epoch, value_weight=value_weight, history=history)


def run_bc_pipeline(dex: Dex, indexer: ActionIndexer, net: BattleNet, *,
                    n_games: int = 50_000, epochs: int = 5,
                    out_path: str = "checkpoints/bc.pt", data_dir: str | None = None,
                    batch_size: int = 256, lr: float = 3e-4, belief_weight: float = 0.0,
                    device: str = "cpu", num_workers: int = 0, value_weight: float = VALUE_WEIGHT) -> BattleNet:
    """Teacher data (``data_dir`` shards, or ``n_games`` played in memory) -> training -> ``net.save(out_path)``."""
    if data_dir:
        train_from_shards(net, data_dir, epochs=epochs, batch_size=batch_size, lr=lr,
                          belief_weight=belief_weight, device=device, num_workers=num_workers,
                          value_weight=value_weight)
    else:
        transitions = collect_teacher_transitions(dex, n_games, indexer, seed=0)
        train_behavior_clone(net, transitions, epochs=epochs, batch_size=batch_size, lr=lr,
                             belief_weight=belief_weight, device=device, value_weight=value_weight)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    net.cpu().save(out_path)
    return net