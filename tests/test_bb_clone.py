"""battle_bot step 4 - clone.py (behaviour cloning from GreedyBot).

    python -m pytest tests/test_bb_clone.py -v           (or: -m bc)
"""

import pytest

torch = pytest.importorskip("torch")

from bb_helpers import needs  # noqa: E402

from battle_bot.clone import (CloneDataset, behavior_clone_loss, run_bc_pipeline,  # noqa: E402
                              train_behavior_clone)
from battle_bot.model import BattleNet  # noqa: E402
from battle_bot.rollout import collect_teacher_transitions  # noqa: E402

pytestmark = pytest.mark.bc


@pytest.fixture
def teacher_data(bb_dex, bb_indexer):
    return needs(collect_teacher_transitions, bb_dex, 2, bb_indexer, seed=0)


def test_dataset_items_and_batching(teacher_data):
    ds = needs(CloneDataset, teacher_data)
    assert len(ds) == len(teacher_data)
    item = ds[0]
    assert {"obs_vec", "rules_vec", "action_mask", "action_index", "foe_action_index", "return_"} <= set(item)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
    assert batch["obs_vec"].shape[0] == 4 and batch["action_mask"].dtype == torch.bool


def test_loss_is_a_differentiable_scalar(bb_net, teacher_data):
    batch = next(iter(torch.utils.data.DataLoader(needs(CloneDataset, teacher_data), batch_size=16)))
    for w in (0.0, 0.5):                                                     # without / with the belief loss
        loss, metrics = needs(behavior_clone_loss, bb_net, batch, belief_weight=w)
        assert loss.dim() == 0 and torch.isfinite(loss)
        assert 0.0 <= metrics["accuracy"] <= 1.0
        bb_net.zero_grad()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in bb_net.parameters())


@pytest.mark.slow
def test_training_fits_the_teacher(bb_net, teacher_data):
    # a few hundred decisions must be learnable: accuracy on the training games goes up clearly
    from battle_bot.clone import split_by_game
    train, _ = split_by_game(teacher_data)
    batch = next(iter(torch.utils.data.DataLoader(needs(CloneDataset, train), batch_size=len(train))))
    before = needs(behavior_clone_loss, bb_net, batch)[1]["accuracy"]
    needs(train_behavior_clone, bb_net, teacher_data, epochs=40, batch_size=64, lr=1e-3)
    after = behavior_clone_loss(bb_net, batch)[1]["accuracy"]
    assert after > max(before + 0.2, 0.6)


@pytest.mark.slow
def test_pipeline_writes_a_loadable_checkpoint(bb_dex, bb_indexer, bb_net, tmp_path):
    out = tmp_path / "bc.pt"
    needs(run_bc_pipeline, bb_dex, bb_indexer, bb_net, n_games=1, epochs=1, out_path=str(out))
    assert out.exists()
    assert BattleNet.load(str(out)).config == bb_net.config


def test_epoch_lr_decays_from_lr_to_a_small_floor():
    from battle_bot.clone import epoch_lr
    lrs = [epoch_lr(1e-3, e, 8) for e in range(8)]
    assert lrs[0] == pytest.approx(1e-3) and lrs[-1] == pytest.approx(5e-5)
    assert all(a > b for a, b in zip(lrs, lrs[1:]))
    assert epoch_lr(1e-3, 0, 1) == 1e-3


def test_soft_targets_and_search_value_drive_the_loss(bb_net, teacher_data):
    batch = next(iter(torch.utils.data.DataLoader(needs(CloneDataset, teacher_data), batch_size=16)))
    mask = batch["action_mask"].float()
    batch["target_probs"] = mask / mask.sum(dim=-1, keepdim=True)          # uniform over the legal actions
    batch["search_value"] = torch.full_like(batch["return_"], 0.5)
    loss, metrics = needs(behavior_clone_loss, bb_net, batch)
    assert loss.dim() == 0 and torch.isfinite(loss) and metrics["loss_pi"] > 0
    bb_net.zero_grad()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in bb_net.parameters())
