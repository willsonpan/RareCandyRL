"""Search-label pipeline end to end: collect_search -> train_bc --init (PyTorch needed)."""

import pytest

torch = pytest.importorskip("torch")

from battle_bot import collect_search, train_bc  # noqa: E402
from battle_bot.data import load_shards, read_meta  # noqa: E402

pytestmark = pytest.mark.slow


def test_collect_search_then_distill(bb_checkpoint, tmp_path):
    out = tmp_path / "search"
    collect_search.main(["--games", "4", "--shard-games", "1", "--workers", "1", "--rollouts", "1", "--depth", "1",
                         "--candidates", "2", "--out", str(out)])
    meta = read_meta(out)
    assert meta["teacher"] == "search" and meta["search"]["rollouts"] == 1
    data = load_shards(out)
    assert {"target_probs", "search_value"} <= set(data) and len(data["action_index"]) > 0
    ckpt = tmp_path / "distilled.pt"
    train_bc.main(["--data", str(out), "--init", bb_checkpoint, "--epochs", "1", "--batch-size", "16",
                   "--out", str(ckpt), "--device", "cpu"])
    assert ckpt.exists()


def test_dagger_labels_then_action_head_training(bb_checkpoint, tmp_path):
    from battle_bot.model import BattleNet
    out = tmp_path / "dagger"
    collect_search.main(["--games", "2", "--shard-games", "1", "--workers", "1", "--rollouts", "1", "--depth", "1",
                         "--candidates", "2", "--base-checkpoint", bb_checkpoint, "--play", "network", "--out", str(out)])
    assert len(load_shards(out)["action_index"]) > 0
    ckpt = tmp_path / "ah.pt"
    train_bc.main(["--data", str(out), "--init", bb_checkpoint, "--action-head", "--epochs", "1", "--batch-size", "16",
                   "--out", str(ckpt), "--device", "cpu"])
    assert BattleNet.load(str(ckpt)).scorer is not None
