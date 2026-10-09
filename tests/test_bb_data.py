"""battle_bot teacher data on disk - data.py and the collect_bc command.

    python -m pytest tests/test_bb_data.py -v            (or: -m bc)
"""

import json

import pytest

torch = pytest.importorskip("torch")

from battle_bot.data import load_shards, read_meta, save_shard  # noqa: E402
from battle_bot.rollout import collect_teacher_transitions, stack_transitions  # noqa: E402

pytestmark = pytest.mark.bc


def test_shard_round_trip_matches_stack_transitions(bb_dex, bb_indexer, tmp_path):
    data = collect_teacher_transitions(bb_dex, 2, bb_indexer, seed=3)
    game_ids = [0] * (len(data) // 2) + [1] * (len(data) - len(data) // 2)
    save_shard(tmp_path / "shard-00000.npz", data, game_ids)
    loaded = load_shards(tmp_path)
    ref = stack_transitions(data)
    assert loaded["obs_vec"].dtype == torch.float16
    assert torch.allclose(loaded["obs_vec"].float(), ref["obs_vec"], atol=2e-3)
    for k in ("rules_vec", "action_mask", "action_index", "foe_action_index", "reward", "done"):
        assert torch.equal(loaded[k].to(ref[k].dtype), ref[k]), k
    assert loaded["game_id"].tolist() == game_ids
    assert len(load_shards(tmp_path, max_decisions=10)["action_index"]) == 10


@pytest.mark.slow
def test_collect_command_writes_resumable_shards(tmp_path):
    from battle_bot import collect_bc
    args = ["--games", "4", "--workers", "1", "--shard-games", "2", "--out", str(tmp_path)]
    collect_bc.main(args)
    files = sorted(tmp_path.glob("shard-*.npz"))
    assert len(files) == 2 and read_meta(tmp_path)["n_actions"] == 12
    data = load_shards(tmp_path)
    assert data["game_id"].unique().numel() == 4 and int(data["done"].sum()) == 8      # 4 games x 2 sides
    mtime = files[0].stat().st_mtime
    collect_bc.main(args)                                                             # resume: nothing redone
    assert files[0].stat().st_mtime == mtime
    assert json.loads((tmp_path / "meta.json").read_text())["teacher"] == "GreedyBot"


# ---------------------------------------------------------------- streaming (RAM fix 1) and deduplicated rules (fix 3)
@pytest.fixture
def shard_dir(bb_dex, bb_indexer, tmp_path):
    for s in range(4):                                       # 4 shards of 1 game each
        data = collect_teacher_transitions(bb_dex, 1, bb_indexer, seed=10 + s)
        save_shard(tmp_path / f"shard-{s:05d}.npz", data, [s] * len(data))
    return tmp_path


def _rows(batches):
    return sorted((int(g), int(a), round(float(o.float().sum()), 2))
                  for b in batches for g, a, o in zip(b["game_id"], b["action_index"], b["obs_vec"]))


def test_stream_yields_every_decision_once_per_epoch(shard_dir):
    from battle_bot.data import ShardStream, count_decisions, shard_files
    files = shard_files(shard_dir)
    stream = ShardStream(files, batch_size=32, buffer_shards=2, seed=1)
    batches = list(stream)
    assert sum(len(b["action_index"]) for b in batches) == count_decisions(files)
    full = load_shards(shard_dir)
    assert _rows(batches) == _rows([{"game_id": full["game_id"], "action_index": full["action_index"],
                                     "obs_vec": full["obs_vec"]}])
    b = batches[0]
    assert b["obs_vec"].dtype == torch.float32 and b["rules_vec"].shape[1] == full["rules_vec"].shape[1]
    stream.set_epoch(1)
    assert [x["game_id"].tolist() for x in list(stream)] != [x["game_id"].tolist() for x in batches]  # new order


@pytest.mark.filterwarnings("ignore:This DataLoader will create")
def test_stream_splits_files_between_dataloader_workers(shard_dir):
    from battle_bot.data import ShardStream, count_decisions, shard_files
    files = shard_files(shard_dir)
    loader = torch.utils.data.DataLoader(ShardStream(files, batch_size=16), batch_size=None, num_workers=2)
    batches = list(loader)
    assert sum(len(b["action_index"]) for b in batches) == count_decisions(files)        # no duplicates / gaps
    assert sorted({int(g) for b in batches for g in b["game_id"]}) == [0, 1, 2, 3]


def test_split_files_is_by_game_and_disjoint(shard_dir):
    from battle_bot.data import split_files
    train, val = split_files(shard_dir, val_fraction=0.25)
    assert len(val) == 1 and len(train) == 3 and not set(train) & set(val)
    tg = {int(g) for g in load_shards(shard_dir, files=train)["game_id"]}
    vg = {int(g) for g in load_shards(shard_dir, files=val)["game_id"]}
    assert not tg & vg


def test_deduplicated_rules_give_the_same_batches(shard_dir):
    from battle_bot.data import take
    full, compact = load_shards(shard_dir), load_shards(shard_dir, expand_rules=False)
    assert "rules_vec" not in compact and compact["rules_rows"].shape[0] == 1          # one preset -> one row
    idx = torch.tensor([0, 5, 17])
    a, b = take(full, idx), take(compact, idx)
    assert torch.equal(a["rules_vec"], b["rules_vec"]) and torch.equal(a["obs_vec"], b["obs_vec"])
    assert a["obs_vec"].dtype == torch.float32


def test_random_rules_share_samples_rule_sets_without_bag_items():
    from battle_bot.collect_bc import game_rules
    rules = [game_rules("gen3_ou", 1.0, None, seed=0, game=g) for g in range(40)]
    assert len({tuple(r.vector()) for r in rules}) > 30                         # really sampled
    assert not any(r["bag_items"] for r in rules)                               # no slots -> no bag items
    preset_vec = tuple(game_rules("gen3_ou", 0.0, None, 0, 0).vector())
    mixed = [game_rules("gen3_ou", 0.3, None, seed=0, game=g) for g in range(200)]
    assert 0.15 < sum(tuple(r.vector()) != preset_vec for r in mixed) / 200 < 0.45          # ~30% sampled
    assert game_rules("gen3_ou", 0.0, None, seed=0, game=5).vector() == game_rules("gen3_ou", 0.0, None, 1, 9).vector()


def test_value_targets_are_discounted_outcomes():
    import numpy as np
    from battle_bot.data import discounted_outcomes
    reward = np.array([0, 0, 1, 0, -1], dtype=np.int8)
    done = np.array([False, False, True, False, True])
    out = discounted_outcomes(reward, done, gamma=0.5)
    assert out.tolist() == pytest.approx([0.25, 0.5, 1.0, -0.5, -1.0])


def test_search_labels_round_trip(bb_dex, bb_indexer, tmp_path):
    import numpy as np

    from battle_bot.collect_search import label_game
    from battle_bot.data import ShardStream
    from battle_bot.search import SearchConfig
    from engine import Rules
    trs, targets, values, _ = label_game(bb_dex, bb_indexer, Rules(preset="gen3_ou"), 3, 0,
                                         SearchConfig(rollouts=1, depth=1, candidates=2))
    assert trs and trs[-1].done and len(targets) == len(trs) == len(values)
    save_shard(tmp_path / "shard-00000.npz", trs, [0] * len(trs),
               extra={"target_probs": np.stack(targets).astype(np.float16),
                      "search_value": np.asarray(values, dtype=np.float32)})
    data = load_shards(tmp_path)
    assert tuple(data["target_probs"].shape) == (len(trs), bb_indexer.n_actions)
    assert torch.allclose(data["target_probs"].sum(dim=-1), torch.ones(len(trs)), atol=1e-2)
    assert not (data["target_probs"] * (~data["action_mask"]).float()).any()  # never on an illegal action
    batch = next(iter(ShardStream([tmp_path / "shard-00000.npz"], batch_size=8)))
    assert {"target_probs", "search_value"} <= set(batch)
