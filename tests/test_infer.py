"""Opponent-set inference: features use public information only, labels, model, metrics, a tiny end-to-end run."""

import numpy as np
import pytest

from battle_bot import collect_rl, infer_data, records, train_infer


def _records(n: int = 3, seed: int = 21_900_000):
    cfg = collect_rl.config(collect_rl.parse_args(["--out", "unused", "--labels-per-game", "0", "--mix", "greedy=1",
                                                   "--seed", str(seed)]))
    return [collect_rl.collect_game(cfg["seed"] + i, cfg)[0] for i in range(n)]


def test_features_use_only_public_information():
    voc, nats = infer_data.vocabs(), infer_data.natures()
    for rec in _records():
        rows = {k: [] for k in infer_data.KEYS}
        n = infer_data.add_examples(rec, rows, 4, "both", voc, nats)
        assert n == len(rows["species"]) > 0
        for i in range(n):
            true_moves = {m for m in rows["y_moves"][i] if m > 0}
            used = {m for m in rows["rmoves"][i] if m > 0}
            assert used <= true_moves                               # only moves it has actually used
            if not rows["rev_item"][i]:
                assert rows["ritem"][i] == 0                        # an unrevealed item is not an input
            if not rows["rev_ability"][i]:
                assert rows["rability"][i] == 0
            assert rows["species"][i] > 0 and np.all(np.isfinite(rows["num"][i]))


def test_ev_bins():
    assert [infer_data.ev_bin(v) for v in (0, 3, 4, 99, 100, 199, 200, 252)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_model_and_loss():
    torch = pytest.importorskip("torch")
    from battle_bot.infer_net import InferNet, infer_loss
    net = InferNet(50, 60, 20, 15, 25, 10, emb=8, hidden=16)
    b = 7
    out = net(torch.randint(1, 50, (b,)), torch.randint(0, 60, (b, 4)), torch.randint(0, 20, (b,)),
              torch.randint(0, 15, (b,)), torch.randint(0, 50, (b, 5)), torch.randn(b, 10))
    assert out["moves"].shape == (b, 60) and out["ev"].shape == (b, 6, 4) and out["nature"].shape == (b, 25)
    loss, parts = infer_loss(out, torch.randint(1, 60, (b, 4)), torch.randint(-1, 20, (b,)),
                             torch.randint(-1, 15, (b,)), torch.randint(-1, 25, (b,)), torch.randint(-1, 4, (b, 6)))
    assert torch.isfinite(loss) and set(parts) == {"moves", "item", "ability", "nature", "ev"}


def test_move_recall_counts_only_hidden_moves():
    p = np.zeros((2, 10))
    y = np.array([[1, 2, 3, 4], [5, 6, 0, 0]])
    r = np.array([[1, 0, 0, 0], [0, 0, 0, 0]])
    p[0, [2, 3, 4]] = 1.0                          # all three hidden moves found
    p[1, [5, 7]] = 1.0                             # one of two
    assert train_infer.move_recall(p, r, y) == (4, 5)


def test_end_to_end_tiny(tmp_path):
    pytest.importorskip("torch")
    recs = _records(4)
    recdir, infdir = tmp_path / "rec", tmp_path / "inf"
    records.write_shard(recdir / "shard-00001.jsonl.gz", recs[:2])
    records.write_shard(recdir / "shard-00010.jsonl.gz", recs[2:])          # number 10: held out
    infer_data.main(["--records", str(recdir), "--out", str(infdir), "--workers", "1", "--steps", "3"])
    train_infer.main(["--data", str(infdir), "--out", str(tmp_path / "m.pt"), "--epochs", "1", "--device", "cpu",
                      "--batch-size", "64", "--hidden", "32", "--emb", "8"])
    assert (tmp_path / "m.pt").exists()