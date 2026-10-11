"""battle_bot.rl_dataset: records replayed and encoded into training rows."""

import numpy as np

from battle_bot import collect_rl, rl_dataset
from battle_bot.records import write_shard


def _records(tmp_path, games=4):
    cfg = collect_rl.config(collect_rl.parse_args(["--label-rollouts", "1", "--mix", "greedy=1,random=1"]))
    recs = [collect_rl.collect_game(20_000_000 + k, cfg)[0] for k in range(games)]
    src = tmp_path / "rec"
    half = games // 2
    write_shard(src / "shard-00000.jsonl.gz", recs[:half])
    write_shard(src / "shard-00001.jsonl.gz", recs[half:])
    return src, recs


def _encoded(tmp_path, games=4):
    src, recs = _records(tmp_path, games)
    enc = tmp_path / "enc"
    rl_dataset.main(["--records", str(src), "--out", str(enc), "--workers", "1"])
    return enc, recs


def test_rows_carry_results_labels_and_greedys_choice(tmp_path):
    enc, recs = _encoded(tmp_path)
    d = rl_dataset.load(rl_dataset.enc_files(enc))
    assert len(d["z"]) >= sum(len(r.steps) for r in recs)          # one side per step, plus labelled extras
    q = d["q"].astype(np.float32)
    lab = np.isfinite(q).any(1)
    assert lab.sum() == sum(len(r.labels) for r in recs)
    assert not np.isfinite(q[~lab]).any()
    for k in np.flatnonzero(lab):
        legal = d["legal"][k]
        assert np.isfinite(q[k][legal]).all() and not np.isfinite(q[k][~legal]).any()
        g = d["greedy_slot"][k]
        assert g >= 0 and legal[g] and d["v_oracle"][k] == d["q"][k][g]
    winners = {r.seed: r.winner for r in recs}
    for g, s, z in zip(d["game"], d["side"], d["z"]):
        w = winners[int(g)]
        assert z == (0 if w is None else (1 if w == s else -1))


def test_split_is_by_shard_number_and_encoding_resumes(tmp_path):
    enc, _ = _encoded(tmp_path)
    train, val = rl_dataset.split_files(enc, val_every=10)
    assert [f.name for f in val] == ["enc-00000.npz"] and [f.name for f in train] == ["enc-00001.npz"]
    mtime = val[0].stat().st_mtime
    rl_dataset.main(["--records", str(tmp_path / "rec"), "--out", str(enc), "--workers", "1"])
    assert val[0].stat().st_mtime == mtime