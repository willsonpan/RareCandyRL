"""battle_bot.collect_rl: replayable, labelled, resumable training games."""

import pytest

from battle_bot import collect_rl
from battle_bot.records import read_shard, replays_exactly, shard_paths

TINY = ["--workers", "1", "--shard-games", "2", "--label-rollouts", "1", "--mix", "greedy=1,random=1,eps=1"]


def test_shards_replay_exactly_carry_labels_and_the_folder_resumes_and_extends(tmp_path):
    out = tmp_path / "rl"
    collect_rl.main(["--games", "4", "--out", str(out), *TINY])
    shards = shard_paths(out)
    recs = [r for s in shards for r in read_shard(s)]
    assert len(shards) == 2 and len(recs) == 4 and all(replays_exactly(r) for r in recs)
    for r in recs:
        assert len(r.labels) <= 2
        for lab in r.labels:
            assert len(lab["actions"]) == len(lab["q"]) == len(lab["se"]) >= 2 and lab["n"] == 1
            assert all(-1.0 <= q <= 1.0 for q in lab["q"])
    s = collect_rl.summarize(out)
    assert (s["games"], s["mismatches"], s["errors"]) == (4, 0, 0)
    assert s["labels"] == sum(len(r.labels) for r in recs)
    mtime = shards[0].stat().st_mtime
    collect_rl.main(["--games", "6", "--out", str(out), *TINY])             # extends by one shard
    assert len(shard_paths(out)) == 3 and shards[0].stat().st_mtime == mtime


def test_changed_settings_are_refused(tmp_path):
    out = tmp_path / "rl"
    collect_rl.main(["--games", "2", "--out", str(out), *TINY])
    with pytest.raises(SystemExit):
        collect_rl.main(["--games", "2", "--out", str(out), *TINY[:-2], "--mix", "greedy=1"])


def test_the_same_key_gives_the_same_game_and_labels():
    cfg = collect_rl.config(collect_rl.parse_args(["--label-rollouts", "1", "--mix", "greedy=1,random=1"]))
    a, _ = collect_rl.collect_game(20_000_005, cfg)
    b, _ = collect_rl.collect_game(20_000_005, cfg)
    assert a.to_json() == b.to_json()