"""battle_bot.records: a game stored as rules + teams + seed + actions replays to exactly the same game."""

import pytest

from engine import observe

from battle_bot.behavior import make_policy
from battle_bot.records import (GameRecord, play_game, read_shard, replay, replays_exactly, shard_paths,
                                write_shard)
from battle_bot.rulesets import setup_game


def _game(key, specs=("greedy", "random"), label=None, share=1.0):
    rules, dex, teams = setup_game("gen3_ou", share, key * 1_000_003, key)
    policies = [make_policy(s, dex, rules, 2 * key + k) for k, s in enumerate(specs)]
    return play_game(rules, teams, key, policies, list(specs), label=label)


@pytest.mark.parametrize("key", range(4))
def test_a_record_replays_to_the_same_game_and_survives_json(key):
    rec = _game(key)
    assert rec.ended and rec.steps and rec.policies == ["greedy", "random"]
    assert replays_exactly(rec)
    assert replays_exactly(GameRecord.from_json(rec.to_json()))


def test_every_replayed_position_is_the_position_that_was_played():
    seen = {}

    def label(battle, side, step):
        seen[(step, side)] = repr(observe(battle, side))
        return None
    rec = _game(7, label=label)
    for step, battle in replay(rec):
        if step < len(rec.steps):
            for side in (0, 1):
                assert repr(observe(battle, side)) == seen[(step, side)], (step, side)


def test_labels_are_stored_with_their_step():
    rec = _game(3, label=lambda b, side, step: {"step": step, "side": side} if step % 5 == 0 and side == 0 else None)
    assert [x["step"] for x in rec.labels] == list(range(0, len(rec.steps), 5))


def test_shards_round_trip(tmp_path):
    recs = [_game(k) for k in (5, 6)]
    write_shard(tmp_path / "shard-00000.jsonl.gz", recs)
    assert shard_paths(tmp_path) == [tmp_path / "shard-00000.jsonl.gz"]
    back = list(read_shard(tmp_path / "shard-00000.jsonl.gz"))
    assert [r.to_json() for r in back] == [r.to_json() for r in recs]