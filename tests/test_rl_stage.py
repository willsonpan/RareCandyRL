"""Stage 4, RL on the bot's own games: behaviour specs, on-policy records and their encoding, the training options
(train_vq) and the adoption gate's arithmetic (gate)."""

import json
import random

import pytest

from battle_bot import behavior, collect_rl, gate, records, rl_dataset, train_vq


def test_search_specs_in_behavior():
    assert behavior.spec_family("search:sharp:checkpoints/vq100k.pt") == "search"
    assert behavior.spec_family("search_fast") == "search_fast" and behavior.spec_family("eps25") == "eps"
    for good in ("search:fast", "search:sharp@min_gap=0.01", "greedy_r1600", "eps10", "greedy", "search_fast"):
        behavior.check_spec(good)
    for bad in ("search:sharp+priv", "search:fast:checkpoints/does_not_exist.pt", "nonsense"):
        with pytest.raises(ValueError):
            behavior.check_spec(bad)


def test_pick_weighted_follows_the_weights():
    rng = random.Random(0)
    draws = [behavior.pick_weighted(rng, {"a": 3.0, "b": 1.0}) for _ in range(4000)]
    assert abs(draws.count("a") / len(draws) - 0.75) < 0.03


def test_parse_opponents():
    assert collect_rl.parse_opponents("greedy=75,search:sharp=25") == {"greedy": 75.0, "search:sharp": 25.0}
    assert collect_rl.parse_opponents("search:sharp@min_gap=0.01=1") == {"search:sharp@min_gap=0.01": 1.0}
    for bad in ("greedy", "greedy=0", "bogus=1"):
        with pytest.raises(SystemExit):
            collect_rl.parse_opponents(bad)


def test_old_folder_settings_are_unchanged():
    # data/rl/v1's meta.json has no player / opponents keys: the defaults must still match it
    cfg = collect_rl.config(collect_rl.parse_args(["--out", "unused"]))
    assert cfg["seed"] == 20_000_000 and cfg["labels_per_game"] == 2
    assert cfg["player"] is None and cfg["opponents"] is None


def test_old_records_load_without_a_player():
    rec = records.GameRecord(seed=1, rules={}, teams=[[], []], policies=["greedy", "greedy"])
    d = json.loads(rec.to_json())
    d.pop("player")
    assert records.GameRecord.from_json(json.dumps(d)).player is None


def test_on_policy_games_record_and_encode_the_player():
    cfg = collect_rl.config(collect_rl.parse_args(["--player", "search:fast", "--opponents", "greedy=1",
                                                   "--out", "unused"]))
    assert cfg["seed"] == 40_000_000 and cfg["labels_per_game"] == 0
    for key in (cfg["seed"], cfg["seed"] + 1):
        rec, info = collect_rl.collect_game(key, cfg)
        assert info["ok"] and rec.player == key % 2 and not rec.labels
        assert rec.policies[rec.player] == "search:fast" and rec.policies[1 - rec.player] == "greedy"
        assert records.replays_exactly(rec)
        enc = rl_dataset.encode_records([rec], sides="player")
        assert len(enc["z"]) == len(rec.steps) and set(enc["side"].tolist()) == {rec.player}
        want = 0 if rec.winner is None else (1 if rec.winner == rec.player else -1)
        assert set(enc["z"].tolist()) == {want}


def test_player_results_are_counted_per_opponent():
    ps = collect_rl._new_stats(0, 3, "search:fast")["player"]
    for winner, opp in ((0, "greedy"), (1, "greedy"), (None, "search:sharp")):
        rec = records.GameRecord(seed=1, rules={}, teams=[[], []], policies=["search:fast", opp], winner=winner, player=0)
        collect_rl._count_player(ps, rec)
    assert (ps["games"], ps["wins"], ps["losses"], ps["ties"]) == (3, 1, 1, 1)
    assert ps["by_opponent"] == {"greedy": [2, 1, 1, 0], "search:sharp": [1, 0, 0, 1]}


def test_train_vq_onpolicy_options():
    a = train_vq.parse_args(["--data", "d", "--init", "c.pt", "--onpolicy", "o", "--select", "onp", "--out", "x.pt"])
    assert (a.init, a.onpolicy, a.select, a.w_onp, a.onp_batch) == ("c.pt", "o", "onp", 1.0, 128)
    with pytest.raises(SystemExit):
        train_vq.main(["--data", "d"])                     # --out is required now


def test_gate_reads_paired_output():
    line = ("candidate - current: +3.3% +- 2.3% over 1600 paired games (73.7% vs 70.4%; unpaired interval would be "
            "+- 3.1%; candidate did better in 208 games, current in 155)-> candidate is better")
    assert gate.parse_paired(line) == {"delta": 3.3, "ci": 2.3, "games": 1600}
    assert gate.parse_paired("x - y: -0.4% +- 2.4% over 800 paired games")["delta"] == -0.4
    with pytest.raises(ValueError):
        gate.parse_paired("nothing here")


def test_gate_decision():
    up, flat, down = ({"name": n, "delta": d, "ci": 2.0} for n, d in (("up", 3.0), ("flat", 0.5), ("down", -3.0)))
    assert gate.decide([up, flat, flat])[0] == "adopt"
    assert gate.decide([flat, flat, flat])[0] == "reject"
    assert gate.decide([up, down, flat]) == ("reject", "clearly worse in down")
