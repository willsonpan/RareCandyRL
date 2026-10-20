"""Stage 4: the searches the bot plays in on-policy games are recorded with the game, and the game replays exactly."""

import json

from battle_bot import behavior, collect_rl, records
from battle_bot.h2h import new_game


def _player_cfg():
    return collect_rl.config(collect_rl.parse_args(["--player", "search:fast", "--opponents", "greedy=1",
                                                    "--out", "unused"]))


def test_on_search_sees_the_search_policy_only():
    battle, rules, dex = new_game("gen3_ou", 1.0, 7_696_200)
    seen = []
    searcher = behavior.make_policy("search:fast", dex, rules, 1, on_search=lambda b, s, r: seen.append(("s", r)))
    greedy = behavior.make_policy("greedy", dex, rules, 2, on_search=lambda b, s, r: seen.append(("g", r)))
    for _ in range(4):
        if battle.ended:
            break
        battle.step({s: a for s, pol in ((0, searcher), (1, greedy)) if (a := pol(battle, s)) is not None})
    assert seen and all(who == "s" for who, _ in seen)


def test_player_searches_are_recorded_and_the_game_is_reproducible():
    cfg = _player_cfg()
    key = cfg["seed"] + 5
    rec, info = collect_rl.collect_game(key, cfg)
    again, _ = collect_rl.collect_game(key, cfg)
    assert info["ok"] and rec.steps == again.steps and rec.search == again.search
    assert rec.search, "no search was recorded"
    steps = [e["step"] for e in rec.search]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    for e in rec.search:
        assert e["side"] == rec.player and 0 <= e["step"] < len(rec.steps)
        assert len(e["actions"]) == len(e["q"]) >= 2
        assert 0 <= e["best"] < len(e["q"]) and 0 <= e["default"] < len(e["q"])


def test_old_records_load_without_search():
    rec = records.GameRecord(seed=1, rules={}, teams=[[], []], policies=["greedy", "greedy"])
    d = json.loads(rec.to_json())
    d.pop("search")
    assert records.GameRecord.from_json(json.dumps(d)).search == []
