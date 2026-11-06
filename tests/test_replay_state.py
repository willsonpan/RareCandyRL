"""Public state rebuilt from replay logs (battle_bot/replay_state.py): HP, status, boosts, revealed moves, hazards and
weather before each decision, and the agreement with the parser's decisions."""

import json
from pathlib import Path

import pytest

from battle_bot.replay_state import replay_states, walk

LOG = "\n".join([
    "|player|p1|A|x|1", "|player|p2|B|y|1", "|gen|3", "|tier|[Gen 3] OU",
    "|teamsize|p1|6", "|teamsize|p2|6",
    "|switch|p1a: Tyranitar|Tyranitar, L100, M|100/100", "|switch|p2a: Snorlax|Snorlax, L100, M|100/100",
    "|turn|1",
    "|move|p1a: Tyranitar|Crunch|p2a: Snorlax",
    "|-damage|p2a: Snorlax|60/100",
    "|-unboost|p2a: Snorlax|atk|1",
    "|-sidestart|p2: B|move: Spikes",
    "|-weather|Sandstorm",
    "|turn|2",
    "|move|p2a: Snorlax|Body Slam|p1a: Tyranitar",
    "|-damage|p1a: Tyranitar|40/100",
    "|-status|p1a: Tyranitar|brn",
    "|switch|p1a: Chansey|Chansey, L100, F|100/100",
    "|turn|3",
    "|move|p2a: Snorlax|Rest|p2a: Snorlax",
    "|win|A",
])


def test_states_are_taken_before_each_decision():
    states = replay_states(LOG)
    by = {(s["turn"], s["side"], s["kind"]): s for s in states}
    t1 = by[(1, 0, "move")]["state"]
    assert t1["weather"] == "none" and t1["sides"][1]["conditions"] == []     # before turn 1's events
    t2 = by[(2, 1, "move")]["state"]                                         # after turn 1's damage and hazards
    assert t2["weather"] == "sandstorm"
    assert t2["sides"][1]["conditions"] == ["spikes"]
    foe = next(m for m in t2["sides"][1]["team"] if m["active"])
    assert foe["species"] == "snorlax" and foe["hpPct"] == 60.0 and foe["boosts"] == {"atk": -1}
    assert "crunch" in next(m for m in t2["sides"][0]["team"] if m["active"])["revealedMoves"]


def test_voluntary_switch_state_is_taken_before_the_switch():
    states = replay_states(LOG)
    by = {(s["turn"], s["side"], s["kind"]): s for s in states}
    # side 0 did not move in turn 2, so Chansey coming in is a voluntary switch; the state is before it
    sw = by[(2, 0, "switch")]
    assert sw["action"] == "Chansey" and sw["active"] == "Tyranitar"       # decision labels are display names
    out = next(m for m in sw["state"]["sides"][0]["team"] if m["active"])
    assert out["species"] == "tyranitar" and out["hpPct"] == 40.0 and out["status"] == "brn"
    # afterwards Chansey is active
    cur = next(m for m in by[(3, 1, "move")]["state"]["sides"][0]["team"] if m["active"])
    assert cur["species"] == "chansey" and cur["hpPct"] == 100.0
    old = next(m for m in by[(3, 1, "move")]["state"]["sides"][0]["team"] if m["species"] == "tyranitar")
    assert old["hpPct"] == 40.0 and old["status"] == "brn" and old["boosts"] == {}


def test_hp_drops_and_revealed_moves_accumulate_only_from_the_log():
    g = walk(LOG)
    assert g["turns"] == 3 and g["players"] == ["A", "B"] and g["winner"] == 0
    fainted_none = all(not m["fainted"] for d in g["decisions"] for side in d["state"]["sides"] for m in side["team"])
    assert fainted_none
    last = g["decisions"][-1]["state"]["sides"][1]
    snorl = next(m for m in last["team"] if m["species"] == "snorlax")
    assert snorl["revealedMoves"] == ["bodyslam"]                          # 'Rest' is not shown before its own turn


def test_the_real_replays_agree_with_the_parser():
    from battle_bot.replays import parse_log
    logs = sorted(Path("data/replays/gen3ou/logs").glob("*.json")) if Path("data/replays/gen3ou/logs").exists() else []
    if not logs:
        pytest.skip("no replay logs downloaded (battle_bot.replays fetch)")
    for path in logs[:50]:
        log = json.loads(path.read_text())["log"]
        try:
            g = parse_log(log)
        except ValueError:
            continue
        states = replay_states(log)
        assert [(d["turn"], d["side"], d["kind"], d["action"]) for d in g["decisions"]] == \
            [(s["turn"], s["side"], s["kind"], s["action"]) for s in states]
