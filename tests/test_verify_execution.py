"""Turn execution regressions found during the final verifier review."""

import copy
import sys
from pathlib import Path

import pytest

from engine import Dex, Rules, observe
from heuristics.verify import check_claim

from conftest import make_battle, mk, turn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_labels import move_labels


def grade(b, claim, obs=None):
    return check_claim(claim, obs or observe(b, 0), b.dex, b.rules, request=b.request(0))


@pytest.mark.parametrize("status", [None, "par"])
def test_confusion_cannot_certify_a_ko_and_combines_with_paralysis(status):
    dex = Dex.load(1)
    b = make_battle(dex, [mk(dex, "chansey", ["psychic"])], [mk(dex, "gengar", ["confuseray"])],
                    rules=Rules(preset="gen1_ou"), luck=True, seed=3)
    turn(b, "psychic", "confuseray")
    assert b.sides[0].active.volatiles["confusion"]["time"] > 1
    b.sides[0].active.status = status
    b.sides[1].active.hp = 50
    obs = observe(b, 0)
    assert {"id": "confusion"} in obs["me"]["team"][0]["volatiles"]
    out = grade(b, {"kind": "ko", "moveId": "psychic", "likely": True})
    assert out["verdict"] is None and out["confidence"] == 0
    execution = .75 if status == "par" else 1
    assert out["koChanceRange"] == pytest.approx([.5 * execution * 255 / 256,
                                                  execution * 255 / 256], abs=1e-4)
    label = move_labels(b, b.request(0), samples=1024, seed=100)[0]
    assert label["koInterval"][1] < .55
    assert out["koChanceRange"][0] < label["koInterval"][1]


@pytest.mark.parametrize("mode", ["gen1_skip", "chip"])
def test_partial_trapping_only_blocks_attacks_under_gen1_rules(mode):
    dex = Dex.load(1)
    b = make_battle(dex, [mk(dex, "chansey", ["seismictoss"])],
                    [mk(dex, "dragonite", ["wrap", "bodyslam"])],
                    rules=Rules(preset="gen1_ou", values={"partial_trap": mode}))
    turn(b, "seismictoss", "wrap")
    assert "partiallytrapped" in b.sides[0].active.volatiles
    b.sides[1].active.hp = 50
    out = grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})
    assert out["verdict"] is (mode != "gen1_skip")
    label = move_labels(b, b.request(0), samples=32)[0]
    if mode == "gen1_skip":
        assert out["damageRange"] == [0, 0] and label["koChance"] == 0
        assert grade(b, {"kind": "damage", "moveId": "seismictoss", "pct": 0})["verdict"] is True
        # The final trapping turn is lost too; the following observation clears it.
        turn(b, "seismictoss", "wrap")
        assert b.sides[1].active.hp == 50
        assert "partiallytrapped" not in b.sides[0].active.volatiles
        assert grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True})["verdict"] is True
        turn(b, "seismictoss", "bodyslam")
        assert b.sides[1].active.fainted
    else:
        assert label["koChance"] > .9


def test_missing_trap_blocker_evidence_is_unknown():
    dex = Dex.load(1)
    b = make_battle(dex, [mk(dex, "chansey", ["seismictoss"])], [mk(dex, "dragonite", ["wrap"])],
                    rules=Rules(preset="gen1_ou"))
    turn(b, "seismictoss", "wrap")
    b.sides[1].active.hp = 50
    obs = observe(b, 0)
    trap = next(v for v in obs["me"]["team"][0]["volatiles"] if v["id"] == "partiallytrapped")
    trap.pop("blocksMove")
    out = grade(b, {"kind": "ko", "moveId": "seismictoss", "likely": True}, obs)
    assert out["verdict"] is None and out["confidence"] == 0


def test_trapping_and_confusion_observations_do_not_reveal_hidden_timers():
    dex = Dex.load(1)
    b = make_battle(dex, [mk(dex, "chansey", ["seismictoss"])], [mk(dex, "dragonite", ["wrap"])],
                    rules=Rules(preset="gen1_ou"))
    turn(b, "seismictoss", "wrap")
    user, foe = (s.active for s in b.sides)
    user.volatiles["confusion"] = {"time": 2, "source": foe}
    user.volatiles["partiallytrapped"]["duration"] = 2
    before = copy.deepcopy(observe(b, 0))
    user.volatiles["confusion"]["time"] = 4
    user.volatiles["partiallytrapped"]["duration"] = 4
    foe.volatiles["partialtrappinglock"]["duration"] = 4
    assert observe(b, 0) == before
    for side in (0, 1):
        obs = observe(b, side)
        for team in (obs["me"]["team"], obs["opp"]["team"]):
            for mon in team:
                for v in mon.get("volatiles", []):
                    assert not {"source", "time", "turns", "duration"} & v.keys()


def test_continuing_gen1_trap_bypasses_accuracy_and_evasion_checks():
    dex = Dex.load(1)
    b = make_battle(dex, [mk(dex, "dragonite", ["wrap"])], [mk(dex, "chansey", ["seismictoss"])],
                    rules=Rules(preset="gen1_ou"))
    b.sides[0].active.boosts["atk"] = 6
    b.recompute_mod_stats(b.sides[0].active)
    turn(b, "wrap", "seismictoss")
    b.sides[0].active.boosts["accuracy"] = -6
    b.sides[1].active.boosts["evasion"] = 6
    b.sides[1].active.hp = 50
    out = grade(b, {"kind": "ko", "moveId": "wrap", "likely": True})
    assert out["verdict"] is True and out["hitChanceRange"] == [1, 1]
    turn(b, "wrap", "seismictoss")
    assert b.sides[1].active.fainted


def test_thawing_guts_attacker_uses_cured_damage_profile(dex):
    b = make_battle(dex, [mk(dex, "heracross", ["megahorn"], ability="guts", nature="adamant", evs={"atk": 252})],
                    [mk(dex, "snorlax", ["bodyslam"], nature="impish", evs={"hp": 252, "def": 252})],
                    rules=Rules(values={"held_items": False}))
    b.sides[0].active.boosts["atk"] = 6
    claim = {"kind": "damage", "moveId": "megahorn", "pct": .3}
    awake = grade(b, claim)
    b.sides[0].active.status = "frz"
    frozen = grade(b, claim)
    assert frozen["damageRange"] == pytest.approx([v * .2 for v in awake["damageRange"]], abs=1e-4)
    label = move_labels(b, b.request(0), samples=4096, seed=100)[0]
    assert frozen["damageRange"][0] < label["damageInterval"][1]
    assert grade(b, {**claim, "pct": label["damage"]})["verdict"] is not False
    assert b.sides[0].active.status == "frz"  # public calculations never cure the real Pokemon


def test_waking_guts_attacker_bounds_damage_without_a_sleep_boost(dex):
    b = make_battle(dex, [mk(dex, "heracross", ["megahorn"], ability="guts")],
                    [mk(dex, "snorlax", ["bodyslam"])], rules=Rules(values={"held_items": False}))
    claim = {"kind": "damage", "moveId": "megahorn", "pct": .3}
    awake = grade(b, claim)
    b.sides[0].active.status = "slp"
    b.sides[0].active.status_state = {"time": 1}
    asleep = grade(b, claim)
    assert asleep["damageRange"] == [0, awake["damageRange"][1]]
    assert b.sides[0].active.status == "slp"
