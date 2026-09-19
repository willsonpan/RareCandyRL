"""Consumable bag items (bag_items / bag_contents rules)."""

import pytest

from conftest import make_battle, mk
from engine import Action, Rules
from engine.bag import BAG_ITEMS
from engine.rules import PRESETS


def bag_rules(**contents):
    return Rules(values={"bag_items": True, "bag_contents": contents})


def test_schema_and_defaults():
    for name, p in PRESETS.items():
        assert p["bag_items"] is False and p["bag_contents"] == {}, name
    r = bag_rules(potion=2, revive=1)
    assert r["bag_contents"] == {"potion": 2, "revive": 1} and r.summary().endswith("+ bag items")
    assert r.generation_mechanics == "gen3"                   # the bag does not count as a mechanics change
    with pytest.raises(ValueError):
        bag_rules(potion=99)                                  # above the per-item limit
    with pytest.raises(ValueError):
        bag_rules(masterball=1)                               # unknown item
    # contents without the switch are derived away; zero counts are dropped
    r = Rules(values={"bag_contents": {"potion": 3}})
    assert r["bag_contents"] == {} and r.derived == ["bag_contents"]
    assert bag_rules(potion=0, elixir=2)["bag_contents"] == {"elixir": 2}
    assert len(Rules().vector()) == Rules.vector_size() and len(BAG_ITEMS) >= 15


def test_items_are_legal_only_when_useful(dex):
    r = bag_rules(potion=1, revive=1, fullheal=1, xattack=1, elixir=1)
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"]), mk(dex, "blissey", ["softboiled"])], [mk(dex, "regirock", ["zapcannon"])], rules=r)
    lax = b.sides[0].active
    items = [a for a in b.legal_actions(0) if a.kind == "item"]
    # full HP, no status, full PP, nobody fainted: only X Attack does something
    assert items == [Action.item("xattack", lax.position)]
    assert [a for a in b.legal_actions(1) if a.kind == "item"] == [Action.item("xattack", 0)]   # both players get the same bag
    lax.hp -= 30
    lax.status = "brn"
    lax.moves[0].pp -= 1
    kinds = {(a.item_id, a.index) for a in b.legal_actions(0) if a.kind == "item"}
    assert {("potion", 0), ("fullheal", 0), ("elixir", 0), ("xattack", 0)} <= kinds and ("revive", 0) not in kinds
    b.sides[0].team[1].hp = 0
    b.sides[0].team[1].fainted = True
    assert Action.item("revive", 1) in b.legal_actions(0) and Action.item("potion", 1) not in b.legal_actions(0)


def test_item_use_takes_the_turn_and_goes_before_moves(dex):
    r = bag_rules(potion=1, xattack=2, revive=1)
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"]), mk(dex, "blissey", ["softboiled"])], [mk(dex, "jolteon", ["thunderbolt"])], rules=r)
    lax, jolt = b.sides[0].active, b.sides[1].active
    lax.hp -= 100
    hp0 = lax.hp
    b.step({0: Action.item("potion", 0), 1: Action.move(0, "thunderbolt")})
    # Snorlax healed 20 before Jolteon's (faster) Thunderbolt landed, and did not attack
    lines = b.log_lines
    assert any("used a Potion on Snorlax" in ln for ln in lines) and any("restored 20 HP" in ln for ln in lines)
    assert lines.index(next(ln for ln in lines if "used a Potion" in ln)) < lines.index(next(ln for ln in lines if "used Thunderbolt" in ln))
    assert jolt.hp == jolt.maxhp and lax.hp < hp0 + 20     # Thunderbolt hit after the heal
    assert b.sides[0].bag["potion"] == 0 and not any(a.item_id == "potion" for a in b.legal_actions(0) if a.kind == "item")
    b.step({0: Action.item("xattack", 0), 1: Action.move(0, "thunderbolt")})
    assert lax.boosts["atk"] == 1 and b.sides[0].bag["xattack"] == 1
    # revive a fainted teammate from the bench
    bliss = b.sides[0].team[1]
    bliss.hp = 0
    bliss.fainted = True
    b.step({0: Action.item("revive", 1), 1: Action.move(0, "thunderbolt")})
    assert not bliss.fainted and bliss.hp == bliss.maxhp // 2 and b.sides[0].bag["revive"] == 0
    assert Action.switch(1) in b.legal_actions(0)


def test_no_items_when_rule_off(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "jolteon", ["thunderbolt"])], rules=Rules())
    b.sides[0].active.hp -= 50
    assert not any(a.kind == "item" for a in b.legal_actions(0)) and b.sides[0].bag == {}
    with pytest.raises(ValueError):
        b.step({0: Action.item("potion", 0), 1: Action.move(0)})
