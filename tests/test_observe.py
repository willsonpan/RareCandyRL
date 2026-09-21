"""Team Preview, open_info flags, and the observation API (what a side is allowed to know)."""

from engine import Action, Battle, Rules, observe
from engine.rules import schema

from conftest import make_battle, mk, turn


def rules(**values):
    return Rules(values=values)


def test_schema_exposes_preview_and_open_info():
    sc = schema()
    keys = {f["key"] for f in sc["fields"]}
    assert "team_preview" in keys and "open_info" in keys
    info = next(f for f in sc["fields"] if f["key"] == "open_info")
    assert info["type"] == "flags" and {o["value"] for o in info["options"]} == {"pokemon", "moves", "abilities", "items"}
    preview = next(f for f in sc["fields"] if f["key"] == "team_preview")
    assert preview["engine"] is True and preview["default"] is False
    assert all(p["values"]["team_preview"] is False and p["values"]["open_info"] == [] for p in sc["presets"].values())


def test_team_preview_picks_leads(dex):
    r = rules(team_preview=True)
    b = Battle(dex, [mk(dex, "snorlax", ["bodyslam"]), mk(dex, "blissey", ["softboiled"])],
               [mk(dex, "tyranitar", ["rockslide"]), mk(dex, "gengar", ["thunderbolt"])], seed=1, rules=r)
    b.start()
    assert b.phase == "preview" and b.sides[0].active is None
    assert {a.index for a in b.legal_actions(0)} == {0, 1}
    obs = observe(b, 0)
    assert all(not p["revealed"] for p in obs["opp"]["team"])
    b.step({0: Action.switch(1), 1: Action.switch(1)})
    assert b.phase == "move"
    assert b.sides[0].active.species.id == "blissey"
    assert b.sides[1].active.species.id == "gengar"


def test_observe_hides_opponent_until_revealed(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"], item="leftovers"), mk(dex, "blissey", ["softboiled"])],
                    [mk(dex, "swampert", ["surf", "earthquake"], item="leftovers"), mk(dex, "gengar", ["thunderbolt"])])
    me, opp = observe(b, 0)["me"]["team"], observe(b, 0)["opp"]["team"]
    assert "crit_rule" in observe(b, 0)["rules"]
    assert all("hp" in p and "moves" in p and "stats" in p for p in me)
    assert sum(1 for p in opp if p["revealed"]) == 1
    lead = next(p for p in opp if p["revealed"])
    assert lead["species"] == "swampert" and "hp" not in lead and lead["revealedMoves"] == []
    assert "ability" not in lead and "item" not in lead and "moves" not in lead
    bench = next(p for p in opp if not p["revealed"])
    assert "species" not in bench
    turn(b, "bodyslam", "surf")
    opp = observe(b, 0)["opp"]["team"]
    lead = next(p for p in opp if p["isActive"])
    assert "Surf" in lead["revealedMoves"] and "Earthquake" not in lead["revealedMoves"]
    assert lead.get("item") == "leftovers"          # Leftovers named itself in the log


def test_open_info_makes_fields_public_from_the_start(dex):
    r = rules(open_info=["pokemon", "moves", "abilities", "items"])
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"], item="leftovers")],
                    [mk(dex, "swampert", ["surf", "earthquake"], ability="torrent", item="leftovers"),
                     mk(dex, "gengar", ["thunderbolt"], ability="levitate")], rules=r)
    opp = observe(b, 0)["opp"]["team"]
    assert all(p["revealed"] for p in opp)
    swampert = next(p for p in opp if p["species"] == "swampert")
    gengar = next(p for p in opp if p["species"] == "gengar")
    assert {m["id"] for m in swampert["moves"]} == {"surf", "earthquake"}
    assert all("pp" not in m for m in swampert["moves"])
    assert swampert["ability"] == "torrent" and swampert["item"] == "leftovers"
    assert gengar["ability"] == "levitate" and not gengar["isActive"]
    # the other side sees the same class of information
    me_as_foe = observe(b, 1)["opp"]["team"]
    assert all(p["revealed"] and "moves" in p and "ability" in p for p in me_as_foe)


def test_switch_in_ability_is_revealed_without_open_info(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")],
                    [mk(dex, "tyranitar", ["rockslide"])])
    opp = observe(b, 0)["opp"]["team"][0]
    assert opp["ability"] == "sandstream"           # Sand Stream announced itself
    me = observe(b, 1)["opp"]["team"][0]
    assert "ability" not in me                      # Thick Fat has not done anything
