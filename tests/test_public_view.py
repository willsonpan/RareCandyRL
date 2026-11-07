"""Masked public view (battle_bot/public_view.py): what the replay-trained prior is allowed to see, from an engine Battle.

It must hide what a human cannot see in a replay (unsent team members, unused moves, unrevealed items and abilities,
benched boosts) and use the same layout as the replay states (battle_bot/replay_state.py)."""

from conftest import make_battle, mk, turn
from battle_bot.public_view import masked_view
from battle_bot.replay_state import walk
from engine import Rules


def _battle(dex):
    t0 = [mk(dex, "tyranitar", ["crunch", "earthquake", "dragondance", "pursuit"], item="leftovers", ability="sandstream"),
          mk(dex, "snorlax", ["bodyslam", "rest", "curse", "crunch"], ability="immunity", item="leftovers")]
    t1 = [mk(dex, "blissey", ["softboiled", "seismictoss", "thunderwave", "toxic"], ability="naturalcure"),
          mk(dex, "zapdos", ["thunderbolt", "drillpeck", "agility", "thunderwave"], ability="pressure")]
    return make_battle(dex, t0, t1, rules=Rules(preset="gen3_ou"))


def test_only_sent_out_pokemon_and_used_moves_are_visible(dex):
    b = _battle(dex)
    turn(b, "crunch", "softboiled")
    view = masked_view(b)
    own = view["sides"][0]
    assert own["teamSize"] == 2 and own["revealedCount"] == 1          # Snorlax has never been sent out
    assert [m["species"] for m in own["team"]] == ["tyranitar"]
    tyr = own["team"][0]
    assert tyr["active"] and tyr["revealedMoves"] == ["crunch"]        # earthquake and the rest are unseen
    assert tyr["ability"] is None or tyr["ability"] == "sandstream"
    foe = view["sides"][1]
    assert foe["revealedCount"] == 1 and foe["team"][0]["species"] == "blissey"
    assert foe["team"][0]["revealedMoves"] == ["softboiled"]           # the foe's moves not used yet are hidden


def test_unrevealed_item_and_ability_are_hidden(dex):
    b = _battle(dex)
    view = masked_view(b)
    for side in view["sides"]:
        for m in side["team"]:
            engine = next(p for p in b.sides[view["sides"].index(side)].team if p.species.id == m["species"])
            if not engine.revealed_item:
                assert m["item"] is None
            if not engine.revealed_ability:
                assert m["ability"] is None


def test_benched_boosts_and_volatiles_are_hidden(dex):
    b = _battle(dex)
    turn(b, "dragondance", "thunderwave")                              # boosts the active Tyranitar, then paralyses
    view = masked_view(b)
    tyr = view["sides"][0]["team"][0]
    assert tyr["boosts"].get("atk") == 1                               # the active one shows its boosts
    b.sides[0].team[1].boosts["atk"] = 2                               # a benched Pokemon's boosts never show
    b.sides[0].team[1].revealed = True
    view = masked_view(b)
    bench = [m for m in view["sides"][0]["team"] if not m["active"]]
    assert all(m["boosts"] == {} and m["volatiles"] == [] for m in bench)


def test_same_layout_as_the_replay_states(dex):
    """The masked view and a replay snapshot have the same keys at every level, so one encoder serves both."""
    log = "\n".join([
        "|player|p1|A|x|1", "|player|p2|B|y|1", "|gen|3", "|tier|[Gen 3] OU", "|teamsize|p1|6", "|teamsize|p2|6",
        "|switch|p1a: Tyranitar|Tyranitar, L100, M|100/100", "|switch|p2a: Blissey|Blissey, F|100/100",
        "|turn|1", "|move|p1a: Tyranitar|Crunch|p2a: Blissey", "|-damage|p2a: Blissey|50/100", "|win|A",
    ])
    snap = walk(log)["decisions"][0]["state"]
    b = _battle(dex)
    turn(b, "crunch", "softboiled")
    view = masked_view(b)
    assert set(view) == set(snap)
    assert set(view["sides"][0]) == set(snap["sides"][0])
    assert set(view["sides"][0]["team"][0]) == set(snap["sides"][0]["team"][0])
