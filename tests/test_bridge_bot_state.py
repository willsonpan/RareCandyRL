"""The real-Showdown client's view (bridge/bot_state.py) on the parts a request decides: a Choice item locks its user
into one move (Showdown disables the rest), and a fainted active Pokemon stays in its slot until its replacement.
The poke-env objects are stand-ins with the fields the view reads."""

from types import SimpleNamespace

from battle_bot.h2h import new_game
from bridge.bot_state import _apply_request, _sync_side


def _own_side():
    b, _, _ = new_game("gen3_ou", 0.0, 7)
    return b.sides[0]


def test_choice_item_locks_into_the_only_enabled_move():
    p = _own_side().team[0]
    p.item = "choiceband"
    entry = {"condition": "200/200", "item": "choiceband", "active": True}
    req = {"active": [{"moves": [
        {"id": "earthquake", "pp": 15, "disabled": False},
        {"id": "rockslide", "pp": 16, "disabled": True},
        {"id": "bulkup", "pp": 32, "disabled": True},
    ]}]}
    _apply_request(p, entry, req)
    assert p.volatiles["choicelock"] == {"move": "earthquake"}


def test_no_choice_lock_without_a_choice_item():
    p = _own_side().team[0]
    p.item = "leftovers"
    entry = {"condition": "200/200", "item": "leftovers", "active": True}
    req = {"active": [{"moves": [
        {"id": "earthquake", "pp": 15, "disabled": False},
        {"id": "rockslide", "pp": 16, "disabled": True},
    ]}]}
    _apply_request(p, entry, req)
    assert "choicelock" not in p.volatiles


def _mon(species: str, active: bool, fainted: bool = False):
    return SimpleNamespace(species=species, active=active, fainted=fainted, current_hp=0 if fainted else 100,
                           status=None, boosts={}, effects=[], item=None, moves={}, current_hp_fraction=0.0)


def test_fainted_active_stays_the_active_slot_for_its_replacement():
    side = _own_side()
    first, second = side.team[0], side.team[1]
    pokes = [_mon(first.species.id, active=True, fainted=True), _mon(second.species.id, active=False)]
    _sync_side(side, pokes, own=True)
    assert side.active is first
    assert first.fainted and first.is_active
    assert not second.is_active


def test_observe_hides_a_foes_hidden_power_type_and_fainted_status():
    from engine import observe
    b, _, _ = new_game("gen3_ou", 0.0, 7)
    foe = b.sides[1].team[0]
    foe.revealed = True
    foe.revealed_moves.add("hiddenpowerice")          # the foe used a typed Hidden Power
    foe.status = "par"
    foe.fainted = True
    view = observe(b, 0)["opp"]["team"][0]
    assert view["status"] is None                     # Showdown clears the status of a fainted Pokemon
    text = repr(view)
    assert "hiddenpowerice" not in text and "Hidden Power Ice" not in text
    assert "'Hidden Power'" in text                   # the generic move's name is what the foe shows
