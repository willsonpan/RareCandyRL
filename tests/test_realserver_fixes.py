"""Two failures from the real-server runs (Nov 27): a rollout chose a switch the engine refused, because the bridge's view
gave a partial trap no source, so the engine treated it as permanent; and Leech Seed had no source side (KeyError).
These tests pin both fixes: the view links the sources, and a rollout never plays an action the engine refuses."""
import random

from engine import Action, Battle, Dex, Rules, random_team
from battle_bot import search
from bridge.bot_state import _link_volatile_sources


def _battle(seed=5):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed,
               rules=rules, log=False)
    b.start()
    return b


def _switch_ids(battle, side):
    return [str(a) for a in battle.legal_actions(side) if "switch" in str(a)]


def test_a_view_trap_is_linked_to_the_foe_and_holds_the_pokemon():
    b = _battle()
    ours, foe = b.sides[0].active, b.sides[1].active
    ours.volatiles["partiallytrapped"] = {}                      # what the public view gives: no source
    _link_volatile_sources(b)
    assert ours.volatiles["partiallytrapped"]["source"] is foe
    assert b.is_trapped(ours)
    assert not _switch_ids(b, 0)                                  # the engine forbids the switch while held
    foe.fainted = True
    foe.hp = 0
    assert not b.is_trapped(ours)                                 # the trapper is gone: the trap ends


def test_leech_seed_gets_the_other_side_as_its_source():
    b = _battle()
    ours = b.sides[0].active
    ours.volatiles["leechseed"] = {}
    _link_volatile_sources(b)
    assert ours.volatiles["leechseed"]["source_side"] is b.sides[1]


def test_a_rollout_plays_a_legal_action_when_the_policy_picks_an_illegal_one():
    b = _battle()
    ours, foe = b.sides[0].active, b.sides[1].active
    ours.volatiles["partiallytrapped"] = {"source": foe}          # held: no switch is legal for our side
    assert not _switch_ids(b, 0)
    before = search.COUNTS["illegal"]
    search._step(b, "greedy", random.Random(1), base=lambda battle, s, cheap: Action.switch(1))
    assert search.COUNTS["illegal"] > before                      # the switch was refused and replaced
    assert b.turn >= 1                                            # the step was played; no exception


def test_a_view_substitute_gets_a_full_substitute_hp():
    b = _battle()
    ours = b.sides[0].active
    ours.volatiles["substitute"] = {}                             # the view: no HP is reported for a substitute
    _link_volatile_sources(b)
    assert ours.volatiles["substitute"]["hp"] == max(1, ours.maxhp // 4)


def test_a_stale_trap_source_is_pointed_at_the_foe_on_the_field():
    from battle_bot.determinize import _relink_traps
    b = _battle()
    ours, foe = b.sides[0].active, b.sides[1].active
    ghost = foe.__class__.__new__(foe.__class__)          # an old foe object that is no longer in the team
    ours.volatiles["partiallytrapped"] = {"source": ghost}
    _relink_traps(b)
    assert ours.volatiles["partiallytrapped"]["source"] is foe


def test_perish_song_keeps_its_count_in_the_view():
    from bridge.bot_state import VOLATILES
    assert VOLATILES["PERISH3"] == "perishsong"


def test_showdown_says_trapped_means_the_view_holds_our_active():
    from bridge.bot_state import _mark_trapped
    b = _battle()
    ours, foe = b.sides[0].active, b.sides[1].active
    assert not b.is_trapped(ours)                                 # the view alone does not know the trapper
    _mark_trapped(b, True)
    assert b.is_trapped(ours) and not _switch_ids(b, 0)           # now the engine forbids the switch, as Showdown does
    foe.fainted, foe.hp = True, 0
    assert not b.is_trapped(ours)                                 # when the trapper leaves, the hold ends
def test_showdown_not_trapped_changes_nothing():
    from bridge.bot_state import _mark_trapped
    b = _battle()
    _mark_trapped(b, False)
    assert "trapped" not in b.sides[0].active.volatiles


def test_a_move_showdown_leaves_out_is_not_usable_in_the_view():
    from types import SimpleNamespace
    from bridge.bot_state import _apply_request
    moves = [SimpleNamespace(id="gigadrain", pp=5, maxpp=8), SimpleNamespace(id="psychic", pp=8, maxpp=8)]
    p = SimpleNamespace(moves=moves, fainted=False, hp=100, status=None, item=None, volatiles={}, species=None)
    req = {"active": [{"moves": [{"id": "psychic", "pp": 8, "disabled": False}]}]}      # gigadrain has no PP left
    _apply_request(p, {"condition": "100/100", "active": True}, req)
    assert moves[0].pp == 0 and moves[1].pp == 8


def test_a_disabled_move_is_not_usable_in_the_view():
    from types import SimpleNamespace
    from bridge.bot_state import _apply_request
    moves = [SimpleNamespace(id="gigadrain", pp=5, maxpp=8), SimpleNamespace(id="psychic", pp=8, maxpp=8)]
    p = SimpleNamespace(moves=moves, fainted=False, hp=100, status=None, item=None, volatiles={}, species=None)
    req = {"active": [{"moves": [{"id": "gigadrain", "pp": 5, "disabled": True},
                                 {"id": "psychic", "pp": 8, "disabled": False}]}]}
    _apply_request(p, {"condition": "100/100", "active": True}, req)
    assert moves[0].pp == 0 and moves[1].pp == 8
