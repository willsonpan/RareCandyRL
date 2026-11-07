"""Guessed worlds must not keep hidden state Showdown never shows: sleep / confusion turns left, a used Hidden Power's
type, and a Choice lock under a guessed non-Choice item."""

import random

from engine import Battle, Dex, Rules, observe, random_team

from battle_bot.determinize import determinize


def _battle(seed=5):
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(seed)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=seed,
               rules=rules, log=False)
    b.start()
    return b


def _worlds(b, n=60):
    return [determinize(b, 0, random.Random(k)) for k in range(n)]


def test_sleep_turns_left_are_redrawn_given_the_turns_slept():
    b = _battle()
    foe = b.sides[1].active
    foe.status, foe.status_state = "slp", {"time": 2, "start": 4, "self_inflicted": False, "skipped": 0}
    lefts = set()
    for w in _worlds(b):
        st = next(p for p in w.sides[1].team if p.position == foe.position).status_state
        assert st["start"] - st["time"] == 2                     # the two turns slept are public
        assert st["time"] >= 1
        lefts.add(st["time"])
    assert lefts == {1, 2, 3}                                   # gen 3: 2-5 drawn, 2 elapsed, still asleep
    assert foe.status_state["time"] == 2                        # the real battle is untouched


def test_rest_sleep_is_public_and_kept():
    b = _battle()
    foe = b.sides[1].active
    foe.status, foe.status_state = "slp", {"time": 3, "rest": True}
    assert all(next(p for p in w.sides[1].team if p.position == foe.position).status_state["time"] == 3
               for w in _worlds(b, 10))


def test_confusion_turns_left_are_redrawn_on_both_sides():
    b = _battle()
    for side in b.sides:
        side.active.volatiles["confusion"] = {"time": 3, "start": 3}
    for s in (0, 1):
        assert len({w.sides[s].active.volatiles["confusion"]["time"] for w in _worlds(b)}) > 1


def test_used_hidden_power_type_is_guessed():
    b = _battle()
    foe = b.sides[1].active
    foe.revealed_moves.add("hiddenpower")
    types = {next(p for p in w.sides[1].team if p.position == foe.position).hp_type for w in _worlds(b, 80)}
    assert len(types) > 1 or types != {foe.hp_type}


def test_encore_turns_are_hidden_and_redrawn():
    b = _battle()
    foe = b.sides[1].active
    foe.volatiles["encore"] = {"move": foe.moves[0].id, "duration": 2, "start": 5}
    assert all("turns" not in v for v in observe(b, 0)["opp"]["team"][foe.position]["volatiles"])
    lefts = {next(p for p in w.sides[1].team if p.position == foe.position).volatiles["encore"]["duration"]
             for w in _worlds(b)}
    assert lefts == {1, 2, 3}                                   # random(3, 7) drawn, 3 turns elapsed


def test_foe_substitute_hp_and_exact_hp_are_hidden():
    b = _battle()
    foe = b.sides[1].active
    foe.volatiles["substitute"] = {"hp": foe.maxhp // 4}
    foe.hp = foe.maxhp - 1
    e = observe(b, 0)["opp"]["team"][foe.position]
    assert all("hp" not in v for v in e["volatiles"])
    assert e["hpPct"] == 99.0                                   # Showdown: x/100, rounded up, 99 while not full
    b.sides[0].active.volatiles["substitute"] = {"hp": 50}
    assert any(v.get("hp") == 50 for v in observe(b, 0)["me"]["team"][b.sides[0].active.position]["volatiles"])


def test_levitate_is_revealed_when_a_ground_move_hits_it():
    from engine.effects.abilities import ABILITIES
    b = _battle()
    foe = b.sides[1].active
    foe.ability = "levitate"
    assert ABILITIES["levitate"]["on_immunity"](b, foe, None, "Ground") is False
    assert foe.revealed_ability


def test_guessed_items_respect_item_clause():
    rules = Rules(values={"item_clause": True}, preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(3)
    b = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules), seed=3,
               rules=rules, log=False)
    b.start()
    for p in b.sides[1].team[:3]:
        p.revealed = True
    for w in _worlds(b, 40):
        items = [p.item for p in w.sides[1].team if p.item]
        assert len(items) == len(set(items))


def test_choice_lock_follows_the_guessed_item():
    b = _battle()
    foe = b.sides[1].active
    move = foe.moves[0].id
    foe.item, foe.revealed_item = "choiceband", False
    foe.volatiles["choicelock"] = {"move": move}
    foe.revealed_moves.add(move)
    foe.last_move, foe.active_move_actions = move, 1
    for w in _worlds(b):
        p = next(q for q in w.sides[1].team if q.position == foe.position)
        assert ("choicelock" in p.volatiles) == (p.item == "choiceband")
