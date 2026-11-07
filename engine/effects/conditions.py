"""Statuses, volatile conditions, side/slot conditions and weather (gen 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..battle import Battle
    from ..state import Pokemon

# --------------------------------------------------------------------------- statuses
# Major statuses have no `duration`; their timers live in pokemon.status_state.
# on_before_move for slp/frz/par is implemented directly in Battle._before_move
# because ordering between them matters.


def _psn_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.damage(p, max(1, p.maxhp // (16 if b.rules["poison_damage"] == "sixteenth" else 8)), effect="psn")


def _tox_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    if st.get("stage", 0) < 15:
        st["stage"] = st.get("stage", 0) + 1
    # Showdown: clampIntRange(maxhp / 16, 1) * stage -- clampIntRange floors first (gen 1-9 alike)
    amount = max(1, p.maxhp // 16) * st["stage"]
    b.damage(p, amount, effect="tox")


def _brn_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.damage(p, max(1, p.maxhp // (16 if b.rules["burn_damage"] == "sixteenth" else 8)), effect="brn")


def _frz_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    # gen 2: a frozen Pokemon thaws at the end of the turn with 25/256 (Showdown gen 2 mod)
    if b.rules["freeze_rule"] == "thaw_10" and b.rng.chance(25, 256):
        b.cure_status(p)


def _slp_switch_out(b: "Battle", p: "Pokemon", st: dict) -> None:
    # gen 3: turns spent using Sleep Talk immediately before switching out are given back when it switches out
    # (Showdown gen 3 conditions.ts slp.onSwitchOut ``skippedTime``; on switch-in before the 2026 SwitchIn overhaul)
    if b.rules["sleep_rule"] == "gen3" and st.get("skipped"):
        st["time"] = st.get("time", 1) + st["skipped"]
        st["skipped"] = 0


def _tox_switch_out(b: "Battle", p: "Pokemon", st: dict) -> None:
    # gen 1-2 (Showdown gen 2 tox.onSwitchOut): bad poison becomes regular poison as it leaves the field; the
    # Toxic counter lives on in residualdmg
    if b.rules["toxic_switch"] == "becomes_poison":
        # no message: the opponent still sees "tox" until the next switch-in / damage line shows "psn" (observe.py)
        p.status, p.status_state = "psn", {"public": "tox"}


def _tox_switch_in(b: "Battle", p: "Pokemon", st: dict) -> None:
    # gen 3+ (Showdown tox.onSwitchIn): the counter starts over.  It runs with the rest of the entry effects, so it
    # is skipped when a faster newcomer's Spikes KO cancels them (Battle._run_switch_in_effects)
    st["stage"] = 0


# End-of-turn ordering lives in engine/residual.py (Showdown order / sub-order tables).
STATUSES: dict[str, dict[str, Any]] = {
    "brn": {"on_residual": _brn_residual},
    "psn": {"on_residual": _psn_residual},
    "tox": {"on_residual": _tox_residual, "on_switch_in": _tox_switch_in, "on_switch_out": _tox_switch_out},
    "par": {},
    "slp": {"on_switch_out": _slp_switch_out},
    "frz": {"on_residual": _frz_residual},
}


# --------------------------------------------------------------------------- volatiles
def _leechseed_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    drainer = st["source_side"].active
    if drainer is None or drainer.fainted:
        return
    amount = max(1, p.maxhp // (16 if b.rules["poison_damage"] == "sixteenth" else 8))
    gen1 = b.rules["leech_seed_toxic_counter"]
    if gen1:
        # gen 1 (Showdown gen 1 leechseed): advances and uses the retained Toxic counter (residualdmg), and the
        # drainer recovers the full amount even if the seeded Pokemon had less HP left
        rd = p.volatiles.get("residualdmg")
        if rd is not None:
            rd["counter"] += 1
            amount = max(1, p.maxhp // 16) * rd["counter"]
        elif p.status == "tox":
            p.status_state["stage"] = min(15, p.status_state.get("stage", 0) + 1)
            amount = max(1, p.maxhp // 16) * p.status_state["stage"]
    dmg = b.damage(p, amount, effect="leechseed")
    if gen1:
        b.heal(drainer, amount, effect="leechseed")
    elif dmg:
        b.heal(drainer, dmg, effect="leechseed")


def _curse_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.damage(p, p.maxhp // 4, effect="curse")


def _perish_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.log(f"{p.name}'s perish count fell to {st['duration']}")


def _perish_end(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.log(f"{p.name}'s perish count reached 0")
    b.faint(p, effect="perishsong")


def _taunt_end(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.log(f"{p.name} shook off the taunt")


def _encore_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    slot = p.get_move_slot(st["move"])
    if slot is None or slot.pp <= 0:     # the encored move ran out of PP: Encore ends early
        p.volatiles.pop("encore", None)


def _encore_end(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.log(f"{p.name}'s encore ended")


def _encore_duration(b: "Battle", p: "Pokemon", source) -> int:
    # Showdown gen 2-3 encore durationCallback: random(3, 7), counted down at every end of turn including the
    # one it was applied on.  (The extra turn for a target that has already moved is a gen 5+ rule: the gen 2
    # and gen 4 onStart overrides that gen 3 inherits do not add it.)
    return b.rng.range(3, 7)


def _focuspunch_try_volatile(b: "Battle", p: "Pokemon", st: dict, vid: str, source) -> bool | None:
    # a Pokemon tightening its focus cannot flinch: the hit makes it lose focus instead
    if vid == "flinch":
        return False
    return None


def _partialtrap_duration(b: "Battle", p: "Pokemon", source) -> int | None:
    # gen 2-3 "chip" mode. The timer counts down before the damage each end of turn, so a duration of
    # n gives n-1 turns of damage: Showdown gen 3 rolls 3-6 (2-5 turns), gen 2 rolls 3-5 (2-4 turns).
    # Gen 1 mode is driven by the user's lock instead.
    if b.rules["partial_trap"] == "chip":
        return b.rng.range(3, 6) if b.rules["end_of_turn_order"] == "gen2" else b.rng.range(3, 7)
    return None


def _partialtrap_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    if b.rules["partial_trap"] != "chip":
        return
    src = st.get("source")
    if src is None or not src.is_active or src.fainted:
        p.volatiles.pop("partiallytrapped", None)
        return
    b.log(f"{p.name} is hurt by {st.get('move', 'the trap')}!")
    b.damage(p, p.maxhp // 16, effect="partiallytrapped")


def _nightmare_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    if p.status != "slp":
        p.volatiles.pop("nightmare", None)
        return
    b.log(f"{p.name} is locked in a nightmare!")
    b.damage(p, p.maxhp // 4, effect="nightmare")


def _gen1_reflect(b: "Battle", p: "Pokemon", st: dict, value: int, move, other) -> int | None:
    # gen 1 Reflect: a volatile that doubles the user's Defense against physical hits (not on crits)
    if move is not None and move.category == "Physical" and not getattr(move, "crit", False):
        return value * 2
    return None


def _gen1_lightscreen(b: "Battle", p: "Pokemon", st: dict, value: int, move, other) -> int | None:
    if move is not None and move.category == "Special" and not getattr(move, "crit", False):
        return value * 2
    return None


CONDITIONS: dict[str, dict[str, Any]] = {
    # id: {duration, no_copy, handlers...}
    "flinch": {"duration": 1, "no_copy": True},
    "protect": {"duration": 1, "no_copy": True},
    "endure": {"duration": 1, "no_copy": True},
    "focuspunch": {"duration": 1, "no_copy": True, "on_try_add_volatile": _focuspunch_try_volatile},
    "stall": {"duration": 2, "no_copy": True},
    "twoturnmove": {"duration": 2, "no_copy": True},
    "mustrecharge": {"no_copy": True},
    "destinybond": {"no_copy": True},
    "choicelock": {"no_copy": True},
    # gen 3-4 Flash Fire boosts the damage (ModifyDamagePhase1, see Battle.get_damage), not the attacking stat
    "flashfire": {"no_copy": True},
    "truant": {"no_copy": True},
    "taunt": {"duration": 2, "no_copy": True, "on_end": _taunt_end},
    "encore": {"duration": _encore_duration, "no_copy": True, "on_residual": _encore_residual, "on_end": _encore_end},
    "torment": {"no_copy": True},
    "imprison": {"no_copy": True},
    "substitute": {},
    "leechseed": {"on_residual": _leechseed_residual},
    "curse": {"on_residual": _curse_residual},
    "perishsong": {"duration": 4, "on_residual": _perish_residual, "on_end": _perish_end},
    "trapped": {},
    "confusion": {},                                   # "time" counter handled in Battle._before_move
    "partiallytrapped": {"duration": _partialtrap_duration, "on_residual": _partialtrap_residual},
    "partialtrappinglock": {"no_copy": True},          # gen 1: {"move", "duration", "total", "damage", "locked"}
    "nightmare": {"on_residual": _nightmare_residual, "no_copy": True},   # Showdown noCopy: not Baton-Passed
    "residualdmg": {},                                 # gen 1-2 Toxic counter (Battle._old_status_tick); Baton-Passable
    "reflect": {"on_modify_def": _gen1_reflect},       # gen 1 volatile form (gen 2+ Reflect is a side condition)
    "lightscreen": {"on_modify_spd": _gen1_lightscreen},
    "defensecurl": {"no_copy": True},
}


# --------------------------------------------------------------------------- side / slot conditions
def _spikes_switch_in(b: "Battle", p: "Pokemon", st: dict) -> None:
    if not p.is_grounded():
        return
    layers = st.get("layers", 1)
    dmg = (p.maxhp * (0, 3, 4, 6)[layers]) // 24
    if b.rules["spikes_damage"] == "type_scaled" and not b.dex.type_immune("Ground", p.types):
        # layer fraction x the Ground type's effectiveness against the Pokemon (x2 per weakness, x1/2 per resistance)
        eff = b.dex.effectiveness("Ground", p.types)
        num = p.maxhp * (0, 3, 4, 6)[layers]
        dmg = max(1, (num << eff) // 24 if eff >= 0 else num // (24 << -eff))
    b.log(f"{p.name} is hurt by the spikes!")
    b.damage(p, dmg, effect="spikes")


def _screen_end(b: "Battle", side, st: dict, name: str) -> None:
    b.log(f"{side.name}'s {name} wore off")


SIDE_CONDITIONS: dict[str, dict[str, Any]] = {
    "spikes": {"on_switch_in": _spikes_switch_in, "max_layers": 3},
    "lightscreen": {"duration": 5, "on_end": lambda b, s, st: _screen_end(b, s, st, "Light Screen")},
    "reflect": {"duration": 5, "on_end": lambda b, s, st: _screen_end(b, s, st, "Reflect")},
}

SLOT_CONDITIONS: dict[str, dict[str, Any]] = {
    "wish": {"duration": 2},
}


# --------------------------------------------------------------------------- weather
def _sand_residual(b: "Battle", p: "Pokemon") -> None:
    if any(p.has_type(t) for t in ("Rock", "Ground", "Steel")):
        return
    if b.run_immunity(p, "sandstorm") is False:
        return
    b.log(f"{p.name} is buffeted by the sandstorm!")
    b.damage(p, p.maxhp // (8 if b.rules["sandstorm_damage"] == "eighth" else 16), effect="sandstorm")


def _hail_residual(b: "Battle", p: "Pokemon") -> None:
    if p.has_type("Ice"):
        return
    if b.run_immunity(p, "hail") is False:
        return
    b.log(f"{p.name} is buffeted by the hail!")
    b.damage(p, p.maxhp // 16, effect="hail")


def _rain_damage(b: "Battle", move, dmg: int) -> int | None:
    if move.type == "Water":
        return b.modify(dmg, 1.5)
    if move.type == "Fire":
        return b.modify(dmg, 0.5)
    return None


def _sun_damage(b: "Battle", move, dmg: int) -> int | None:
    if move.type == "Fire":
        return b.modify(dmg, 1.5)
    if move.type == "Water":
        return b.modify(dmg, 0.5)
    return None


WEATHERS: dict[str, dict[str, Any]] = {
    "raindance": {"name": "Rain", "on_modify_damage": _rain_damage},
    "sunnyday": {"name": "Sun", "on_modify_damage": _sun_damage},
    "sandstorm": {"name": "Sandstorm", "on_residual": _sand_residual},
    "hail": {"name": "Hail", "on_residual": _hail_residual},
}
