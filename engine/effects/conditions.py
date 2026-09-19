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
    b.damage(p, p.maxhp // 8, effect="psn")


def _tox_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    if st.get("stage", 0) < 15:
        st["stage"] = st.get("stage", 0) + 1
    b.damage(p, max(1, p.maxhp // 16) * st["stage"], effect="tox")


def _brn_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.damage(p, p.maxhp // (16 if b.rules["burn_damage"] == "sixteenth" else 8), effect="brn")


STATUSES: dict[str, dict[str, Any]] = {
    "brn": {"on_residual": _brn_residual, "residual_order": 10},
    "psn": {"on_residual": _psn_residual, "residual_order": 9},
    "tox": {"on_residual": _tox_residual, "residual_order": 9},
    "par": {},
    "slp": {},
    "frz": {},
}


# --------------------------------------------------------------------------- volatiles
def _leechseed_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    drainer = st["source_side"].active
    if drainer is None or drainer.fainted:
        return
    amount = p.maxhp // 8
    if b.rules["leech_seed_toxic_counter"] and p.status == "tox":
        # gen 1-2: Leech Seed shares (and advances) the Toxic counter
        p.status_state["stage"] = min(15, p.status_state.get("stage", 0) + 1)
        amount = max(1, p.maxhp // 16) * p.status_state["stage"]
    dmg = b.damage(p, amount, effect="leechseed")
    if dmg:
        b.heal(drainer, dmg, effect="leechseed")


def _curse_residual(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.damage(p, p.maxhp // 4, effect="curse")


def _perish_end(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.log(f"{p.name}'s perish count reached 0")
    b.faint(p, effect="perishsong")


def _taunt_end(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.log(f"{p.name} shook off the taunt")


def _encore_end(b: "Battle", p: "Pokemon", st: dict) -> None:
    b.log(f"{p.name}'s encore ended")


def _encore_duration(b: "Battle", p: "Pokemon", source) -> int:
    return b.rng.range(3, 7)   # 3-6 turns in gen 3


def _flashfire_modify(b: "Battle", p: "Pokemon", st: dict, value: int, move, other) -> int | None:
    if move is not None and move.type == "Fire":
        return b.modify(value, 1.5)
    return None


CONDITIONS: dict[str, dict[str, Any]] = {
    # id: {duration, no_copy, handlers...}
    "flinch": {"duration": 1, "no_copy": True},
    "protect": {"duration": 1, "no_copy": True},
    "endure": {"duration": 1, "no_copy": True},
    "focuspunch": {"duration": 1, "no_copy": True},
    "stall": {"duration": 2, "no_copy": True},
    "twoturnmove": {"duration": 2, "no_copy": True},
    "mustrecharge": {"no_copy": True},
    "destinybond": {"no_copy": True},
    "choicelock": {"no_copy": True},
    "flashfire": {"no_copy": True, "on_modify_atk": _flashfire_modify, "on_modify_spa": _flashfire_modify},
    "truant": {"no_copy": True},
    "taunt": {"duration": 2, "no_copy": True, "on_end": _taunt_end},
    "encore": {"duration": _encore_duration, "no_copy": True, "on_end": _encore_end},
    "torment": {"no_copy": True},
    "imprison": {"no_copy": True},
    "substitute": {},
    "leechseed": {"on_residual": _leechseed_residual, "residual_order": 8},
    "curse": {"on_residual": _curse_residual, "residual_order": 10.8},
    "perishsong": {"duration": 4, "on_end": _perish_end},
    "trapped": {},
}


# --------------------------------------------------------------------------- side / slot conditions
def _spikes_switch_in(b: "Battle", p: "Pokemon", st: dict) -> None:
    if not p.is_grounded():
        return
    layers = st.get("layers", 1)
    dmg = (p.maxhp * (0, 3, 4, 6)[layers]) // 24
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
