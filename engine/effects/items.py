"""Item handlers for the 16 pool items (gen 3 behaviour: type items boost the attacking stat)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..battle import ActiveMove, Battle
    from ..state import Pokemon


def _priority(n: int):
    """Showdown handler priority (higher runs first); only matters for the rounding of 3+ chained modifiers."""
    def deco(fn):
        fn.priority = n
        return fn
    return deco


def _type_boost(type_: str, stat_event: str):
    """Gen 3 (Showdown gen 3 items.ts): x1.1 on the attacking stat of a move of ``type_``. Both attacking stats are
    hooked: only the one the move uses is asked for, so under category_rule=by_type this is ``stat_event`` alone, and
    under by_move a move whose category flipped keeps its boost."""
    @_priority(1)
    def modify(b: "Battle", p: "Pokemon", st, value: int, move: "ActiveMove", other) -> None:
        if move is not None and move.type == type_:
            b.chain_modify(1.1)
    return {"on_modify_atk": modify, "on_modify_spa": modify}


@_priority(1)
def _choiceband_atk(b, p, st, atk, move, other):
    b.chain_modify(1.5)


def _choiceband_modify_move(b: "Battle", p: "Pokemon", st, move: "ActiveMove") -> None:
    # Showdown: the lock starts in ModifyMove, so a move that then fails (Focus Punch, no target) still locks
    if "choicelock" not in p.volatiles and move.id != "struggle":
        p.volatiles["choicelock"] = {"move": move.id}
        move.fresh_choice_lock = True            # gen 3 Sleep Talk: a lock made by this very move does not stop it


def _choice_after_move(b: "Battle", p: "Pokemon", st, move) -> None:
    # Showdown gen 3-4 choiceband.onAfterMove: a Choice item obtained during the move (Thief) locks it too
    if "choicelock" not in p.volatiles and move.id != "struggle" and p.has_move(move.id):
        p.volatiles["choicelock"] = {"move": move.id}


@_priority(1)
def _thickclub_atk(b, p, st, atk, move, other):
    if p.species.id in ("cubone", "marowak"):
        b.chain_modify(2)


def _leftovers_residual(b: "Battle", p: "Pokemon", st) -> None:
    if b.heal(p, p.maxhp // 16, effect="leftovers"):
        p.revealed_item = True
        b.log(f"{p.name} restored a little HP using its Leftovers!")


def _focusband_damage(b: "Battle", p: "Pokemon", st, damage: int, source, effect):
    if b.is_move_effect(effect) and damage >= p.hp and b.rng.chance(1, 10):
        p.revealed_item = True
        b.log(f"{p.name} hung on using its Focus Band!")
        return p.hp - 1
    return None


def _pinch_berry(stat: str):
    def on_residual(b: "Battle", p: "Pokemon", st) -> None:
        if p.hp * 4 <= p.maxhp:
            b.eat_item(p)
            b.boost(p, {stat: 1}, source=p, effect="berry")
    return {"on_residual": on_residual}


def _lum_update(b: "Battle", p: "Pokemon", st) -> None:
    if p.status or "confusion" in p.volatiles:
        b.eat_item(p)
        if p.status:
            b.cure_status(p)
        p.volatiles.pop("confusion", None)


def _chesto_update(b: "Battle", p: "Pokemon", st) -> None:
    if p.status == "slp":
        b.eat_item(p)
        b.cure_status(p)


def _goldberry_residual(b: "Battle", p: "Pokemon", st) -> None:
    # gen 2 healing berries activate at the end of the turn (Showdown: onResidual, hp < maxhp / 2)
    if p.hp * 2 < p.maxhp:
        b.eat_item(p)
        b.heal(p, 30, effect="goldberry")


def _berry_residual(b: "Battle", p: "Pokemon", st) -> None:
    if p.hp * 2 < p.maxhp:
        b.eat_item(p)
        b.heal(p, 10, effect="berry")


ITEMS: dict[str, dict[str, Any]] = {
    "blackbelt": _type_boost("Fighting", "on_modify_atk"),
    "blackglasses": _type_boost("Dark", "on_modify_spa"),
    "hardstone": _type_boost("Rock", "on_modify_atk"),
    "magnet": _type_boost("Electric", "on_modify_spa"),
    "mysticwater": _type_boost("Water", "on_modify_spa"),
    "nevermeltice": _type_boost("Ice", "on_modify_spa"),
    "softsand": _type_boost("Ground", "on_modify_atk"),
    "choiceband": {"on_modify_atk": _choiceband_atk, "on_modify_move": _choiceband_modify_move, "on_after_move": _choice_after_move},
    "thickclub": {"on_modify_atk": _thickclub_atk},
    "leftovers": {"on_residual": _leftovers_residual},
    "focusband": {"on_damage": _focusband_damage},
    "liechiberry": _pinch_berry("atk"),
    "petayaberry": _pinch_berry("spa"),
    "salacberry": _pinch_berry("spe"),
    "lumberry": {"on_update": _lum_update},
    "chestoberry": {"on_update": _chesto_update},
    # gen 2 pool
    "charcoal": _type_boost("Fire", "on_modify_spa"),
    "miracleseed": _type_boost("Grass", "on_modify_spa"),
    "miracleberry": {"on_update": _lum_update},          # gen 2 name of Lum Berry
    "goldberry": {"on_residual": _goldberry_residual},
    "berry": {"on_residual": _berry_residual},
    "mintberry": {"on_update": _chesto_update},          # gen 2 name of Chesto Berry
}
