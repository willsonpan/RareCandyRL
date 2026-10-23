"""Observation API: what a side is allowed to know about a battle.

Bots and the web client must read this view, never the raw ``Battle``. Own
team, field effects and already-public events are always included. Opponent
species / moves / abilities / items are included when the ``open_info`` rule
says they start public, or when they have been sent out, used or activated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .dex import PHYSICAL_TYPES, move_category, move_numbers

from .bag import BAG_ITEMS

if TYPE_CHECKING:
    from .battle import Battle
    from .state import Pokemon, Side

PUBLIC_VOLATILES = {
    "substitute", "leechseed", "curse", "perishsong", "taunt", "encore", "torment", "imprison",
    "trapped", "destinybond", "focuspunch", "twoturnmove", "mustrecharge", "flashfire",
    "confusion", "partiallytrapped", "partialtrappinglock",
}


def observe(battle: "Battle", side: int) -> dict[str, Any]:
    """Public state from *side*'s point of view (0 or 1)."""
    me, opp = battle.sides[side], battle.sides[1 - side]
    return {
        "side": side,
        "turn": battle.turn,
        "phase": battle.phase,
        "ended": battle.ended,
        "winner": battle.winner,
        "weather": battle.field.weather,
        "weatherTurns": battle.field.weather_turns,
        "rules": _public_rules(battle.rules),
        "me": _own_side(battle, me),
        "opp": _foe_side(battle, opp),
    }


def _public_rules(rules) -> dict[str, Any]:
    """Format rules are public to both players (not hidden opponent state)."""
    out: dict[str, Any] = {}
    for k, v in rules.values.items():
        if isinstance(v, list):
            out[k] = list(v)
        elif isinstance(v, dict):
            out[k] = dict(v)
        else:
            out[k] = v
    return out


def _own_side(battle: "Battle", side: "Side") -> dict[str, Any]:
    return {
        "team": [_own_pokemon(battle, p) for p in side.team],
        "conditions": _conditions(side),
        "wish": "wish" in side.slot_conditions,
        "bag": [{"id": k, "name": BAG_ITEMS[k].name, "count": n} for k, n in side.bag.items()] if battle.rules["bag_items"] else None,
    }


def _foe_side(battle: "Battle", side: "Side") -> dict[str, Any]:
    return {
        "team": [_foe_pokemon(battle, p) for p in side.team],
        "conditions": _conditions(side),
        "bagCount": sum(side.bag.values()) if battle.rules["bag_items"] else None,
    }


def _own_pokemon(battle: "Battle", p: "Pokemon") -> dict[str, Any]:
    dex = battle.dex
    d = _pokemon_identity(p)
    d.update({
        "revealed": True,
        "hp": p.hp, "maxhp": p.maxhp,
        "item": p.item,
        "itemName": dex.items[p.item].name if p.item in dex.items else p.item,
        "ability": p.ability,
        "abilityName": dex.abilities[p.ability].name if p.ability in dex.abilities else (p.ability or "no ability"),
        "stats": dict(p.stats), "level": p.level,
        "moves": [_move_view(battle, ms, pp=True, owner=p) for ms in p.moves],
        "boosts": {k: v for k, v in p.boosts.items() if v} if p.is_active else {},
        "volatiles": _volatiles(p) if p.is_active else [],
    })
    return d


def _foe_pokemon(battle: "Battle", p: "Pokemon") -> dict[str, Any]:
    """Opponent Pokemon: identity only if sent out or ``pokemon`` is in ``open_info``."""
    rules = battle.rules
    dex = battle.dex
    species_known = p.revealed or rules.reveals("pokemon")
    if not species_known:
        return {"revealed": False, "fainted": False, "position": p.position}
    d = _pokemon_identity(p)
    d.update({
        "revealed": True,
        "hpPct": round(100 * p.hp / p.maxhp, 1) if p.maxhp else 0.0,
        "boosts": {k: v for k, v in p.boosts.items() if v} if p.is_active else {},
        "volatiles": _volatiles(p) if p.is_active else [],
    })
    known_moves = set(p.revealed_moves)
    if rules.reveals("moves"):
        known_moves.update(ms.id for ms in p.moves)
    d["revealedMoves"] = [dex.moves[m].name if m in dex.moves else m for m in sorted(known_moves)]
    # the subset actually used in this battle (revealedMoves also holds moves shown by an open team sheet)
    d["usedMoves"] = [dex.moves[m].name if m in dex.moves else m for m in sorted(p.revealed_moves)]
    if rules.reveals("moves"):
        d["moves"] = [_move_view(battle, ms, pp=False) for ms in p.moves]
    ability_known = rules.reveals("abilities") or p.revealed_ability
    if ability_known:
        d["ability"] = p.ability
        d["abilityName"] = dex.abilities[p.ability].name if p.ability in dex.abilities else (p.ability or "no ability")
    item_known = rules.reveals("items") or p.revealed_item or bool(p.item_consumed)
    if item_known:
        d["item"] = p.item
        d["itemName"] = dex.items[p.item].name if p.item in dex.items else p.item
        d["lostItem"] = dex.items[p.item_consumed].name if p.item_consumed in dex.items else None
    elif p.item_consumed:
        d["lostItem"] = dex.items[p.item_consumed].name if p.item_consumed in dex.items else p.item_consumed
    return d


def _pokemon_identity(p: "Pokemon") -> dict[str, Any]:
    return {
        "name": p.name, "species": p.species.id, "speciesName": p.species.name, "types": list(p.types),
        "status": p.status, "fainted": p.fainted, "position": p.position, "isActive": p.is_active and not p.fainted,
    }


def _move_view(battle: "Battle", ms, *, pp: bool, owner=None) -> dict[str, Any]:
    m = battle.dex.moves[ms.id]
    bp, acc = move_numbers(m, battle.rules)           # the move_numbers / knock_off_rule patches
    d = {"id": ms.id, "name": m.name, "type": m.type, "category": move_category(m, battle.rules),
         "basePower": bp, "accuracy": acc}
    if m.base_id == "hiddenpower" and battle.rules["hidden_power_power"] == "fixed60":
        d["basePower"] = 60                           # gen 6+: the same for everybody
    if owner is not None and m.base_id == "hiddenpower":
        # our own Hidden Power: the type / power its IVs give (the opponent only sees the move's name)
        d["type"], d["basePower"] = owner.hp_type, owner.hp_power
        d["category"] = ("Special" if battle.rules["category_rule"] == "by_move"
                         else "Physical" if owner.hp_type in PHYSICAL_TYPES else "Special")
    if pp:
        d["pp"] = ms.pp
        d["maxpp"] = ms.maxpp
    return d


def _conditions(side: "Side") -> dict[str, Any]:
    return {k: {kk: vv for kk, vv in v.items() if kk in ("layers", "duration")} for k, v in side.conditions.items()}


def _volatiles(p: "Pokemon") -> list[dict]:
    out = []
    for k, st in p.volatiles.items():
        if k not in PUBLIC_VOLATILES:
            continue
        d: dict[str, Any] = {"id": k}
        # These trap counters are random and hidden. Publish only the current
        # restriction, never the source object or the number of turns left.
        if "duration" in st and k not in ("partiallytrapped", "partialtrappinglock"):
            d["turns"] = st["duration"]
        if k == "substitute":
            d["hp"] = st.get("hp")
        elif k == "partiallytrapped" and p.rules["partial_trap"] == "gen1_skip":
            d["blocksMove"] = True            # gen 1: the volatile itself stops every move while it lasts
        elif k == "partialtrappinglock":
            d["move"] = st.get("move")
            d["continuing"] = True            # the next use repeats the locked damage; the turns left stay hidden
        out.append(d)
    return out
