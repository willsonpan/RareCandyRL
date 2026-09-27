"""Consumable ("bag") items usable during a battle: Potions, Revives, status cures, Elixirs, X items.

Not part of standard competitive play; enabled by the ``bag_items`` rule with per-item limits in
``bag_contents``.  Using an item takes the trainer's action for the turn (the active Pokemon does
not move); items are used after switches and before moves, in Speed order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .battle import Battle
    from .state import Pokemon, Side


@dataclass(frozen=True)
class BagItem:
    id: str
    name: str
    kind: str                 # heal | cure | revive | pp | boost
    desc: str
    amount: int | None = None         # heal: HP (None = full); pp: PP per move (None = full); revive: 1/amount of max HP
    statuses: tuple[str, ...] = ()    # cure: which statuses ("all" = any status and confusion)
    stat: str | None = None           # boost: stat raised by one stage


MAX_PER_ITEM = 10
BAG_KIND_LABELS = {"heal": "Healing", "revive": "Revive", "cure": "Status cure", "pp": "PP restore", "boost": "Stat boost (active Pokemon)"}

BAG_ITEMS: dict[str, BagItem] = {b.id: b for b in [
    BagItem("potion", "Potion", "heal", "Restores 20 HP to one Pokemon.", amount=20),
    BagItem("superpotion", "Super Potion", "heal", "Restores 50 HP to one Pokemon.", amount=50),
    BagItem("hyperpotion", "Hyper Potion", "heal", "Restores 200 HP to one Pokemon.", amount=200),
    BagItem("maxpotion", "Max Potion", "heal", "Fully restores one Pokemon's HP."),
    BagItem("fullrestore", "Full Restore", "heal", "Fully restores one Pokemon's HP and cures its status and confusion.", statuses=("all",)),
    BagItem("revive", "Revive", "revive", "Revives a fainted Pokemon with half its HP.", amount=2),
    BagItem("maxrevive", "Max Revive", "revive", "Revives a fainted Pokemon with full HP.", amount=1),
    BagItem("antidote", "Antidote", "cure", "Cures poison.", statuses=("psn", "tox")),
    BagItem("parlyzheal", "Paralyze Heal", "cure", "Cures paralysis.", statuses=("par",)),
    BagItem("awakening", "Awakening", "cure", "Wakes a sleeping Pokemon.", statuses=("slp",)),
    BagItem("burnheal", "Burn Heal", "cure", "Cures a burn.", statuses=("brn",)),
    BagItem("iceheal", "Ice Heal", "cure", "Thaws a frozen Pokemon.", statuses=("frz",)),
    BagItem("fullheal", "Full Heal", "cure", "Cures any status condition and confusion.", statuses=("all",)),
    BagItem("elixir", "Elixir", "pp", "Restores 10 PP to every move of one Pokemon.", amount=10),
    BagItem("maxelixir", "Max Elixir", "pp", "Fully restores the PP of every move of one Pokemon."),
    BagItem("xattack", "X Attack", "boost", "Raises the active Pokemon's Attack by one stage.", stat="atk"),
    BagItem("xdefend", "X Defend", "boost", "Raises the active Pokemon's Defense by one stage.", stat="def"),
    BagItem("xspecial", "X Special", "boost", "Raises the active Pokemon's Sp. Atk by one stage (the Special stat in gen 1).", stat="spa"),
    BagItem("xspeed", "X Speed", "boost", "Raises the active Pokemon's Speed by one stage.", stat="spe"),
]}


def _cures(item: BagItem, p: "Pokemon") -> bool:
    if "all" in item.statuses:
        return p.status is not None or "confusion" in p.volatiles
    return p.status in item.statuses


def bag_targets(b: "Battle", side: "Side", item_id: str) -> list[int]:
    """Team positions the item can be used on right now (empty if it would do nothing)."""
    item = BAG_ITEMS[item_id]
    out = []
    for p in side.team:
        if item.kind == "heal":
            ok = not p.fainted and (p.hp < p.maxhp or (item.statuses and _cures(item, p)))
        elif item.kind == "cure":
            ok = not p.fainted and _cures(item, p)
        elif item.kind == "revive":
            ok = p.fainted
        elif item.kind == "pp":
            ok = not p.fainted and any(ms.pp < ms.maxpp for ms in p.moves)
        else:   # boost: active Pokemon only
            ok = p.is_active and not p.fainted and p.boosts.get(item.stat, 0) < 6
        if ok:
            out.append(p.position)
    return out


def use_bag_item(b: "Battle", side: "Side", item_id: str, position: int) -> None:
    item = BAG_ITEMS[item_id]
    p = side.team[position]
    if side.bag.get(item_id, 0) <= 0 or position not in bag_targets(b, side, item_id):
        b.log(f"{side.name} tried to use a {item.name}, but it had no effect.")
        return
    side.bag[item_id] -= 1
    b.log(f"{side.name} used a {item.name} on {p.name}!")
    if item.kind == "heal":
        if p.hp < p.maxhp:
            b.heal(p, item.amount if item.amount is not None else p.maxhp, effect=item_id)
        if item.statuses and _cures(item, p):
            _cure(b, p, item)
    elif item.kind == "cure":
        _cure(b, p, item)
    elif item.kind == "revive":
        p.fainted = False
        p.status = None
        p.status_state = {}
        p.volatiles = {}
        p.hp = max(1, p.maxhp // item.amount)
        b.log(f"{p.name} was revived ({p.hp}/{p.maxhp})!")
    elif item.kind == "pp":
        for ms in p.moves:
            ms.pp = ms.maxpp if item.amount is None else min(ms.maxpp, ms.pp + item.amount)
        b.log(f"{p.name}'s PP was restored!")
    else:
        b.boost(p, {item.stat: 1}, source=p, effect=item_id)


def _cure(b: "Battle", p: "Pokemon", item: BagItem) -> None:
    if p.status is not None:
        b.cure_status(p)
    if "all" in item.statuses and "confusion" in p.volatiles:
        p.volatiles.pop("confusion")
        b.log(f"{p.name} snapped out of its confusion!")
