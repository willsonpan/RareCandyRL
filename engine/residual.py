"""End-of-turn ("residual") resolution, following Pokemon Showdown's ``fieldEvent('Residual')``.

Every end-of-turn effect on the field becomes one handler:

* the weather (field), each side condition with a timer (Reflect, Light Screen, Safeguard, Mist),
* each slot condition (Wish, Future Sight),
* and, for each active Pokemon, its status, volatiles, ability and item.

Handlers are sorted the way Showdown sorts them: by *order* (lowest first; handlers
without an order run last), then by the holder's current Speed (fastest first;
field and side handlers count as Speed 0), then by *sub-order*.  Exact ties are
broken at random.  Because most per-Pokemon effects share order 10 in gen 3, the
faster Pokemon's Leftovers, poison, Leech Seed ... all resolve before the slower
Pokemon's, and within one Pokemon they follow the sub-order (Leftovers 4, Leech
Seed 5, poison/burn 6, Nightmare 7, Curse 8, trapping 9, Encore 14, Taunt 15).

A handler whose effect has a timer first counts the timer down; if it reaches
zero the effect ends instead of acting (a 5-turn sandstorm therefore damages on
the turn it is set and the next three, and subsides on the fifth).  Handlers of a
fainted Pokemon are skipped, except slot conditions (Wish heals whoever occupies
the slot).  The battle checks for a winner after every handler that acts, as Showdown does, but not
after an effect merely expires: two Perish Song counts reaching zero are resolved together (a tie when
both were last Pokemon).

The (order, sub-order) numbers below are the effective values of Showdown's gen 3
and gen 2 mods (``data/mods/gen{3,4}`` on top of ``data/conditions.ts`` / ``moves.ts``;
``data/mods/gen2`` for the gen 2 table), pinned to the commit in
``scripts/fetch_raw.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from .effects import ABILITIES, CONDITIONS, ITEMS, SIDE_CONDITIONS, WEATHERS
from .effects.conditions import STATUSES

if TYPE_CHECKING:
    from .battle import Battle
    from .state import Pokemon, Side

LAST = 1 << 32          # Showdown: a missing order sorts after every explicit order

# default sub-orders by effect type (Showdown Battle.resolvePriority)
SUB_DEFAULT = {"status": 2, "volatile": 2, "slot": 3, "side": 4, "weather": 5, "ability": 7, "item": 8}

# key -> (order, sub_order); keys are "<kind>:<id>" or "weather"
_GEN3_PER_POKEMON = {
    "volatile:ingrain": (10, 1),
    "ability:raindish": (10, 3), "ability:speedboost": (10, 3), "ability:shedskin": (10, 3),
    "item:leftovers": (10, 4), "item:liechiberry": (10, 4), "item:salacberry": (10, 4), "item:petayaberry": (10, 4),
    "item:berry": (10, 8), "item:goldberry": (10, 8),
    "volatile:leechseed": (10, 5),
    "status:brn": (10, 6), "status:psn": (10, 6), "status:tox": (10, 6),
    "volatile:nightmare": (10, 7),
    "volatile:curse": (10, 8),
    "volatile:partiallytrapped": (10, 9),
    "volatile:uproar": (10, 11),
    "volatile:encore": (10, 14),
    "volatile:taunt": (10, 15),
    "volatile:yawn": (10, 19),
    "ability:truant": (27, 7),
}

ORDER_TABLES: dict[str, dict[str, tuple[int, int]]] = {
    "gen3": {
        "side:reflect": (1, 4), "side:lightscreen": (2, 4), "side:mist": (3, 4), "side:safeguard": (4, 4),
        "slot:wish": (7, 3),
        "weather": (8, 5),
        **_GEN3_PER_POKEMON,
        "slot:futuremove": (11, 3),
        "volatile:perishsong": (12, 2),
    },
    "gen2": {
        "slot:futuremove": (1, 3),
        "weather": (2, 5),
        "volatile:partiallytrapped": (3, 1),
        "volatile:perishsong": (4, 2),
        "item:leftovers": (5, 1),
        "status:frz": (7, 2),
        "slot:wish": (7, 3),
        "side:safeguard": (8, 4), "side:reflect": (9, 4), "side:lightscreen": (9, 4),
        **{k: v for k, v in _GEN3_PER_POKEMON.items() if k not in ("item:leftovers", "volatile:partiallytrapped", "volatile:encore")},
        "volatile:encore": (13, 2),
    },
}

# effects whose damage moves to "right after the afflicted Pokemon's move" under status_damage_timing = after_move
AFTER_MOVE_STATUSES = ("brn", "psn", "tox")
AFTER_MOVE_VOLATILES = ("leechseed", "nightmare", "curse")   # Showdown gen 2 AfterMoveSelf priorities 2, 1, 0


@dataclass
class Handler:
    order: int | None
    sub: int
    speed: int
    kind: str                       # weather | side | slot | status | volatile | ability | item
    key: str                        # effect id
    holder: Any                     # Pokemon (status/volatile/ability/item/slot) or Side (side) or None (weather)
    state: dict | None
    fn: Callable | None             # on_residual
    end: Callable | None            # on_end

    def sort_key(self):
        return (self.order if self.order is not None else LAST, -self.speed, self.sub)


def _lookup(table: dict, kind: str, key: str) -> tuple[int | None, int]:
    if kind == "weather":
        return table.get("weather", (None, SUB_DEFAULT["weather"]))
    return table.get(f"{kind}:{key}", (None, SUB_DEFAULT[kind]))


def collect_handlers(b: "Battle") -> list[Handler]:
    table = ORDER_TABLES[b.rules["end_of_turn_order"]]
    after_move = b.rules["status_damage_timing"] == "after_move"
    out: list[Handler] = []
    # field: weather
    if b.field.weather:
        order, sub = _lookup(table, "weather", b.field.weather)
        out.append(Handler(order, sub, 0, "weather", b.field.weather, None, None, WEATHERS[b.field.weather].get("on_residual"), None))
    for side in b.sides:
        # side conditions with a timer or an end-of-turn effect
        for sid, st in side.conditions.items():
            spec = SIDE_CONDITIONS.get(sid, {})
            if "duration" in st or spec.get("on_residual"):
                order, sub = _lookup(table, "side", sid)
                out.append(Handler(order, sub, 0, "side", sid, side, st, spec.get("on_residual"), spec.get("on_end")))
        p = side.active
        if p is None:
            continue
        speed = 0 if p.fainted else b.action_speed(p)
        # slot conditions (Wish): belong to the position, run even if the occupant fainted
        for cid, st in side.slot_conditions.items():
            order, sub = _lookup(table, "slot", cid)
            out.append(Handler(order, sub, speed, "slot", cid, p, st, None, None))
        if p.status:
            spec = STATUSES.get(p.status, {})
            if spec.get("on_residual") and not (after_move and p.status in AFTER_MOVE_STATUSES):
                order, sub = _lookup(table, "status", p.status)
                out.append(Handler(order, sub, speed, "status", p.status, p, p.status_state, spec["on_residual"], None))
        for vid, st in p.volatiles.items():
            spec = CONDITIONS.get(vid, {})
            fn = spec.get("on_residual")
            if after_move and vid in AFTER_MOVE_VOLATILES:
                fn = None
            if fn or "duration" in st:
                order, sub = _lookup(table, "volatile", vid)
                out.append(Handler(order, sub, speed, "volatile", vid, p, st, fn, spec.get("on_end")))
        spec = ABILITIES.get(p.ability, {})
        if spec.get("on_residual"):
            order, sub = _lookup(table, "ability", p.ability)
            out.append(Handler(order, sub, speed, "ability", p.ability, p, None, spec["on_residual"], None))
        if p.item:
            spec = ITEMS.get(p.item, {})
            if spec.get("on_residual"):
                order, sub = _lookup(table, "item", p.item)
                out.append(Handler(order, sub, speed, "item", p.item, p, None, spec["on_residual"], None))
    return out


def speed_sort(b: "Battle", handlers: list[Handler]) -> list[Handler]:
    """Showdown's speedSort: stable order by key, exact ties shuffled."""
    handlers = sorted(handlers, key=Handler.sort_key)
    out: list[Handler] = []
    i = 0
    while i < len(handlers):
        j = i + 1
        while j < len(handlers) and handlers[j].sort_key() == handlers[i].sort_key():
            j += 1
        group = handlers[i:j]
        if len(group) > 1:
            b.rng.shuffle(group)
        out.extend(group)
        i = j
    return out


def _still_present(b: "Battle", h: Handler) -> bool:
    """The effect may have been removed by an earlier handler this phase."""
    p = h.holder
    if h.kind == "weather":
        return b.field.weather == h.key
    if h.kind == "side":
        return p.conditions.get(h.key) is h.state
    if h.kind == "slot":
        return p.side.slot_conditions.get(h.key) is h.state
    if h.kind == "status":
        return p.status == h.key
    if h.kind == "volatile":
        return p.volatiles.get(h.key) is h.state
    if h.kind == "ability":
        return p.ability == h.key
    if h.kind == "item":
        return p.item == h.key
    return False


def _end(b: "Battle", h: Handler) -> None:
    p = h.holder
    if h.kind == "side":
        p.conditions.pop(h.key, None)
        if h.end:
            h.end(b, p, h.state)
    elif h.kind == "slot":
        p.side.slot_conditions.pop(h.key, None)
        if h.key == "wish":
            # gen 3-4: half of the *recipient's* max HP (Showdown gen 4 moves.ts wish)
            target = p.side.active
            if target is not None and not target.fainted and b.heal(target, target.maxhp // 2, effect="wish"):
                b.log(f"{h.state['source'].name}'s wish came true!")
    elif h.kind == "volatile":
        p.volatiles.pop(h.key, None)
        if h.end:
            h.end(b, p, h.state)


def _weather_upkeep(b: "Battle", h: Handler) -> None:
    if b.field.weather_turns is not None:
        b.field.weather_turns -= 1
        if b.field.weather_turns <= 0:
            b.clear_weather()
            return
    if h.fn is None:
        return
    actives = [s.active for s in b.sides if s.active is not None and not s.active.fainted]
    actives.sort(key=lambda q: -b.action_speed(q))
    # equal Speed: random order, as in Showdown's eachEvent('Weather')
    i = 0
    while i < len(actives):
        j = i + 1
        while j < len(actives) and b.action_speed(actives[j]) == b.action_speed(actives[i]):
            j += 1
        if j - i > 1:
            group = actives[i:j]
            b.rng.shuffle(group)
            actives[i:j] = group
        i = j
    for q in actives:
        if not q.fainted:
            h.fn(b, q)


def run_residual(b: "Battle") -> None:
    handlers = speed_sort(b, collect_handlers(b))
    queued: set[int] = set()     # Pokemon knocked out by an expiring effect whose faint Showdown has not processed yet
    for h in handlers:
        if b.ended:
            return
        p = h.holder
        if h.kind not in ("weather", "side", "slot") and p.fainted:
            if id(p) in queued:
                # Showdown fieldEvent: the holder is only faintQueued, so its next handler still runs (doing
                # nothing at 0 HP) and is followed by faintMessages / checkWin
                queued.clear()
                b._check_end()
            continue
        if not _still_present(b, h):
            continue
        if h.kind == "weather":
            _weather_upkeep(b, h)
        else:
            st = h.state
            if st is not None and "duration" in st:
                st["duration"] -= 1
                if st["duration"] <= 0:
                    # Showdown fieldEvent: an expiring effect does not run faintMessages/checkWin, so faints it
                    # causes (Perish Song) are resolved together with the next handler's or at the end.
                    was_fainted = h.kind not in ("weather", "side") and getattr(p, "fainted", False)
                    _end(b, h)
                    if h.kind not in ("weather", "side") and getattr(p, "fainted", False) and not was_fainted:
                        queued.add(id(p))
                    continue
            if h.fn is not None:
                if h.kind in ("ability", "item"):
                    h.fn(b, p, None)
                else:
                    h.fn(b, p, st)
        queued.clear()
        b._check_end()
