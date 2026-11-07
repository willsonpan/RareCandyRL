"""Public battle state rebuilt from a replay log (idea 1, option A: public information only, for both sides).

For every decision in a log (the same decisions battle_bot/replays.py extracts), this gives the state before the decision,
seen the way a player sees it: each side's sent-out Pokemon with HP percent, status, boosts, volatile statuses, revealed
moves, ability and item; the side conditions; the weather; and the team size. Nothing hidden is filled in: a Pokemon or
move the log never shows stays unknown, for the human's own side as for the other. The shape mirrors the foe view of
engine/observe.py (``hpPct``, ``boosts``, ``revealedMoves``, ``ability``, ``item``), so one feature encoder can serve
both the replays and the bot.

    states = replay_states(log)     # one dict per decision: turn, side, kind, action, state
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from engine.observe import PUBLIC_VOLATILES

from .public_view import norm

BOOST_STATS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")


def _species(details: str) -> str:
    return (details or "").split(",")[0].strip()


def _side(actor: str) -> int | None:
    m = re.match(r"^p([12])", actor or "")
    return None if not m else int(m.group(1)) - 1


def _hp(text: str) -> tuple[float, str]:
    """'70/100 brn' -> (70.0, 'brn'); '0 fnt' -> (0.0, 'fnt'); '' -> (100.0, '')."""
    parts = (text or "").split()
    if not parts:
        return 100.0, ""
    status = parts[1] if len(parts) > 1 else ""
    if parts[0] == "0" and (status == "fnt" or len(parts) == 2):
        return 0.0, "fnt"
    if "/" in parts[0]:
        cur, mx = parts[0].split("/", 1)
        try:
            return 100.0 * float(cur) / float(mx), status
        except (ValueError, ZeroDivisionError):
            return 100.0, status
    return 100.0, status


@dataclass
class _Mon:
    species: str
    hp_pct: float = 100.0
    status: str = ""
    fainted: bool = False
    boosts: dict = field(default_factory=dict)
    volatiles: set = field(default_factory=set)
    moves: list = field(default_factory=list)
    ability: str | None = None
    item: str | None = None
    item_lost: str | None = None

    def view(self, active: bool) -> dict:
        fainted = self.fainted
        return {"species": norm(self.species), "hpPct": round(self.hp_pct, 1), "fainted": fainted,
                "status": "" if fainted or self.status in ("", "fnt") else self.status, "active": active,
                "boosts": {k: v for k, v in self.boosts.items() if v} if active else {},
                "volatiles": sorted(v for v in self.volatiles if v in PUBLIC_VOLATILES) if active else [],
                "revealedMoves": sorted({norm(m) for m in self.moves}),
                "ability": norm(self.ability) if self.ability else None,
                "item": norm(self.item) if self.item else None,
                "lostItem": norm(self.item_lost) if self.item_lost else None}


@dataclass
class _Side:
    team_size: int | None = None
    mons: dict = field(default_factory=dict)          # species -> _Mon, in the order they were sent out
    active: str | None = None
    conditions: set = field(default_factory=set)

    def view(self) -> dict:
        return {"teamSize": self.team_size, "revealedCount": len(self.mons),
                "active": norm(self.active) if self.active else None,
                "team": [m.view(m.species == self.active) for m in self.mons.values()],
                "conditions": sorted(norm(c) for c in self.conditions)}


class _Battle:
    def __init__(self) -> None:
        self.sides = [_Side(), _Side()]
        self.weather = "none"
        self.turn = 0

    def snapshot(self) -> dict:
        return {"turn": self.turn, "weather": norm(self.weather) or "none", "sides": [s.view() for s in self.sides]}

    def _mon(self, side: int) -> _Mon | None:
        s = self.sides[side]
        return s.mons.get(s.active) if s.active else None

    def switch_in(self, side: int, species: str, hp_text: str) -> None:
        s = self.sides[side]
        out = s.mons.get(s.active) if s.active else None
        if out is not None:
            out.boosts = {}
            out.volatiles = set()
        hp, status = _hp(hp_text)
        mon = s.mons.get(species)
        if mon is None:
            mon = s.mons[species] = _Mon(species)
        mon.hp_pct, mon.status = hp, status
        mon.fainted = status == "fnt" or hp <= 0
        s.active = species


def _reveal_from_tag(b: _Battle, a: list[str]) -> None:
    """An item or ability Showdown names in a ``[from]`` tag of another line (``|-heal|p2a: X|89/100|[from] item:
    Leftovers``, ``|-immune|p1a: Y|[from] ability: Levitate``): its holder is the ``[of]`` Pokemon if there is one, else
    the line's first Pokemon. This is how most items and abilities are revealed; the engine's view marks them too."""
    for x in a:
        if not x.startswith(("[from] item: ", "[from] ability: ")):
            continue
        what, name = x[len("[from] "):].split(": ", 1)
        holder = next((y[len("[of] "):] for y in a if y.startswith("[of] ")), a[0] if a else "")
        side = _side(holder)
        mon = b._mon(side) if side is not None else None
        if mon is not None:
            setattr(mon, "item" if what == "item" else "ability", name)


def walk(log: str, with_states: bool = True) -> dict:
    """Walk one protocol log: the decisions of its turns (each with the public state before it, if ``with_states``),
    the leads, and the game's metadata. This is the single source for both the parser and the state pass.

    A decision is one side's choice in a turn: its move; a voluntary switch (a switch when the side did not move in the
    turn); or a forced switch (a replacement after a faint of that side). A drag (Roar, Whirlwind) changes the field but
    is not a choice of the dragged side, so it is not a decision. Every switch event is its own decision, so a voluntary
    switch and a later forced replacement in the same turn are both kept. Raises ValueError for logs with no turns or no
    decisions."""
    b = _Battle()
    players: list[str | None] = [None, None]
    team: list[list[str]] = [[], []]
    fmt = None
    gen = None
    winner = None
    decisions: list[dict] = []
    leads: list[dict] = []
    seg_snapshot: dict | None = None
    seg_active: list[str | None] = [None, None]
    seg_moved = [False, False]
    faint = [False, False]

    def start_segment() -> None:
        nonlocal seg_snapshot, seg_active, seg_moved, faint
        seg_snapshot = b.snapshot() if with_states else None
        seg_active = [b.sides[0].active, b.sides[1].active]
        seg_moved = [False, False]
        faint = [False, False]

    def add(side: int, kind: str, action: str, active, foe, state) -> None:
        d = {"turn": b.turn, "side": side, "kind": kind, "action": action, "active": active, "foe": foe}
        if with_states:
            d["state"] = state
        decisions.append(d)

    start_segment()
    for raw in log.split("\n"):
        if not raw.startswith("|"):
            continue
        parts = raw.split("|")
        tag = parts[1] if len(parts) > 1 else ""
        a = parts[2:]
        if tag not in ("-ability", "-item", "-enditem"):
            _reveal_from_tag(b, a)
        if tag == "player" and len(a) >= 2:
            side = {"p1": 0, "p2": 1}.get(a[0])
            if side is not None and a[1] and not players[side]:
                players[side] = a[1]              # a later empty '|player|p2|' line must not erase the name
        elif tag == "gen" and a and a[0].isdigit():
            gen = int(a[0])
        elif tag == "tier" and a:
            fmt = a[0]
        elif tag == "poke" and len(a) >= 2:
            side = {"p1": 0, "p2": 1}.get(a[0])
            if side is not None:
                team[side].append(_species(a[1]))
        elif tag == "teamsize" and len(a) >= 2 and a[1].isdigit():
            side = {"p1": 0, "p2": 1}.get(a[0])
            if side is not None:
                b.sides[side].team_size = int(a[1])
        elif tag == "turn" and a:
            b.turn = int(a[0])
            start_segment()
        elif tag == "switch" and len(a) >= 2:
            side = _side(a[0])
            if side is None:
                continue
            species = _species(a[1])
            out = b.sides[side].active                    # the Pokemon leaving the field
            if b.turn > 0 and (faint[side] or not seg_moved[side]):
                kind = "forced_switch" if faint[side] else "switch"
                add(side, kind, species, out, b.sides[1 - side].active,
                    b.snapshot() if with_states else None)
            elif b.turn == 0:
                leads.append({"side": side, "species": species})
            b.switch_in(side, species, a[2] if len(a) > 2 else "")
        elif tag == "drag" and len(a) >= 2:
            side = _side(a[0])
            if side is not None:
                b.switch_in(side, _species(a[1]), a[2] if len(a) > 2 else "")   # the field changes; no decision
        elif tag == "move" and len(a) >= 2:
            side = _side(a[0])
            if side is None:
                continue
            if b.turn > 0 and not seg_moved[side]:
                add(side, "move", a[1], seg_active[side], seg_active[1 - side], seg_snapshot)
                seg_moved[side] = True
            mon = b._mon(side)
            if mon is not None and a[1] not in mon.moves:
                mon.moves.append(a[1])
        elif tag == "faint" and a:
            side = _side(a[0])
            if side is not None:
                faint[side] = True
                mon = b._mon(side)
                if mon is not None:
                    mon.hp_pct, mon.fainted = 0.0, True
        elif tag in ("-damage", "-heal") and len(a) >= 2:
            side = _side(a[0])
            mon = b._mon(side) if side is not None else None
            if mon is not None:
                hp, _ = _hp(a[1])
                mon.hp_pct = hp
                if hp <= 0:
                    mon.fainted = True
        elif tag == "-status" and len(a) >= 2:
            mon = b._mon(_side(a[0])) if _side(a[0]) is not None else None
            if mon is not None:
                mon.status = a[1]
        elif tag == "-curestatus" and len(a) >= 2:
            mon = b._mon(_side(a[0])) if _side(a[0]) is not None else None
            if mon is not None:
                mon.status = ""
        elif tag in ("-boost", "-unboost") and len(a) >= 3:
            mon = b._mon(_side(a[0])) if _side(a[0]) is not None else None
            if mon is not None and a[1] in BOOST_STATS:
                delta = int(a[2]) if a[2].lstrip("-").isdigit() else 0
                mon.boosts[a[1]] = max(-6, min(6, mon.boosts.get(a[1], 0) + (delta if tag == "-boost" else -delta)))
        elif tag == "-clearallboost":
            for s_ in b.sides:
                for mon in s_.mons.values():
                    mon.boosts = {}
        elif tag in ("-start", "-end") and len(a) >= 2:
            mon = b._mon(_side(a[0])) if _side(a[0]) is not None else None
            if mon is not None:
                name = re.sub(r"[^a-z]", "", a[1].lower().replace("move: ", ""))
                if name.startswith("perish"):
                    name = "perishsong"               # Showdown counts down perish3..perish0; the engine's volatile
                (mon.volatiles.add if tag == "-start" else mon.volatiles.discard)(name)
        elif tag in ("-sidestart", "-sideend") and len(a) >= 2:
            side = _side(a[0])
            if side is not None:
                cond = a[1].replace("move: ", "").strip().lower()
                (b.sides[side].conditions.add if tag == "-sidestart" else b.sides[side].conditions.discard)(cond)
        elif tag == "-weather" and a:
            b.weather = a[0]
        elif tag == "-ability" and len(a) >= 2:
            mon = b._mon(_side(a[0])) if _side(a[0]) is not None else None
            if mon is not None:
                mon.ability = a[1]
        elif tag == "-item" and len(a) >= 2:
            mon = b._mon(_side(a[0])) if _side(a[0]) is not None else None
            if mon is not None:
                mon.item = a[1]
        elif tag == "-enditem" and len(a) >= 2:
            mon = b._mon(_side(a[0])) if _side(a[0]) is not None else None
            if mon is not None:
                mon.item_lost, mon.item = a[1], None
        elif tag == "win" and a:
            winner = 0 if players[0] == a[0] else 1 if players[1] == a[0] else None
        elif tag == "tie":
            winner = "tie"

    if b.turn == 0 or not decisions:
        raise ValueError("no turns or decisions in the log")
    if gen is None:
        m = re.match(r"^\[Gen (\d)\]", fmt or "")
        gen = int(m.group(1)) if m else None
    return {"gen": gen, "format": fmt, "players": players, "winner": winner, "turns": b.turn, "team": team,
            "leads": leads, "decisions": decisions}


def replay_states(log: str) -> list[dict]:
    """The decisions of a log, each with the public state before it (see :func:`walk`)."""
    return walk(log, with_states=True)["decisions"]
