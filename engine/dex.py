"""Static game data (species, moves, abilities, items, type chart, natures).

Everything is read from the JSON files under ``data/`` produced by
``scripts/build_data.py``.  Objects are immutable and shared by all battles.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
BOOSTABLE = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
TYPES = ("Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground",
         "Flying", "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel")
# Gen 1-3: damage category is decided by the move's type.
PHYSICAL_TYPES = frozenset({"Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel"})


@dataclass(frozen=True)
class Species:
    id: str
    name: str
    num: int
    types: tuple[str, ...]
    base_stats: dict[str, int]
    abilities: tuple[str, ...]
    weightkg: float
    gender_ratio: dict[str, float]          # {"M": .., "F": ..} or {} for genderless
    learnset_pool: frozenset[str]
    can_sketch: bool
    tier: str | None
    usage: dict[str, Any] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Move:
    id: str
    name: str
    type: str
    category: str                      # gen 3 category (by type)
    base_power: int
    accuracy: int | bool               # True == never misses
    pp: int
    priority: int
    target: str
    flags: frozenset[str]
    base_id: str                       # "hiddenpower" for typed Hidden Power variants, else id
    secondary: dict | None = None
    secondaries: tuple[dict, ...] | None = None
    boosts: dict[str, int] | None = None
    status: str | None = None
    volatile_status: str | None = None
    self_effect: dict | None = None    # Showdown `self`
    drain: tuple[int, int] | None = None
    recoil: tuple[int, int] | None = None
    multihit: int | tuple[int, int] | None = None
    crit_ratio: int = 1
    heal: tuple[int, int] | None = None
    weather: str | None = None
    side_condition: str | None = None
    slot_condition: str | None = None
    self_switch: str | bool | None = None
    force_switch: bool = False
    selfdestruct: str | None = None
    ohko: bool = False
    damage: int | str | None = None    # fixed damage or "level"
    ignore_immunity: bool | None = None
    stalling_move: bool = False
    sleep_usable: bool = False
    non_ghost_target: str | None = None
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    def has_flag(self, flag: str) -> bool:
        return flag in self.flags


@dataclass(frozen=True)
class Ability:
    id: str
    name: str
    num: int


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    is_berry: bool
    is_choice: bool


@dataclass(frozen=True)
class Nature:
    id: str
    plus: str | None
    minus: str | None

    def multiplier(self, stat: str) -> float:
        if stat == self.plus:
            return 1.1
        if stat == self.minus:
            return 0.9
        return 1.0


def _load_dir(path: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(path.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[d["id"]] = d
    return out


def _tuple2(v) -> tuple[int, int] | None:
    return (int(v[0]), int(v[1])) if v else None


class Dex:
    """All static data for the format.  Use :meth:`Dex.load`."""

    _instance: "Dex | None" = None

    def __init__(self, species: dict[str, Species], moves: dict[str, Move], abilities: dict[str, Ability],
                 items: dict[str, Item], typechart: dict[str, dict[str, int]], natures: dict[str, Nature],
                 format_rules: dict, pools: dict):
        self.species = species
        self.moves = moves
        self.abilities = abilities
        self.items = items
        self.typechart = typechart          # defender type -> {attacking type or status: code}
        self.natures = natures
        self.format_rules = format_rules
        self.pools = pools

    # ----------------------------------------------------------------- loading
    @classmethod
    def load(cls, data_dir: Path | str = DATA_DIR) -> "Dex":
        data_dir = Path(data_dir)
        if cls._instance is not None and cls._instance._dir == data_dir:  # type: ignore[attr-defined]
            return cls._instance

        species = {}
        for sid, d in _load_dir(data_dir / "pokemon").items():
            species[sid] = Species(
                id=sid, name=d["name"], num=d["num"], types=tuple(d["types"]),
                base_stats=dict(d["baseStats"]), abilities=tuple(d["abilities"]),
                weightkg=float(d.get("weightkg") or 0),
                gender_ratio=({} if d.get("gender") == "N" else
                              {"M": 1.0, "F": 0.0} if d.get("gender") == "M" else
                              {"M": 0.0, "F": 1.0} if d.get("gender") == "F" else
                              dict(d.get("genderRatio", {"M": 0.5, "F": 0.5}))),
                learnset_pool=frozenset(d.get("learnsetPool", [])),
                can_sketch=bool(d.get("canSketch")), tier=d.get("tierGen3"),
                usage=d.get("usageGen3OU"),
            )

        moves = {}
        for mid, d in _load_dir(data_dir / "move").items():
            sec = d.get("secondary")
            secs = d.get("secondaries")
            moves[mid] = Move(
                id=mid, name=d["name"], type=d["type"], category=d["category"],
                base_power=int(d.get("basePower") or 0), accuracy=d.get("accuracy", True),
                pp=int(d["pp"]), priority=int(d.get("priority") or 0), target=d["target"],
                flags=frozenset(d.get("flags", {}).keys()),
                base_id="hiddenpower" if d.get("placeholderFor") == "Hidden Power" else mid,
                secondary=sec, secondaries=tuple(secs) if secs else None,
                boosts=d.get("boosts"), status=d.get("status"), volatile_status=d.get("volatileStatus"),
                self_effect=d.get("self"), drain=_tuple2(d.get("drain")), recoil=_tuple2(d.get("recoil")),
                multihit=(tuple(d["multihit"]) if isinstance(d.get("multihit"), list) else d.get("multihit")),
                crit_ratio=int(d.get("critRatio", 1)), heal=_tuple2(d.get("heal")),
                weather=(d["weather"].lower() if d.get("weather") else None),
                side_condition=d.get("sideCondition"),
                slot_condition=(d["slotCondition"].lower() if d.get("slotCondition") else None),
                self_switch=d.get("selfSwitch"), force_switch=bool(d.get("forceSwitch")),
                selfdestruct=d.get("selfdestruct"), ohko=bool(d.get("ohko")), damage=d.get("damage"),
                ignore_immunity=d.get("ignoreImmunity"), stalling_move=bool(d.get("stallingMove")),
                sleep_usable=bool(d.get("sleepUsable")), non_ghost_target=d.get("nonGhostTarget"),
                raw=d,
            )

        abilities = {aid: Ability(id=aid, name=d["name"], num=d["num"]) for aid, d in _load_dir(data_dir / "ability").items()}
        items = {iid: Item(id=iid, name=d["name"], is_berry=bool(d.get("isBerry")), is_choice=bool(d.get("isChoice")))
                 for iid, d in _load_dir(data_dir / "item").items()}

        tc_raw = json.loads((data_dir / "typechart.json").read_text(encoding="utf-8"))["types"]
        typechart = {t: dict(v["damageTaken"]) for t, v in tc_raw.items()}

        natures = {}
        for nid, d in json.loads((data_dir / "natures.json").read_text(encoding="utf-8")).items():
            plus = next((s for s in STATS[1:] if d.get(s, 1) > 1), None)
            minus = next((s for s in STATS[1:] if d.get(s, 1) < 1), None)
            natures[nid] = Nature(id=nid, plus=plus, minus=minus)

        fmt = json.loads((data_dir / "format_gen3ou.json").read_text(encoding="utf-8"))
        pools = json.loads((data_dir / "pools.json").read_text(encoding="utf-8"))

        inst = cls(species, moves, abilities, items, typechart, natures, fmt, pools)
        inst._dir = data_dir  # type: ignore[attr-defined]
        cls._instance = inst
        return inst

    # ----------------------------------------------------------------- lookups
    def move(self, move_id: str) -> Move:
        return self.moves[move_id]

    def type_code(self, attacking: str, defending: str) -> int:
        """0 neutral, 1 weak (x2), 2 resist (x0.5), 3 immune."""
        return self.typechart[defending].get(attacking, 0)

    def effectiveness(self, attacking_type: str, target_types) -> int:
        """Net stage: +1 per weakness, -1 per resistance (immunity handled separately)."""
        if attacking_type == "???":
            return 0
        total = 0
        for t in target_types:
            code = self.type_code(attacking_type, t)
            if code == 1:
                total += 1
            elif code == 2:
                total -= 1
        return total

    def type_immune(self, attacking_type: str, target_types) -> bool:
        if attacking_type == "???":
            return False
        return any(self.type_code(attacking_type, t) == 3 for t in target_types)

    def status_immune_by_type(self, status: str, target_types) -> bool:
        """Type chart also encodes status/weather immunities (psn, tox, brn, frz, sandstorm...)."""
        return any(self.typechart[t].get(status, 0) == 3 for t in target_types)
