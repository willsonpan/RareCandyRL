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
    split_category: str = ""           # per-move category of gen 4+ (data "categoryModern"); "" = same as `category`

    def has_flag(self, flag: str) -> bool:
        return flag in self.flags


def move_category(move, rules=None) -> str:
    """Physical / Special / Status of *move* (a :class:`Move` or a battle ``ActiveMove``) under *rules*.

    ``category_rule = by_type`` (and no rules): the move's own ``category`` (gen 1-3: decided by the move's type; an
    ActiveMove keeps whatever its hooks set).  ``by_move``: the gen 4+ per-move category, Hidden Power always Special.
    """
    cat = move.category
    if rules is None or cat == "Status" or rules.get("category_rule", "by_type") != "by_move":
        return cat
    if move.base_id == "hiddenpower":
        return "Special"
    return getattr(getattr(move, "data", move), "split_category", "") or cat


_MOVE_PATCH: dict[str, dict] | None = None


def move_patch() -> dict[str, dict]:
    """The modern base power / accuracy patch table (data/raw/move_patch_modern.json, see scripts/build_move_patch.py)."""
    global _MOVE_PATCH
    if _MOVE_PATCH is None:
        path = DATA_DIR / "raw" / "move_patch_modern.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing (rule move_numbers=modern): run scripts/build_move_patch.py")
        _MOVE_PATCH = json.loads(path.read_text(encoding="utf-8"))
    return _MOVE_PATCH


def move_numbers(move, rules=None) -> tuple[int, int | bool]:
    """(base power, accuracy) of *move* under *rules*: the stored numbers, or the modern patch (``move_numbers=modern``).

    Knock Off's base power under ``knock_off_rule=modern`` is 65 (the x1.5 for a held item is applied by the damage
    code, not here); Hidden Power's power is not touched (it comes from the user: ``hidden_power_power``).
    """
    bp, acc = move.base_power, move.accuracy
    if rules is None:
        return bp, acc
    if rules.get("move_numbers", "gen3") == "modern" and move.base_id != "hiddenpower":
        patch = move_patch().get(move.id)
        if patch:
            bp = patch.get("basePower", bp)
            acc = patch.get("accuracy", acc)
    if rules.get("knock_off_rule", "gen3") == "modern" and move.id == "knockoff":
        bp = 65
    return bp, acc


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


DEFAULT_CHART = {1: "gen1", 2: "gen2_5", 3: "gen2_5"}


class Dex:
    """All static data for one generation's pool under one type chart.  Use :meth:`Dex.load(gen, chart)`.

    When the chart lacks a type the pool uses, species and moves are retyped to their historical
    typing for that chart's era where one exists, otherwise they lose the missing type; anything
    left without a type is dropped.  ``modifications`` records what changed.
    """

    _cache: dict[tuple[str, int, str], "Dex"] = {}

    def __init__(self, gen: int, chart: str, species: dict[str, Species], moves: dict[str, Move], abilities: dict[str, Ability],
                 items: dict[str, Item], typechart: dict[str, dict[str, int]], natures: dict[str, Nature],
                 format_rules: dict, pools: dict, modifications: dict):
        self.gen = gen
        self.chart = chart
        self.species = species
        self.moves = moves
        self.abilities = abilities
        self.items = items
        self.typechart = typechart          # defender type -> {attacking type or status: code}
        self.natures = natures
        self.format_rules = format_rules
        self.pools = pools
        self.modifications = modifications  # {"removedSpecies", "retypedSpecies", "removedMoves", "retypedMoves"}

    @property
    def type_names(self) -> tuple[str, ...]:
        return tuple(self.typechart)

    # ----------------------------------------------------------------- loading
    @classmethod
    def load(cls, gen: int = 3, chart: str | None = None, data_dir: Path | str = DATA_DIR) -> "Dex":
        data_dir = Path(data_dir)
        gen = int(gen)
        chart = chart or DEFAULT_CHART.get(gen, "gen2_5")
        key = (str(data_dir), gen, chart)
        if key in cls._cache:
            return cls._cache[key]
        gen_dir = data_dir / f"gen{gen}"
        if not gen_dir.exists():
            raise FileNotFoundError(f"no data for generation {gen} at {gen_dir}; run scripts/build_data.py")
        chart_path = data_dir / "typecharts" / f"{chart}.json"
        if not chart_path.exists():
            raise FileNotFoundError(f"no type chart {chart!r} at {chart_path}")
        tc_raw = json.loads(chart_path.read_text(encoding="utf-8"))
        typechart = {t: dict(v["damageTaken"]) for t, v in tc_raw["types"].items()}
        names = set(tc_raw["typeNames"])
        mods: dict[str, Any] = {"removedSpecies": [], "retypedSpecies": {}, "removedMoves": [], "retypedMoves": {}}

        moves = {}
        for mid, d in _load_dir(gen_dir / "move").items():
            mtype = d["type"]
            if mtype != "???" and mtype not in names:
                hist = (d.get("typeByChart") or {}).get(chart)
                if hist and hist in names:
                    mtype = hist
                else:
                    mods["removedMoves"].append(mid)
                    continue
            else:
                hist = (d.get("typeByChart") or {}).get(chart)
                if hist and hist in names and hist != mtype:
                    mtype = hist          # e.g. Bite is Normal under the gen 1 chart, Dark under gen 2+
            category = d["category"]
            if mtype != d["type"]:
                mods["retypedMoves"][mid] = mtype
                if category != "Status":
                    category = "Physical" if mtype in PHYSICAL_TYPES else "Special"
            sec = d.get("secondary")
            secs = d.get("secondaries")
            moves[mid] = Move(
                id=mid, name=d["name"], type=mtype, category=category,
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
                raw=d, split_category=d.get("categoryModern") or category,
            )

        species = {}
        for sid, d in _load_dir(gen_dir / "pokemon").items():
            base = list(d["types"])
            hist = (d.get("typesByChart") or {}).get(chart)
            if hist and all(t in names for t in hist):
                types = list(hist)                       # historical typing for this chart's era
            else:
                types = [t for t in base if t in names]  # no history: drop the missing type(s)
            if not types:
                mods["removedSpecies"].append(sid)
                continue
            if types != base:
                mods["retypedSpecies"][sid] = types
            species[sid] = Species(
                id=sid, name=d["name"], num=d["num"], types=tuple(types),
                base_stats=dict(d["baseStats"]), abilities=tuple(d["abilities"]),
                weightkg=float(d.get("weightkg") or 0),
                gender_ratio=({} if d.get("gender") == "N" else
                              {"M": 1.0, "F": 0.0} if d.get("gender") == "M" else
                              {"M": 0.0, "F": 1.0} if d.get("gender") == "F" else
                              dict(d.get("genderRatio", {"M": 0.5, "F": 0.5}))),
                learnset_pool=frozenset(m for m in d.get("learnsetPool", []) if m in moves),
                can_sketch=bool(d.get("canSketch")), tier=d.get("tier"),
                usage=d.get("usage"),
            )

        ability_dir, item_dir = gen_dir / "ability", gen_dir / "item"
        abilities = {aid: Ability(id=aid, name=d["name"], num=d["num"]) for aid, d in _load_dir(ability_dir).items()} if ability_dir.exists() else {}
        items = {iid: Item(id=iid, name=d["name"], is_berry=bool(d.get("isBerry")), is_choice=bool(d.get("isChoice")))
                 for iid, d in _load_dir(item_dir).items()} if item_dir.exists() else {}

        natures = {}
        for nid, d in json.loads((data_dir / "natures.json").read_text(encoding="utf-8")).items():
            plus = next((s for s in STATS[1:] if d.get(s, 1) > 1), None)
            minus = next((s for s in STATS[1:] if d.get(s, 1) < 1), None)
            natures[nid] = Nature(id=nid, plus=plus, minus=minus)

        fmt = json.loads((gen_dir / "format.json").read_text(encoding="utf-8"))
        pools = json.loads((gen_dir / "pools.json").read_text(encoding="utf-8"))

        for k in ("removedSpecies", "removedMoves"):
            mods[k].sort()
        inst = cls(gen, chart, species, moves, abilities, items, typechart, natures, fmt, pools, mods)
        cls._cache[key] = inst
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
