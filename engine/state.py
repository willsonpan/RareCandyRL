"""Mutable battle state: sets, Pokemon, sides, field.

The whole state is plain Python objects with no back-references to the
:class:`~engine.battle.Battle` except ``Side.battle``/``Pokemon.side`` links,
so ``copy.deepcopy(battle)`` yields an independent, fully cloned battle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .dex import BOOSTABLE, STATS, Dex, Species
from .stats import apply_stage, calc_hp, calc_stat, calc_stat_dv

if TYPE_CHECKING:
    from .battle import Battle

DEFAULT_IVS = {s: 31 for s in STATS}
DEFAULT_EVS = {s: 0 for s in STATS}


@dataclass
class PokemonSet:
    """Team-builder description of one Pokemon (what a player brings)."""

    species: str
    moves: list[str]
    ability: str = ""                  # "" for generations without abilities
    item: str | None = None
    nature: str = "hardy"
    evs: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_EVS))
    ivs: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_IVS))
    level: int = 100
    gender: str | None = None          # "M", "F" or None (genderless / unspecified)
    nickname: str | None = None
    happiness: int = 255

    def to_dict(self) -> dict:
        return {
            "species": self.species, "moves": list(self.moves), "ability": self.ability, "item": self.item,
            "nature": self.nature, "evs": dict(self.evs), "ivs": dict(self.ivs), "level": self.level,
            "gender": self.gender, "nickname": self.nickname, "happiness": self.happiness,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PokemonSet":
        return cls(
            species=d["species"], moves=list(d["moves"]), ability=d.get("ability") or "", item=d.get("item"),
            nature=d.get("nature", "hardy"), evs={**DEFAULT_EVS, **d.get("evs", {})},
            ivs={**DEFAULT_IVS, **d.get("ivs", {})}, level=d.get("level", 100), gender=d.get("gender"),
            nickname=d.get("nickname"), happiness=d.get("happiness", 255),
        )


@dataclass
class MoveSlot:
    id: str
    pp: int
    maxpp: int


class Pokemon:
    """One Pokemon during a battle."""

    def __init__(self, pset: PokemonSet, dex: Dex, side: "Side", position: int, rules=None):
        from .hidden_power import hidden_power, normalize_set
        from .rules import Rules  # local import to avoid a cycle
        rules = rules if rules is not None else Rules()
        # battle with Showdown's normalised copy of the set (clamped IVs / EVs / happiness, standard Hidden Power
        # IVs); the caller's PokemonSet is left untouched
        pset = PokemonSet.from_dict(pset.to_dict())
        normalize_set(pset, dex, rules)
        self.set = pset
        self.dex = dex
        self.side = side
        self.position = position                  # index in the team
        self.rules = rules if rules is not None else Rules()
        self.species: Species = dex.species[pset.species]
        self.name = pset.nickname or self.species.name
        self.level = self.rules["level"]
        self.types: list[str] = list(self.species.types)
        nature = dex.natures[pset.nature]
        self.stats: dict[str, int] = {}
        for s in STATS:
            base = self.species.base_stats[s]
            iv, ev = pset.ivs.get(s, 31), pset.evs.get(s, 0)
            if self.rules["stat_formula"] == "dv_statexp":
                self.stats[s] = calc_stat_dv(base, iv // 2, self.level, hp=(s == "hp"))
            else:
                self.stats[s] = calc_hp(base, iv, ev, self.level) if s == "hp" else calc_stat(base, iv, ev, self.level, nature.multiplier(s))
        if self.rules["special_stat"] == "single":
            self.stats["spd"] = self.stats["spa"]     # gen 1: one Special stat
        self.maxhp = self.stats["hp"]
        self.mod_stats: dict[str, int] = {k: self.stats[k] for k in ("atk", "def", "spa", "spd", "spe")}   # gen 1
        self.hp = self.maxhp
        self.gender = pset.gender
        self.happiness = pset.happiness           # 0-255 (normalize_set)
        # Hidden Power's type and power come from the IVs (DVs under the gen 1-2 stat formula)
        self.hp_type, self.hp_power = hidden_power(pset.ivs, self.rules["stat_formula"] == "dv_statexp")
        if dex.typechart and self.hp_type not in dex.typechart:
            self.hp_type = "Normal"               # a chart without the type (gen 1: no Dark / Steel): typeless-like
        if self.rules["hidden_power_power"] == "fixed60":
            self.hp_power = 60                    # gen 6+: Hidden Power is always 60 (the type still comes from the IVs)

        self.base_ability = (pset.ability or "") if self.rules["abilities"] and self.species.abilities else ""
        self.ability = self.base_ability
        self.item: str | None = pset.item if self.rules["held_items"] else None
        self.status_penalty = True                # gen 1 stat-recalculation glitch bookkeeping
        self.item_consumed: str | None = None     # berry eaten / item knocked off (for record)
        self.item_knocked_off = False             # gen 3-4: a knocked-off Pokemon loses any later item on switch-in
        self.stale_item: str | None = None        # an item it lost silently (that switch-in): what the opponent still sees
        self.moves: list[MoveSlot] = []
        for mid in pset.moves:
            mv = dex.move(mid)
            pp = mv.pp if mv.id == "struggle" else (mv.pp * 8) // 5  # max PP-ups, as on the ladder
            if mv.pp == 40 and mv.id != "struggle" and self.rules["stat_formula"] == "dv_statexp":
                pp -= 3   # gen 1-2 store PP in 6 bits: a 40 PP move tops out at 61 (Showdown calculatePP)
            self.moves.append(MoveSlot(id=mid, pp=pp, maxpp=pp))

        self.status: str | None = None            # brn/par/psn/tox/slp/frz
        self.status_state: dict[str, Any] = {}    # e.g. {"time": 3} for slp, {"stage": 1} for tox
        self.boosts: dict[str, int] = {b: 0 for b in BOOSTABLE}
        self.volatiles: dict[str, dict[str, Any]] = {}

        self.fainted = False
        self.is_active = False
        self.active_move_actions = 0              # move actions taken since switching in (Fake Out)
        self.active_turns = 0
        self.last_move: str | None = None         # last move *selected/used* (Torment, Encore, Choice)
        self.last_move_succeeded = False
        self.moved_this_turn = False
        self.hurt_this_turn = False               # took direct move damage this turn (Focus Punch)
        self.damage_taken_this_turn: list[dict] = []   # {"source", "damage", "category", "base_id", "type", "move"} (Counter)
        self.last_attacked_by: dict | None = None
        self.truant_turn = False
        self.stall_counter = 0                    # consecutive Protect/Endure uses
        self.stalled_last_turn = False
        # public information (what the opponent has seen) -- used by interfaces / observation encoders
        self.revealed = False                   # sent out at least once
        self.reveal_rank: int | None = None     # 0 for the lead, 1 for the next one sent out, ... (send-out order)
        self.revealed_moves: set[str] = set()
        self.revealed_ability = False           # switch-in ability (or Trace) announced itself
        self.revealed_item = False              # item named in the log (Leftovers, berry, Knock Off, ...)

    # ------------------------------------------------------------------ helpers
    @property
    def battle(self) -> "Battle":
        return self.side.battle

    @property
    def foe(self) -> "Pokemon | None":
        return self.side.foe.active

    def __repr__(self) -> str:
        return f"<{self.name} ({self.side.name}) {self.hp}/{self.maxhp}{' FNT' if self.fainted else ''}>"

    def has_type(self, t: str) -> bool:
        return t in self.types

    def has_ability(self, *ids: str) -> bool:
        return self.ability in ids

    def has_item(self, *ids: str) -> bool:
        return self.item is not None and self.item in ids

    def has_move(self, move_id: str) -> bool:
        return any(m.id == move_id for m in self.moves)

    def shares_move(self, move_id: str) -> bool:
        """Knows *move_id* as Showdown compares moves: every typed Hidden Power is the one move ``hiddenpower``
        (Imprison: differential gen3ou case 1501339)."""
        base = self.dex.move(move_id).base_id
        return any(self.dex.move(m.id).base_id == base for m in self.moves)

    def get_move_slot(self, move_id: str) -> MoveSlot | None:
        return next((m for m in self.moves if m.id == move_id), None)

    def hp_fraction(self) -> float:
        return self.hp / self.maxhp

    def is_grounded(self) -> bool:
        return not self.has_type("Flying") and not self.has_ability("levitate")

    def stage_stat(self, stat: str, ignore_negative: bool = False, ignore_positive: bool = False) -> int:
        """Stat with stage multiplier applied (no ability/item/status modifiers)."""
        stage = self.boosts[stat]
        if ignore_negative and stage < 0:
            stage = 0
        if ignore_positive and stage > 0:
            stage = 0
        return apply_stage(self.stats[stat], stage)

    def clear_volatiles(self) -> None:
        self.volatiles = {}

    def reset_on_switch_out(self) -> None:
        self.ability = self.base_ability          # Trace (and any other ability change) ends on switching out
        self.boosts = {b: 0 for b in BOOSTABLE}
        self.volatiles = {}
        self.is_active = False
        self.active_move_actions = 0
        self.active_turns = 0
        self.last_move = None
        self.moved_this_turn = False
        self.hurt_this_turn = False
        self.damage_taken_this_turn = []
        self.last_attacked_by = None
        self.stall_counter = 0
        self.stalled_last_turn = False
        # Toxic's counter is reset when the Pokemon next enters (Showdown tox.onSwitchIn, part of its entry effects:
        # conditions.py _tox_switch_in); gen 1-2 turn it into regular poison on entry instead (Battle._place)
        self.status_penalty = True


class Side:
    def __init__(self, battle: "Battle", index: int, name: str):
        self.battle = battle
        self.index = index
        self.name = name
        self.team: list[Pokemon] = []
        # Showdown's ``side.pokemon``: team order with the active Pokemon swapped to the front on every switch
        # (Beat Up hits in this order).  Filled by Battle._place.
        self.slot_order: list[Pokemon] = []
        self.active: Pokemon | None = None
        self.conditions: dict[str, dict[str, Any]] = {}       # spikes, lightscreen, reflect
        self.slot_conditions: dict[str, dict[str, Any]] = {}  # wish
        self.pending_action = None                             # action chosen for the current turn
        self.bag: dict[str, int] = {}                          # remaining consumable items (bag_items rule)
        # gen 1 Counter bookkeeping (Showdown side.lastEnemyMove / lastEnemySelectedMove / lastSelectedMoveSlot)
        self.last_used_move: str | None = None
        self.last_selected_move = "nomove"
        self.last_enemy_selected = "nomove"
        self.last_selected_slot = 0

    @property
    def foe(self) -> "Side":
        return self.battle.sides[1 - self.index]

    def alive(self) -> list[Pokemon]:
        return [p for p in self.team if not p.fainted]

    def switch_candidates(self) -> list[Pokemon]:
        return [p for p in self.team if not p.fainted and p is not self.active]

    def has_alive(self) -> bool:
        return any(not p.fainted for p in self.team)

    def __repr__(self) -> str:
        return f"<Side {self.name}>"


class Field:
    def __init__(self):
        self.weather: str | None = None         # raindance / sunnyday / sandstorm / hail
        self.weather_turns: int | None = None   # None == indefinite (ability weather)
        self.weather_source: str | None = None
