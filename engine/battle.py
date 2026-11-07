"""Gen 3 singles battle: turn order, move execution, damage, statuses, switching.

Mechanics follow Pokemon Showdown's gen 3 mod (``data/raw/showdown/data/mods/gen3``).
The battle is a state machine driven by :meth:`Battle.request` / :meth:`Battle.step`:

    phase "move"            both sides choose a move or switch          -> a full turn runs
    phase "switch"          one/both sides must replace a fainted Pokemon
    phase "midturn_switch"  a Baton Pass user must pick its replacement  -> the turn resumes
    phase "ended"
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

from .actions import Action, Request
from .bag import BAG_ITEMS, bag_targets, use_bag_item
from .dex import Dex, Move, move_category, move_numbers
from .effects import ABILITIES, CONDITIONS, ITEMS, MOVES, SIDE_CONDITIONS, WEATHERS
from .effects.conditions import SLOT_CONDITIONS, STATUSES


def move_hooks(move) -> dict:
    """Effect hooks of a move; typed Hidden Power variants share the ``hiddenpower`` hooks."""
    return MOVES.get(move.id) or MOVES.get(getattr(move, "base_id", move.id), {})
from .residual import AFTER_MOVE_STATUSES, AFTER_MOVE_VOLATILES, run_residual
from .rng import BattleRNG, speed_sort
from .rules import Rules
from .state import Field, Pokemon, PokemonSet, Side
from .stats import ACC_TABLE, apply_modifier, chain_modifiers, modifier_4096, modify
import random

from .state import MoveSlot

# What Battle.clone's fast path copies by hand: atomic values are shared, these classes are copied attribute by
# attribute. The Dex / Rules are shared through the memo; anything else goes to copy.deepcopy with the same memo.
_ATOMIC = frozenset({int, float, str, bool, type(None), bytes})
_PLAIN = frozenset({Pokemon, Side, Field, BattleRNG})
CRIT_CHANCE = (0, 16, 8, 4, 3, 2)      # 1/x by crit stage (gen 3)
OLD_STAGE_NEG = (100, 66, 50, 40, 33, 28, 25)          # gen 1-2 negative stat stages (x/100); positive = (2+n)/2
GEN2_ACC_POS = (1, 1.33, 1.66, 2, 2.33, 2.66, 3)        # Showdown gen 2 tryMoveHit boost tables
GEN2_ACC_NEG = (1, 0.75, 0.6, 0.5, 0.43, 0.36, 0.33)
PRESENT_TYPE_INDEX = {"Normal": 0, "Fighting": 1, "Flying": 2, "Poison": 3, "Ground": 4, "Rock": 5, "Bug": 7, "Ghost": 8,
                      "Steel": 9, "Fire": 20, "Water": 21, "Grass": 22, "Electric": 23, "Psychic": 24, "Ice": 25,
                      "Dragon": 26, "Dark": 27}
# gen 2 type-boosting items (Showdown gen 2 items.ts onModifyDamage); Dragon Fang does nothing in gen 2
GEN2_TYPE_ITEMS = {"blackbelt": "Fighting", "blackglasses": "Dark", "charcoal": "Fire", "dragonscale": "Dragon",
                   "hardstone": "Rock", "magnet": "Electric", "metalcoat": "Steel", "miracleseed": "Grass",
                   "mysticwater": "Water", "nevermeltice": "Ice", "pinkbow": "Normal", "polkadotbow": "Normal",
                   "poisonbarb": "Poison", "sharpbeak": "Flying", "silverpowder": "Bug", "softsand": "Ground",
                   "spelltag": "Ghost", "twistedspoon": "Psychic"}
SUB_BLOCKED_GEN2 = {"leechseed", "lockon", "mindreader", "nightmare", "painsplit", "sketch"}
SUB_BLOCKED_GEN1 = {"lockon", "meanlook", "mindreader", "nightmare"}
# moves that keep battle.lastDamage in gen 1 (Showdown gen 1 scripts SKIP_LASTDAMAGE)
GEN1_SKIP_LASTDAMAGE = frozenset({
    "confuseray", "conversion", "counter", "focusenergy", "glare", "haze", "leechseed", "lightscreen", "mimic", "mist",
    "poisongas", "poisonpowder", "recover", "reflect", "rest", "softboiled", "splash", "stunspore", "substitute",
    "supersonic", "teleport", "thunderwave", "toxic", "transform"})
GEN1_ACC_TABLE = (25, 28, 33, 40, 50, 66, 100, 150, 200, 250, 300, 350, 400)
FOE_TARGETS = {"normal", "any", "allAdjacent", "allAdjacentFoes", "randomNormal", "scripted", "adjacentFoe"}
STATUS_NAMES = {"brn": "burned", "par": "paralyzed", "psn": "poisoned", "tox": "badly poisoned",
                "slp": "fell asleep", "frz": "frozen solid"}
# Showdown gen 3 weather abilities start right after entry hazards (onAfterEntryHazard), or in the SwitchIn event on
# turn 0; SwitchIn event priorities (gen 3 mod onSwitchInPriority; the rest are 0)
AFTER_HAZARD_ABILITIES = frozenset({"sandstream", "drizzle", "drought", "airlock", "cloudnine"})
SWITCH_IN_PRIORITY = {"airlock": 4, "cloudnine": 4, "sandstream": 3, "drizzle": 3, "drought": 3, "intimidate": 2,
                      "trace": 1}

# gen2_status_immunities: Showdown's gen 2 type chart has none of these type -> status immunities (data_diff.py)
GEN2_NO_STATUS_IMMUNITY = {"brn": "Fire", "frz": "Ice", "psn": "Steel", "tox": "Steel"}

SILENT_VOLATILES = {"flinch", "mustrecharge", "stall", "focuspunch", "choicelock", "twoturnmove", "protect", "endure"}
# Showdown random(lo, hi) bounds of the drawn timers: gen 1 random(1, 8) with the waking turn lost, gen 2 random(2, 8),
# gen 3 random(2, 6) acting on the waking turn (1-7 / 1-6 / 1-4 turns asleep); confusion random(2, 6) (1-4 turns)
SLEEP_TURNS = {"gen1": (1, 8), "gen2": (2, 8), "gen3": (2, 6)}
CONFUSION_TURNS = (2, 6)
# move targets whose Pressure targets never include the foe (Showdown Pokemon.getMoveTargets)
PRESSURE_EXEMPT_TARGETS = {"self", "allySide", "allyTeam", "allies", "adjacentAlly", "adjacentAllyOrSelf"}


def _par_speed_chain(b: "Battle", p: Pokemon, st, spe: int) -> None:
    b.chain_modify(0.25)    # gen 2-4: paralysis is one more link of the Speed modifier chain

def _copy_attrs(src: Any, dst: Any, memo: dict) -> None:
    """Fill ``dst.__dict__`` with copies of ``src``'s attributes (see ``_fast_copy``)."""
    d = dst.__dict__
    for k, x in src.__dict__.items():
        d[k] = x if type(x) in _ATOMIC else _fast_copy(x, memo)


def _fast_copy(v: Any, memo: dict) -> Any:
    """A deep copy of ``v`` with copy.deepcopy's semantics: ``memo`` maps every already-copied or shared object to its
    copy (so references and aliasing stay intact), with fast paths for the containers and classes a battle is made of.
    Anything else goes to copy.deepcopy with the same memo."""
    t = type(v)
    if t in _ATOMIC:
        return v
    vid = id(v)
    hit = memo.get(vid)
    if hit is not None:
        return hit
    if t is dict:
        out: dict = {}
        memo[vid] = out
        for k, x in v.items():
            if type(k) not in _ATOMIC:
                k = _fast_copy(k, memo)
            out[k] = x if type(x) in _ATOMIC else _fast_copy(x, memo)
        return out
    if t is list:
        lst: list = []
        memo[vid] = lst
        for x in v:
            lst.append(x if type(x) in _ATOMIC else _fast_copy(x, memo))
        return lst
    if t is tuple:
        items = tuple(x if type(x) in _ATOMIC else _fast_copy(x, memo) for x in v)
        return v if all(a is b for a, b in zip(items, v)) else items
    if t is set:
        st = {x if type(x) in _ATOMIC else _fast_copy(x, memo) for x in v}
        memo[vid] = st
        return st
    if t is MoveSlot:
        ms = MoveSlot(v.id, v.pp, v.maxpp)
        memo[vid] = ms
        return ms
    if t is PokemonSet:
        ps = object.__new__(PokemonSet)
        memo[vid] = ps
        ps.__dict__.update({k: (list(x) if type(x) is list else dict(x) if type(x) is dict else x)
                            for k, x in v.__dict__.items()})
        return ps
    if t is random.Random:
        r = random.Random()
        r.setstate(v.getstate())
        memo[vid] = r
        return r
    if t in _PLAIN:
        obj = object.__new__(t)
        memo[vid] = obj
        _copy_attrs(v, obj, memo)
        return obj
    return copy.deepcopy(v, memo)

class ActiveMove:
    """A mutable copy of a :class:`Move` for one use."""

    def __init__(self, move: Move, rules: Rules | None = None):
        # with rules: the v2 rule fields decide the category (category_rule) and the numbers (move_numbers, knock_off_rule)
        self.data = move
        self.id = move.id
        self.base_id = move.base_id
        self.name = move.name
        self.type = move.type
        self.category = move_category(move, rules)
        self.base_power, self.accuracy = move_numbers(move, rules)
        self.priority = move.priority
        self.target = move.target
        self.flags = set(move.flags)
        self.crit_ratio = move.crit_ratio
        self.secondaries: list[dict] = list(move.secondaries or ([move.secondary] if move.secondary else []))
        if rules is not None and move.id == "thief":
            # thief_secondary decides how Thief steals, whatever the pool's data says: as a 100% secondary with an
            # onHit handler (Showdown gen 2 mod) or in the move's AfterHit (gen 3+)
            self.secondaries = [s for s in self.secondaries if "onHit" not in (s.get("handlers") or [])]
            if rules["thief_secondary"]:
                self.secondaries.append({"chance": 100, "handlers": ["onHit"]})
        self.secondary_multiplier = 1
        self.volatile_state: dict = {}
        self.crit = False
        self.total_damage = 0
        self.hit_substitute = False
        self.sub_broken = False
        self.source_effect: str | None = None

    def __getattr__(self, item):            # fall through to the static move data
        if item.startswith("__") or item == "data":
            raise AttributeError(item)
        return getattr(self.data, item)

    def has_flag(self, flag: str) -> bool:
        return flag in self.flags


@dataclass
class QueueItem:
    kind: str                 # "switch" | "move" | "recharge"
    side: Side
    pokemon: Pokemon
    action: Action
    priority: int = 0
    speed: int = 0
    tiebreak: float = 0.0
    cannotmove: bool = False      # gen 1: selected "Fight" while partially trapped -> the turn is skipped outright
    fight_move: str | None = None  # gen 1: the move an asleep / frozen Pokemon will use if it gets to act
    order: int = field(default=0)

    def sort_key(self):
        bracket = {"switch": 0, "item": 1}.get(self.kind, 2)   # switches, then bag items, then moves
        return (bracket, -self.priority, -self.speed)


_SHARED_TABLES = ("species", "moves", "abilities", "items", "typechart", "natures", "format_rules", "pools",
                  "modifications")
_SHARED_MEMO: dict[int, tuple] = {}


def _shared_memo(dex) -> dict[int, object]:
    """deepcopy memo that maps every read-only Dex entry to itself (built once per Dex, then reused)."""
    entry = _SHARED_MEMO.get(id(dex))
    if entry is None or entry[0] is not dex:             # keep a reference to the Dex so its id is never reused
        memo: dict[int, object] = {id(dex): dex}
        for name in _SHARED_TABLES:
            table = getattr(dex, name, None)
            if isinstance(table, dict):
                memo[id(table)] = table
                for value in table.values():
                    memo[id(value)] = value
        entry = (dex, memo)
        _SHARED_MEMO[id(dex)] = entry
    return entry[1]


class Battle:
    def __init__(self, dex: Dex, team0: list[PokemonSet], team1: list[PokemonSet], seed: int | None = None,
                 names: tuple[str, str] = ("P1", "P2"), log: bool = True, max_turns: int | None = None,
                 rules: Rules | None = None):
        self.dex = dex
        self.rules = rules if rules is not None else Rules()
        self.rng = BattleRNG(seed)
        self.field = Field()
        self.sides = [Side(self, 0, names[0]), Side(self, 1, names[1])]
        for side, team in zip(self.sides, (team0, team1)):
            if not 1 <= len(team) <= self.rules["team_size"]:
                raise ValueError(f"teams must have 1-{self.rules['team_size']} Pokemon")
            side.team = [Pokemon(pset, dex, side, i, self.rules) for i, pset in enumerate(team)]
            side.slot_order = list(side.team)
            if self.rules["bag_items"]:
                side.bag = {k: int(v) for k, v in self.rules["bag_contents"].items() if k in BAG_ITEMS and int(v) > 0}
        self.turn = 0
        self.phase = "start"
        self.ended = False
        self.winner: int | None = None
        self.max_turns = max_turns if max_turns is not None else self.rules["turn_limit"]
        self.sleep_clause = self.rules["sleep_clause"]
        self.freeze_clause = self.rules["freeze_clause"]
        self.last_faint: tuple | None = None     # (pokemon, effect) of the latest faint, for the Self-KO Clause
        self._modifier_stack: list[int] = []      # 4096-based modifiers of the modify-events being evaluated
        self._pending_faint_reset: list[Pokemon] = []   # self-KO users whose boosts last until their move ends
        self.log_enabled = log
        self.log_lines: list[str] = []
        # Turn order of the two active Pokemon when both used a move at the same priority (see _record_speed_order).
        # Each side may read only its own entry's "speed" - the other side's is hidden information.
        self.speed_log: list[dict] = []
        self.action_log: list[tuple] = []
        self.queue: list[QueueItem] = []
        self.awaiting: list[int] = []            # sides that must send a replacement
        self.midturn_replacement = False         # the pending replacement request interrupted the turn (gen 1-3): resume it afterwards
        self.pending_switch: dict | None = None  # Baton Pass: {"side": idx, "copy": bool, "pokemon": Pokemon}
        self.pursuit_target: Pokemon | None = None
        # Showdown (gen <= 4) runs eachEvent('Update') - Lum / Chesto / Miracle Berry curing a new status or
        # confusion - at the end of each action, after the faint-replacement / Baton Pass request; during an action
        # the reaction to a new status waits here (see _flush_updates)
        self._defer_updates = False
        self._pending_updates: list[Pokemon] = []
        # gen 3: replacement switches still queued while the side whose newcomer fainted on entry chooses again
        self._queued_switches: list[tuple[int, Pokemon]] = []
        self._sealed_only: dict[int, bool] = {}      # every usable move sealed by Imprison (legal_actions)
        self._effect_order = 0
        self._skip_residual = False                  # gen 1: a faint skips the end-of-turn phase
        self.last_damage = 0                         # gen 1 Counter: the last damage dealt by any move                       # creation stamps (Showdown effectOrder) for handler ties   # gen 1-2: dragged-in Pokemon whose entry runs after the move
        self.active_move: ActiveMove | None = None

    # ------------------------------------------------------------------ utilities
    def log(self, msg: str) -> None:
        if self.log_enabled:
            self.log_lines.append(msg)

    def clone(self) -> "Battle":
        """Deep copy of the whole battle state, independent of the original. The Dex (including every species / move /
        item / ability entry in its tables) and the Rules are read-only and shared with the copy. The battle, its
        field, sides and Pokemon are copied attribute by attribute (``_fast_copy``), which gives the same result as
        copy.deepcopy (``_deep_clone``, the reference the tests compare against) much faster: the search makes
        thousands of copies per game."""
        memo = dict(_shared_memo(self.dex))
        memo[id(self.rules)] = self.rules
        new = object.__new__(type(self))
        memo[id(self)] = new
        shells = []
        for obj in (self.field, *self.sides, *(p for side in self.sides for p in side.team)):
            shell = object.__new__(type(obj))
            memo[id(obj)] = shell
            shells.append((obj, shell))
        for obj, shell in shells:
            _copy_attrs(obj, shell, memo)
        _copy_attrs(self, new, memo)
        return new

    def _deep_clone(self) -> "Battle":
        """The previous clone: copy.deepcopy with the Dex and Rules shared. The reference for ``clone``'s tests."""
        memo = dict(_shared_memo(self.dex))
        memo[id(self.rules)] = self.rules
        return copy.deepcopy(self, memo)

    @staticmethod
    def modify(value: int, mult: float) -> int:
        return modify(value, mult)

    @staticmethod
    def is_move_effect(effect) -> bool:
        return isinstance(effect, ActiveMove)

    def _handlers(self, p: Pokemon, event: str):
        """Yield (fn, state) for every effect on *p* that handles *event*."""
        if p.status:
            fn = STATUSES.get(p.status, {}).get(event)
            if fn:
                yield fn, p.status_state
        for vid, st in list(p.volatiles.items()):
            fn = CONDITIONS.get(vid, {}).get(event)
            if fn:
                yield fn, st
        fn = ABILITIES.get(p.ability, {}).get(event)
        if fn:
            yield fn, None
        if p.item:
            fn = ITEMS.get(p.item, {}).get(event)
            if fn:
                yield fn, None

    def run_modify(self, p: Pokemon, event: str, value, *args, extra=None, fns=None):
        """Run a modify-event the way Showdown's runEvent does.

        Handlers either return a replacement value or call :meth:`chain_modify`; all chained multipliers are
        folded into one 4096-based modifier that is applied once at the end (so Guts + Choice Band is a single
        x2.25, not two rounded x1.5 steps).  *extra* lists ``(holder, event)`` pairs for handlers of other
        Pokemon (e.g. the defender's ``on_source_modify_atk``); *fns* lists ``(fn, holder, state)`` for
        handlers that are not on a Pokemon (the move's own BasePower modifier).  Handlers run by descending
        ``fn.priority`` (default 0), which only matters for the rounding of three or more modifiers.
        """
        handlers = [(fn, p, st) for fn, st in self._handlers(p, event)]
        for holder, ev in extra or ():
            if holder is not None:
                handlers += [(fn, holder, st) for fn, st in self._handlers(holder, ev)]
        handlers += list(fns or ())
        handlers.sort(key=lambda h: -getattr(h[0], "priority", 0))
        self._modifier_stack.append(4096)
        try:
            for fn, holder, st in handlers:
                r = fn(self, holder, st, value, *args)
                if r is not None:
                    value = r
        finally:
            mod = self._modifier_stack.pop()
        # Showdown applies the chained modifier only to non-negative whole numbers
        if mod != 4096 and isinstance(value, (int, float)) and not isinstance(value, bool) \
                and value >= 0 and value == int(value):
            value = apply_modifier(int(value), mod)
        return value

    def chain_modify(self, multiplier) -> None:
        """Showdown's ``chainModify``: fold *multiplier* (number or (num, den)) into the running modify-event."""
        if self._modifier_stack:
            self._modifier_stack[-1] = chain_modifiers(self._modifier_stack[-1], modifier_4096(multiplier))

    def speed_sort(self, items: list, key) -> list:
        """Showdown's ``speedSort`` (``engine.rng.speed_sort``): order by *key*; runs of exact ties are shuffled
        with the battle RNG.  Items start in insertion order (player 1 first), as in Showdown's queue."""
        return speed_sort(items, key, self.rng)

    def run_try(self, p: Pokemon, event: str, *args):
        """Returns False if any handler blocks, else the first non-None result or None."""
        result = None
        for fn, st in self._handlers(p, event):
            r = fn(self, p, st, *args)
            if r is False:
                return False
            if r is not None and result is None:
                result = r
        return result

    def run_each(self, p: Pokemon, event: str, *args) -> None:
        for fn, st in self._handlers(p, event):
            fn(self, p, st, *args)

    def run_immunity(self, p: Pokemon, kind: str):
        """False if *p* is immune to `kind` (a type or a weather/status id) via an ability."""
        return self.run_try(p, "on_immunity", kind)

    def actives(self) -> list[Pokemon]:
        return [s.active for s in self.sides if s.active is not None and not s.active.fainted]

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.phase != "start":
            raise RuntimeError("battle already started")
        self.log("Battle started")
        if self.rules["team_preview"]:
            self.phase = "preview"
            self.log("Team Preview: choose your lead.")
            return
        leads = [self._place(side, side.team[0]) for side in self.sides]
        self._run_switch_in_effects(leads)
        self._check_end()
        if not self.ended:
            self.phase = "move"

    def request(self, side_idx: int) -> Request:
        if self.ended:
            return Request("end")
        if self.phase == "preview":
            return Request("preview", tuple(self.legal_actions(side_idx)))
        if self.phase == "switch":
            if side_idx in self.awaiting:
                return Request("switch", tuple(self.legal_actions(side_idx)))
            return Request("wait")
        if self.phase == "midturn_switch":
            if self.pending_switch and self.pending_switch["side"] == side_idx:
                return Request("switch", tuple(self.legal_actions(side_idx)))
            return Request("wait")
        if self.phase == "move":
            return Request("move", tuple(self.legal_actions(side_idx)))
        return Request("wait")

    def step(self, choices: dict[int, Action]) -> None:
        if self.ended:
            raise RuntimeError("battle has ended")
        if self.phase == "start":
            raise RuntimeError("call start() first")
        for idx, act in choices.items():
            legal = self.legal_actions(idx)
            if act not in legal:
                raise ValueError(f"illegal action {act} for side {idx}; legal: {[str(a) for a in legal]}")
        if self.phase == "preview":
            for idx in (0, 1):
                if idx not in choices:
                    raise ValueError(f"side {idx} must choose a lead")
            leads = [self._place(self.sides[idx], self.sides[idx].team[choices[idx].index]) for idx in (0, 1)]
            self._run_switch_in_effects(leads)
            self._check_end()
            if not self.ended:
                self.phase = "move"
            return
        if self.phase == "switch":
            missing = [i for i in self.awaiting if i not in choices]
            if missing:
                raise ValueError(f"sides {missing} must choose a replacement")
            # Showdown: the replacement switches run first, in speedSort order of the fainted Pokemon (raw Speed: its
            # boosts and status are gone); each newcomer meets the entry hazards during its own switch. In gen 3 a
            # newcomer that faints there cancels every switch still queued (faintMessages -> cancelAction), so the
            # other side chooses again; then the newcomers' entry effects run as one SwitchIn event (Showdown master,
            # differential gen3ou cases 79 and 1100999)
            outgoing = {idx: self.sides[idx].active for idx in self.awaiting}
            order = self.speed_sort(list(self.awaiting), lambda i: -(outgoing[i].stats["spe"] if outgoing[i] else 0))
            # Showdown commitChoices puts this request's switches before the ones still queued from an earlier one
            pending = [(idx, self.sides[idx].team[choices[idx].index]) for idx in order] + self._queued_switches
            self._queued_switches = []
            self.awaiting = []
            entered, cancelled = [], False
            for k, (idx, new) in enumerate(pending):
                entered.append(new)
                if not self._enter(self.sides[idx], new) and self.rules["faint_handling"] == "gen3":
                    # gen 3: the faint cancels the entry effects of the active newcomers (faintMessages ->
                    # cancelAction on every non-fainted active Pokemon), not the switches still queued for fainted
                    # ones: only the side whose newcomer fainted chooses now (gen 3 checkFainted), the rest wait
                    self._queued_switches = pending[k + 1:]
                    cancelled = True
                    break
            self._check_end()
            if self.ended:
                return
            if cancelled and self._queued_switches:
                waiting = {i for i, _ in self._queued_switches}
                self.awaiting = [s.index for s in self.sides if s.active.fainted and s.index not in waiting]
                self.phase = "switch"
                return
            if not cancelled:
                self._run_switch_in_effects(entered)
            self._flush_updates()                # Showdown: Update at the end of the replacement's switch action
            if self.midturn_replacement:
                # gen 1-3: the replacement entered in the middle of the turn; a Spikes KO may need another one,
                # otherwise the turn resumes (cancelled queue, then the end-of-turn effects with the newcomer on the field)
                self.midturn_replacement = False
                if not self._handle_faints():
                    self._continue_turn()
                return
            self._after_replacements()
            return
        if self.phase == "midturn_switch":
            idx = self.pending_switch["side"]
            if idx not in choices:
                raise ValueError(f"side {idx} must choose a Baton Pass target")
            side = self.sides[idx]
            copy_from = self.pending_switch["pokemon"]
            self.pending_switch = None
            self._switch_in(side, side.team[choices[idx].index], copy_from=copy_from, status_tick=True)
            self._flush_updates()                # Showdown: Update at the end of the Baton Pass switch action
            # a recipient that faints on entry (Spikes) cancels the rest of the turn and needs its own
            # replacement first, exactly like any other faint (Showdown faintMessages / checkFainted)
            self._check_end()
            if self.ended or self._handle_faints():
                return
            self._continue_turn()
            return
        # normal turn
        for side in self.sides:
            if side.index not in choices:
                raise ValueError(f"side {side.index} must choose an action")
            act = choices[side.index]
            if act.kind == "move" and self._sealed_only.get(side.index):
                # Showdown chooseMove: every usable move is sealed by Imprison, so the chosen one becomes Struggle
                # (wide differential gen3ou case 1501199 against master)
                act = Action.struggle()
            side.pending_action = act
        self._run_turn()

    # ------------------------------------------------------------------ legality
    def legal_actions(self, side_idx: int) -> list[Action]:
        side = self.sides[side_idx]
        if self.ended:
            return []
        if self.phase == "preview":
            return [Action.switch(m.position) for m in side.alive()]
        p = side.active
        if p is None:
            return []
        if self.phase == "switch":
            if side_idx not in self.awaiting:
                return []
            return [Action.switch(m.position) for m in side.switch_candidates()]
        if self.phase == "midturn_switch":
            if not self.pending_switch or self.pending_switch["side"] != side_idx:
                return []
            return [Action.switch(m.position) for m in side.switch_candidates()]
        if self.phase != "move" or p.fainted:
            return []
        if "mustrecharge" in p.volatiles:
            return [Action.recharge()]
        locked = p.volatiles.get("twoturnmove") or p.volatiles.get("partialtrappinglock")
        if locked:
            for i, ms in enumerate(p.moves):
                if ms.id == locked["move"]:
                    out = [Action.move(i, ms.id)]
                    if not self.is_trapped(p):      # gen 1 Wrap user: locked into the move, free to switch
                        out += [Action.switch(m.position) for m in side.switch_candidates()]
                    return out
        forced = None
        enc = p.volatiles.get("encore")
        if enc:
            slot = p.get_move_slot(enc["move"])
            if slot is None or slot.pp <= 0:
                p.volatiles.pop("encore")
            else:
                forced = enc["move"]
        lock = p.volatiles.get("choicelock")
        if lock and (not p.item or not self.dex.items[p.item].is_choice or not p.has_move(lock["move"])):
            p.volatiles.pop("choicelock")
            lock = None
        foe = p.foe
        foe_imprison = foe is not None and not foe.fainted and "imprison" in foe.volatiles
        entries: list[tuple[Action, bool]] = []      # (action, sealed by the foe's Imprison)
        for i, ms in enumerate(p.moves):
            mv = self.dex.move(ms.id)
            if ms.pp <= 0:
                continue
            if forced and ms.id != forced:
                continue
            if lock and ms.id != lock["move"]:
                continue
            if "torment" in p.volatiles and p.last_move == ms.id:
                continue
            if "taunt" in p.volatiles and mv.category == "Status":
                continue
            entries.append((Action.move(i, ms.id), foe_imprison and ms.id != "struggle" and foe.shares_move(ms.id)))
        # Showdown disables Imprison-sealed moves as *hidden*: they stay selectable (so the request does not
        # reveal which moves the foe knows) and fail when used. Since master's getMoves (restrictData in singles) a
        # hidden disable also counts as usable, so a Pokemon whose moves are all sealed picks one rather than
        # Struggle (wide differential gen3ou case 1501199; the pinned 3661ce4 made it Struggle)
        moves = [a for a, _ in entries] if entries else [Action.struggle()]
        # ... but choosing then finds no move without the hidden disable and becomes Struggle (Showdown chooseMove)
        self._sealed_only[side_idx] = bool(entries) and all(sealed for _, sealed in entries)
        if not self.is_trapped(p):
            moves += [Action.switch(m.position) for m in side.switch_candidates()]
        moves += self._bag_actions(side)
        return moves

    def _bag_actions(self, side: Side) -> list[Action]:
        """Bag items usable this turn (bag_items rule): one action per (item, target) that would have an effect."""
        if not self.rules["bag_items"] or not side.bag:
            return []
        out = []
        for item_id, count in side.bag.items():
            if count <= 0:
                continue
            for pos in bag_targets(self, side, item_id):
                out.append(Action.item(item_id, pos))
        return out

    def is_trapped(self, p: Pokemon) -> bool:
        if "twoturnmove" in p.volatiles or "mustrecharge" in p.volatiles:
            return True
        if "partialtrappinglock" in p.volatiles and self.rules["partial_trap"] != "gen1_skip":
            return True     # gen 1 (Showdown): the Wrap user is locked into the move but may still switch out
        ptrap = p.volatiles.get("partiallytrapped")
        if ptrap is not None and self.rules["partial_trap"] == "chip":
            # gen 2+: a trapped Pokemon cannot switch while the trapper is on the field (in gen 1 it can,
            # it just cannot move)
            src = ptrap.get("source")
            if src is None or (src.is_active and not src.fainted):
                return True
        t = p.volatiles.get("trapped")
        if t:
            src = t.get("source")
            if src is not None and src.is_active and not src.fainted:
                return True
            p.volatiles.pop("trapped")
        foe = p.foe
        if foe is None or foe.fainted:
            return False
        if foe.ability == "arenatrap" and p.is_grounded():
            return True
        if foe.ability == "magnetpull" and p.has_type("Steel"):
            return True
        if foe.ability == "shadowtag":
            return True
        return False

    # ------------------------------------------------------------------ turn flow
    def par_divisor(self) -> int:
        """Paralysis Speed divisor of the gen 1-2 stat formulas: 4 (gen 1-6), or 2 under paralysis_speed=half."""
        return 4 if self.rules["paralysis_speed"] == "quarter" else 2

    def action_speed(self, p: Pokemon) -> int:
        if self.rules["damage_formula"] != "gen3":
            # gen 1-2 getStat: x/100 stage table, paralysis floor(/4), capped at 999
            return self.run_modify(p, "on_modify_spe", self.old_stat(p, "spe"))
        spe = p.stage_stat("spe")
        par = p.status == "par" and self._status_penalty_applies(p)
        quarter = self.rules["paralysis_speed"] == "quarter"
        # gen 2-4: x1/4 chained with Swift Swim / Chlorophyll; gen 7+: every other modifier first, then
        # halved and rounded down (Showdown conditions par.onModifySpe)
        fns = [(_par_speed_chain, p, None)] if par and quarter else None
        spe = self.run_modify(p, "on_modify_spe", spe, fns=fns)
        if par and not quarter:
            spe = spe * 50 // 100
        return spe

    def old_stat(self, p: Pokemon, stat: str, unboosted: bool = False, noburn: bool = False) -> int:
        """Showdown gen 1-2 ``getStat``: stage multipliers (x1.5 ... x4, 66/100 ... 25/100, rounded down), the
        paralysis Speed quarter and the burn Attack half as plain divisions, clamped to 1-999."""
        if self.gen1_mod_stats():
            # Showdown gen 1 getStat: the stored modified stat (unmodified: the plain stat), already capped
            return p.stats[stat] if unboosted else p.mod_stats[stat]
        v = p.stats[stat]
        if not unboosted:
            b = max(-6, min(6, p.boosts[stat]))
            v = v * (2 + b) // 2 if b >= 0 else v * OLD_STAGE_NEG[-b] // 100
        if stat == "spe" and p.status == "par" and self._status_penalty_applies(p):
            v //= self.par_divisor()
        if stat == "atk" and p.status == "brn" and not noburn and self._status_penalty_applies(p) \
                and not ABILITIES.get(p.ability, {}).get("ignores_burn"):
            v //= 2
        v = max(1, min(999, v))
        # gen 2 stat items (Showdown gen 2 getStat, after the cap)
        sp = p.species.id
        if (stat == "atk" and p.item == "thickclub" and sp in ("cubone", "marowak")) or \
                (stat == "spa" and p.item == "lightball" and sp == "pikachu"):
            v *= 2
        elif stat in ("def", "spd") and p.item == "metalpowder" and sp == "ditto":
            v = v * 3 // 2
        return v

    def _status_penalty_applies(self, p: Pokemon) -> bool:
        """Gen 1 glitch: paralysis/burn stat drops vanish after any later stat change."""
        return p.status_penalty or not self.rules["status_stat_glitch"]

    def _move_for_action(self, p: Pokemon, action: Action) -> Move | None:
        if action.kind != "move":
            return None
        locked = p.volatiles.get("twoturnmove") or p.volatiles.get("partialtrappinglock")
        if locked:
            return self.dex.move(locked["move"])
        if action.index == -1:
            return self.dex.move("struggle")
        return self.dex.move(p.moves[action.index].id)

    def _run_turn(self) -> None:
        self.turn += 1
        self.log(f"--- Turn {self.turn} ---")
        items: list[QueueItem] = []
        for side in self.sides:
            p = side.active
            p.moved_this_turn = False
            p.hurt_this_turn = False
            p.damage_taken_this_turn = []
            p.active_turns += 1
            a = side.pending_action
            side.pending_action = None
            speed = self.action_speed(p)
            if a.kind == "switch":
                # Switch Priority Clause Mod off: player 1 always switches first (gen 3 link-battle behaviour)
                sw_speed = speed if self.rules["switch_priority_clause"] else (1 - side.index)
                items.append(QueueItem("switch", side, p, a, 0, sw_speed))
            else:
                mv = self._move_for_action(p, a)
                prio = mv.priority if mv else 0
                cannot = False
                if self.rules["counter_rule"] == "gen1":
                    cannot = self._record_gen1_selection(side, p, a)
                    locked = "twoturnmove" in p.volatiles or "partialtrappinglock" in p.volatiles or a.kind == "recharge"
                    if p.status in ("slp", "frz") and not locked:
                        # gen 1 commitChoices: an asleep / frozen Pokemon's queued move is the side's last selected
                        # move (possibly another Pokemon's), and its priority orders the turn
                        last = self.dex.moves.get(side.last_selected_move)
                        prio = last.priority if last is not None else 0
                        fight_move = side.last_selected_move
                    else:
                        fight_move = None
                else:
                    fight_move = None
                items.append(QueueItem(a.kind, side, p, a, prio, speed, cannotmove=cannot, fight_move=fight_move))
        items = self.speed_sort(items, QueueItem.sort_key)
        self._record_speed_order(items)
        # start-of-turn move hooks (Focus Punch)
        for it in items:
            if it.kind == "move":
                mv = self._move_for_action(it.pokemon, it.action)
                hook = move_hooks(mv).get("before_turn")
                if hook:
                    hook(self, it.pokemon, ActiveMove(mv, self.rules))
        self.queue = items
        self._continue_turn()

    def _record_speed_order(self, items: list[QueueItem]) -> None:
        """Public speed evidence. When both active Pokemon use a move at the same priority, the order is decided by
        speed alone (exact ties shuffled), and both players see who acted first, so the first is at least as fast.
        Kept per turn: who went first, the weather, and per side its effective speed (which only that side may read)
        and the speed modifiers its opponent can see (Speed stage, paralysis)."""
        moves = [it for it in items if it.kind == "move"]
        if len(moves) != 2 or moves[0].priority != moves[1].priority:
            return
        entry: dict = {"turn": self.turn, "first": moves[0].side.index, "weather": self.field.weather}
        for it in moves:
            p = it.pokemon
            entry[it.side.index] = {"position": p.position, "species": p.species.id, "speed": it.speed,
                                    "spe_boost": p.boosts["spe"], "par": p.status == "par"}
        self.speed_log.append(entry)

    def _record_gen1_selection(self, side: Side, p: Pokemon, a: Action) -> bool:
        """Showdown gen 1 Side.commitChoices.  ``last_selected_move`` is the side's own record (what an asleep /
        frozen Pokemon 'uses'), ``last_enemy_selected`` the opponent's view (Counter checks it).  Returns True
        when the executed move is 'cannotmove' (the turn is skipped without any pre-move check)."""
        slot_move = lambda: p.moves[side.last_selected_slot].id if side.last_selected_slot < len(p.moves) else "nomove"
        locked = "twoturnmove" in p.volatiles or "partialtrappinglock" in p.volatiles or a.kind == "recharge"
        fight = not locked and (p.status in ("slp", "frz") or "partiallytrapped" in p.volatiles)
        if fight and p.status in ("slp", "frz"):
            side.last_enemy_selected = slot_move()
        elif fight:
            side.last_selected_move = side.last_enemy_selected = "cannotmove"
        elif a.kind == "move" and a.index == -1:
            side.last_selected_move = side.last_enemy_selected = "struggle"
        else:
            if a.kind == "move" and not locked:
                side.last_selected_slot = a.index
                side.last_selected_move = p.moves[a.index].id
            side.last_enemy_selected = slot_move()
        return fight and side.last_selected_move == "cannotmove"

    def _continue_turn(self) -> None:
        while self.queue and not self.ended:
            item = self.queue.pop(0)
            self._defer_updates = True
            if item.kind == "switch":
                # each switch resolves completely (entry hazards, switch-in ability) before the next action, as in
                # Showdown: a Pokemon that switches in first Intimidates the foe that is about to leave. The gen 1-2
                # entry status damage is skipped after the side's own faint this turn (a Pursuit KO)
                target = self._do_switch_action(item)
                if target is not None:
                    self._switch_in(item.side, target, status_tick=not item.pokemon.fainted)
            elif item.kind == "item":
                use_bag_item(self, item.side, item.action.item_id, item.action.index)
            else:
                self._run_move(item)
            self._defer_updates = False
            self._check_end()
            if self.ended:
                return
            if self.pending_switch is not None:
                passer_side = self.sides[self.pending_switch["side"]]
                passer = passer_side.active
                # No Pursuit interception here: Showdown's Baton Pass sets skipBeforeSwitchOutEventFlag on its
                # user, so the BeforeSwitchOut event (Pursuit's trigger) never runs for a Baton Pass switch
                # and a queued Pursuit simply hits the recipient later in the turn at normal power.
                if passer is None or passer.fainted:
                    self.pending_switch = None       # knocked out: an ordinary replacement follows instead
                else:
                    self.phase = "midturn_switch"
                    return                       # pending status reactions run after the Baton Pass switch-in
            if self._handle_faints():
                return                           # ... or after the replacement's switch-in
            self._flush_updates()
        if self.ended:
            return
        if self._skip_residual:
            self._skip_residual = False
        else:
            self._residual()
        self._check_end()
        if self.ended:
            return
        self._after_replacements()

    def _handle_faints(self) -> bool:
        """Showdown gen 1-3 faint handling, run after every action.

        A faint cancels the rest of the turn (gen 3: every remaining action of both sides; gen 1-2: the
        remaining moves, pending switches still resolve) and the fainted Pokemon is replaced at once, so
        the newcomer is on the field for the end-of-turn effects.  Returns True when the turn is paused
        for a replacement request.  Under the gen 4+ rule nothing happens here: the remaining moves run
        and replacements are requested after the end-of-turn effects (:meth:`_after_replacements`).
        """
        fainted = [s.index for s in self.sides if s.active is not None and s.active.fainted]
        if not fainted:
            return False
        self._check_end()
        if self.ended:
            return True
        rule = self.rules["faint_handling"]
        if rule == "gen4_plus":
            return False
        if rule == "gen3":
            self.queue = []
        elif rule == "gen1":
            self.queue = []                  # gen 1: the rest of the turn, end-of-turn timers included, is skipped
            self._skip_residual = True
        else:
            self.queue = [q for q in self.queue if q.kind == "switch"]
        if self.queue and self.queue[0].kind == "switch":
            return False                     # gen 1-2: the other player's switch still happens first
        self.awaiting = fainted
        self.midturn_replacement = True
        self.phase = "switch"
        return True

    def _after_replacements(self) -> None:
        """Decide whether more replacements are needed, else open the next turn."""
        self._check_end()
        if self.ended:
            return
        self.awaiting = [s.index for s in self.sides if s.active.fainted]
        if self.awaiting:
            self.phase = "switch"
            return
        if self.rules["partial_trap"] == "gen1_skip":
            self._gen1_partial_trap_cleanup()
        if self.rules["freeze_rule"] == "permanent" and self._gen1_no_progress():
            # Showdown's gen 1 Endless Battle Clause (Battle.maybeTriggerEndlessBattleClause, as the next turn opens)
            self._end(None, "This battle cannot progress. Endless Battle Clause activated!")
            return
        if self.turn >= self.max_turns:
            self._end(None, "turn limit reached")
            return
        self.phase = "move"

    def _gen1_partial_trap_cleanup(self) -> None:
        """Showdown nextTurn (gen 1): partial trapping ends once either side of it has fainted or lost its half of the
        link, e.g. the trapped Pokemon switched out and came back (wide differential gen1ou case 400004)."""
        for p in self.actives():
            lock = p.volatiles.get("partialtrappinglock")
            if lock is not None:
                t = lock.get("locked")
                if t is None or t.hp <= 0 or "partiallytrapped" not in t.volatiles:
                    p.volatiles.pop("partialtrappinglock")
            trapped = p.volatiles.get("partiallytrapped")
            if trapped is not None:
                src = trapped.get("source")
                if src is None or src.hp <= 0 or "partialtrappinglock" not in src.volatiles:
                    p.volatiles.pop("partiallytrapped")

    def _gen1_no_progress(self) -> bool:
        """Every Pokemon left on both sides is frozen (no thaw in gen 1), or has no PP left while every foe is a Ghost
        (Struggle cannot hurt it). Showdown's Transform-only case cannot arise: the engine has no Transform."""
        def stuck(side: Side) -> bool:
            foe_all_ghosts = all(q.fainted or q.has_type("Ghost") for q in side.foe.team)
            return all(q.fainted or q.status == "frz" or (foe_all_ghosts and all(m.pp == 0 for m in q.moves))
                       for q in side.team)
        return all(stuck(s) for s in self.sides)

    def _check_end(self) -> None:
        if self.ended:
            return
        alive = [s.has_alive() for s in self.sides]
        if all(alive):
            return
        if not alive[0] and not alive[1]:
            last, effect = self.last_faint or (None, None)
            if self.rules["self_ko_clause"] and last is not None and self.is_move_effect(effect) \
                    and (effect.selfdestruct or effect.recoil):
                # Showdown's Self-KO Clause (gen3colosseum checkWin): the final faint came from a self-KO or
                # recoil move, so the side of that last fainted Pokemon (Explosion's target) wins
                self.log("Self-KO Clause: the user of the self-KO move loses.")
                self._end(last.side.index)
            else:
                self._end(None, "both sides are out of Pokemon")
        elif not alive[0]:
            self._end(1)
        else:
            self._end(0)

    def _end(self, winner: int | None, reason: str = "") -> None:
        self.ended = True
        self.winner = winner
        self.phase = "ended"
        self.queue = []
        self.pending_switch = None
        if winner is None:
            self.log(f"The battle ended in a tie ({reason})")
        else:
            self.log(f"{self.sides[winner].name} won the battle!")

    # ------------------------------------------------------------------ switching
    def _do_switch_action(self, item: QueueItem) -> Pokemon | None:
        side, outgoing = item.side, item.pokemon
        self.action_log.append(("switch", self.turn, side.index, item.action.index))
        self._try_pursuit(side, outgoing)
        # (Showdown master resolves a Pursuit KO before SwitchOut, so Natural Cure says nothing then: no reveal)
        # gen 2-4: the chosen switch still happens if Pursuit knocked the outgoing Pokemon out
        target = side.team[item.action.index]
        if target.fainted:
            return None
        return target

    def _try_pursuit(self, side: Side, outgoing: Pokemon | None) -> None:
        """Showdown's Pursuit ``onFoeBeforeSwitchOut``: a foe that chose Pursuit this turn and has not moved yet
        hits the Pokemon about to leave (a start-of-turn switch or a Baton Pass) with doubled power."""
        foe = side.foe.active
        if foe is None or foe.fainted or outgoing is None or outgoing.fainted:
            return
        for qi in list(self.queue):
            if qi.kind != "move" or qi.side is not side.foe or qi.pokemon is not foe:
                continue
            mv = self._move_for_action(foe, qi.action)
            enc = foe.volatiles.get("encore")
            # gen 3-4 (direct) skip a sleeping / frozen / loafing user; gen 2 (full_move) runs the whole move, whose
            # own pre-move checks decide (Showdown gen 2 pursuit condition)
            blocked = self.rules["pursuit_rule"] == "direct" and (foe.status in ("slp", "frz") or "truant" in foe.volatiles)
            if mv is None or mv.id != "pursuit" or blocked or (enc is not None and enc.get("move") != "pursuit"):
                return
            self.queue.remove(qi)
            if self.rules["pursuit_rule"] == "full_move":
                so, sf = self.action_speed(outgoing), self.action_speed(foe)
                if sf < so or (sf == so and self.rng.chance(1, 2)):
                    outgoing.volatiles.pop("destinybond", None)   # gen 2: the faster switcher's Destiny Bond ends
            self.log(f"{outgoing.name} is being withdrawn... {foe.name} pursues it!")
            self.pursuit_target = outgoing
            try:
                if self.rules["pursuit_rule"] == "full_move":
                    self._run_move(qi)          # gen 2: an ordinary move (sleep, paralysis, confusion... apply)
                else:
                    self._run_pursuit_direct(foe, qi)
            finally:
                self.pursuit_target = None
            return

    def _run_pursuit_direct(self, p: Pokemon, item: QueueItem) -> None:
        """Gen 3-4: the interception calls the move directly (Showdown ``useMove``): no paralysis, confusion,
        flinch or Taunt check.  Pursuit's PP is paid, Pressure is charged to it, Choice Band locks it."""
        slot = p.moves[item.action.index] if item.action.index >= 0 else None
        p.active_move_actions += 1
        p.moved_this_turn = True
        if slot is not None:
            self._deduct_pp(p, slot)
            p.revealed_moves.add("pursuit")
        p.last_move = "pursuit"
        self.log(f"{p.name} used Pursuit!")
        self.action_log.append(("move", self.turn, p.side.index, "pursuit"))
        ok = self.use_move(p, self.dex.move("pursuit"), source_effect="pursuit", pressure_slot=slot)
        p.last_move_succeeded = bool(ok)
        if not p.fainted:
            self.update(p)

    def _release_links(self, p: Pokemon) -> None:
        """Effects tied to *p* end when it leaves the field or faints: its partial trap (both directions) and
        the Mean Look trap it set (Showdown's linked 'trapper' volatile), which can never come back."""
        foe = p.side.foe.active
        if foe is None or foe is p:
            return
        ptrap = foe.volatiles.get("partiallytrapped")
        if self.rules["partial_trap"] != "gen1_skip" and ptrap is not None and ptrap.get("source") is p:
            foe.volatiles.pop("partiallytrapped", None)     # gen 2+: the trap ends for good when its user leaves
        # gen 1 (Showdown): the target's 2-turn volatile outlasts the trapper, and the trapper's lock simply
        # lapses at its next move if the target has left
        trap = foe.volatiles.get("trapped")
        if trap is not None and trap.get("source") is p:
            foe.volatiles.pop("trapped", None)

    def _switch_in(self, side: Side, new: Pokemon, copy_from: Pokemon | None = None, status_tick: bool = False) -> None:
        """A single switch-in: Showdown ``switchIn`` (:meth:`_enter`), then with *status_tick* the gen 1-2 entry status
        damage (AfterSwitchInSelf: not for a dragged-in Pokemon or after the side's own faint this turn), then the
        newcomer's ``runSwitch`` (:meth:`_run_switch_in_effects`) unless it fainted."""
        if not self._enter(side, new, copy_from):
            return
        if status_tick:
            self._after_switch_in_status_damage(new)
        if not new.fainted:
            self._run_switch_in_effects([new])

    def _place(self, side: Side, new: Pokemon, copy_from: Pokemon | None = None) -> Pokemon:
        old = side.active
        passed_boosts = passed_volatiles = None
        if old is not None and old is not new:
            if not old.fainted:
                self.run_each(old, "on_switch_out")
                self.log(f"{old.name} was withdrawn")
            # a trapping user leaving frees its target; a trapped target leaving frees the user
            self._release_links(old)
            if copy_from is not None:
                passed_boosts = dict(old.boosts)
                passed_volatiles = {k: v for k, v in old.volatiles.items() if not CONDITIONS.get(k, {}).get("no_copy")}
            old.reset_on_switch_out()
        order = side.slot_order
        if new in order:
            if old is not None and old is not new and old in order:     # Showdown swaps the two positions
                i, j = order.index(new), order.index(old)
                order[i], order[j] = order[j], order[i]
            elif old is None and order[0] is not new:                    # Team Preview lead goes first
                order.remove(new)
                order.insert(0, new)
        new.status_state.pop("public", None)        # its switch-in line shows the real status
        if new.item_knocked_off and new.item:
            # Showdown master switchIn (gens 3-4): a Pokemon whose item was knocked off loses any item it got since
            # (Thief) every time it switches in (wide differential gen3ou case 478). Only a generic hint says so: the
            # opponent still believes it holds the item (observe.py)
            new.stale_item, new.item = new.item, None
        if self.gen1_mod_stats():
            self.reset_mod_stats(new)
        if self.rules["counter_rule"] == "gen1":
            side.last_selected_slot = 0                  # Showdown gen 1 runSwitch
        new.is_active = True
        if new.reveal_rank is None:
            new.reveal_rank = sum(1 for q in side.team if q.reveal_rank is not None)
        new.revealed = True
        side.active = new
        new.active_turns = 0
        new.active_move_actions = 0
        self.log(f"{side.name} sent out {new.name}!")
        if passed_boosts is not None:
            new.boosts = passed_boosts
            if self.gen1_mod_stats():
                self.recompute_mod_stats(new)    # the stored modified stats follow the passed stages
            new.volatiles = passed_volatiles or {}
        return new

    def _enter(self, side: Side, new: Pokemon, copy_from: Pokemon | None = None) -> bool:
        """Showdown ``switchIn`` (gens 1-4 since the 2026 SwitchIn overhaul): the Pokemon comes in, entry hazards act at
        once, and in gen 3 after turn 0 a weather ability starts right after them (``onAfterEntryHazard``), before
        any other Pokemon switches in. The rest of its entry effects wait for :meth:`_run_switch_in_effects`.
        False if it fainted on entry."""
        self._place(side, new, copy_from)
        for sid, st in list(side.conditions.items()):
            fn = SIDE_CONDITIONS.get(sid, {}).get("on_switch_in")
            if fn:
                fn(self, new, st)
        if new.fainted:
            return False
        if self.turn > 0 and self.rules["faint_handling"] == "gen3" and new.ability in AFTER_HAZARD_ABILITIES:
            self._ability_start(new)
        return not new.fainted

    def _run_switch_in_effects(self, placed: list[Pokemon]) -> None:
        """Showdown ``runSwitch``: one SwitchIn event for every Pokemon that just came in (consecutive runSwitch actions
        are merged), its handlers sorted by priority (weather abilities on turn 0: 3, Intimidate 2, Trace 1, the
        rest 0), then by a Speed order of all active Pokemon drawn once for the event; then item reactions."""
        group = [p for p in placed if p.is_active and not p.fainted]
        if not group or self.ended:
            return
        order = self.speed_sort(self.actives(), lambda q: -self.action_speed(q))
        rank = {id(q): i for i, q in enumerate(order)}
        entries: list[tuple] = []
        gen3_late = self.turn > 0 and self.rules["faint_handling"] == "gen3"
        for p in group:
            for k, (fn, st) in enumerate(self._handlers(p, "on_switch_in")):
                entries.append((0, rank.get(id(p), 99), k, p, fn, st))
            if ABILITIES.get(p.ability, {}).get("on_start") and not (gen3_late and p.ability in AFTER_HAZARD_ABILITIES):
                entries.append((SWITCH_IN_PRIORITY.get(p.ability, 0), rank.get(id(p), 99), 10, p, None, None))
        entries.sort(key=lambda e: (-e[0], e[1], e[2]))
        for _, _, _, p, fn, st in entries:
            if self.ended:
                return
            if p.fainted or not p.is_active:
                continue
            if fn is None:
                self._ability_start(p)
            else:
                fn(self, p, st)
        for p in sorted(group, key=lambda q: rank.get(id(q), 99)):
            if p.is_active and not p.fainted:
                self.update(p)
        self._check_end()

    def _ability_start(self, p: Pokemon) -> None:
        fn = ABILITIES.get(p.ability, {}).get("on_start")
        if fn:
            # the handler reveals the ability when Showdown announces it (gen 3: Pressure only to its owner,
            # Intimidate only when it activates, Sand Stream only when it sets the weather; --observe pass)
            fn(self, p, None)

    def set_ability(self, p: Pokemon, ability: str, start: bool = True) -> None:
        p.ability = ability
        p.revealed_ability = True
        if start:
            self._ability_start(p)

    def request_self_switch(self, user: Pokemon, copy_volatiles: bool) -> None:
        self.pending_switch = {"side": user.side.index, "copy": copy_volatiles, "pokemon": user if copy_volatiles else None}

    def force_switch(self, target: Pokemon) -> bool:
        # Showdown getRandomSwitchable: candidates in the side's current position order (side.pokemon, where
        # every switch swaps the two positions), not in original team order
        cands = [m for m in target.side.slot_order if not m.fainted and m is not target.side.active]
        if not cands:
            return False
        new = self.rng.sample(cands)
        self.log(f"{target.name} was dragged out!")
        # Showdown master dragIn: switchIn (entry hazards at once), then runSwitch immediately (no queued entry)
        self._switch_in(target.side, new)
        return True

    # ------------------------------------------------------------------ move execution
    def _run_move(self, item: QueueItem) -> None:
        p = item.pokemon
        if p.fainted or not p.is_active:
            return
        p.active_move_actions += 1
        p.moved_this_turn = True
        if item.cannotmove:
            # gen 1 'cannotmove': no pre-move checks at all (a sleep counter does not tick), only the after-move effects
            self.log(f"{p.name} can't move!")
            self._after_move_status_damage(p)
            return
        if item.action.kind == "recharge" and "mustrecharge" not in p.volatiles \
                and self.rules["partial_trap"] == "gen1_skip" and p.side.last_selected_slot < len(p.moves):
            # gen 1 (Showdown wrap.onTryMove, then runMove): a partial-trapping move cancelled the pending recharge
            # earlier this turn, even on a miss. Nothing locks the Pokemon any more, so the queued action runs the last
            # selected move slot (Hyper Beam) again and pays its PP (differential gen1ou case 179, labeled mode)
            slot = p.side.last_selected_slot
            item.action = Action.move(slot, p.moves[slot].id)
        if item.action.kind == "recharge":
            if not self.rules["hyper_beam_recharge_on_ko"]:
                # gen 1: the recharge check (priority 7) comes after freeze, sleep, the partial trap and flinch,
                # which stop the turn and leave the recharge pending
                if p.status == "frz":
                    self.log(f"{p.name} is frozen solid!")
                    self._after_move_status_damage(p)
                    return
                if p.status == "slp" or "partiallytrapped" in p.volatiles or "flinch" in p.volatiles:
                    if p.status == "slp":
                        self._before_move(p, self.dex.move(p.moves[0].id))
                    p.volatiles.pop("flinch", None)
                    self._after_move_status_damage(p)
                    return
            p.volatiles.pop("mustrecharge", None)
            self.log(f"{p.name} must recharge!")
            self._after_move_status_damage(p)   # gen 1-2: the aborted turn still runs AfterMoveSelf (status damage)
            return
        tl = p.volatiles.get("partialtrappinglock")
        if tl is not None and tl.get("locked") is not None and tl["locked"] is not p.foe:
            p.volatiles.pop("partialtrappinglock")   # gen 1: the trapped target left; this is a fresh use
        locked = p.volatiles.get("twoturnmove") or p.volatiles.get("partialtrappinglock")
        slot = None
        if locked:
            move = self.dex.move(locked["move"])
        elif item.action.index == -1:
            move = self.dex.move("struggle")
        else:
            slot = p.moves[item.action.index]
            move = self.dex.move(slot.id)
        if item.fight_move is not None and not locked:
            # gen 1: a Pokemon that thaws / wakes mid-turn uses the side's last selected move (even one it does not
            # know), paying PP from the last selected slot
            fm = self.dex.moves.get(item.fight_move)
            if fm is not None:
                move = fm
                slot = p.get_move_slot(fm.id) or (p.moves[p.side.last_selected_slot]
                                                  if p.side.last_selected_slot < len(p.moves) else None)
        # Encore applied earlier this turn overrides the chosen move
        enc = p.volatiles.get("encore")
        if enc and move.id != enc["move"] and move.id != "struggle":     # Showdown never overrides Struggle
            enc_slot = p.get_move_slot(enc["move"])
            if enc_slot is not None and enc_slot.pp > 0:
                slot, move = enc_slot, self.dex.move(enc_slot.id)
        if not self._before_move(p, move):
            p.volatiles.pop("twoturnmove", None)
            p.volatiles.pop("destinybond", None)  # Showdown MoveAborted: an immobilised turn ends Destiny Bond
            self._after_move_status_damage(p)     # gen 1-2: sleep / paralysis still trigger the after-move tick
            return
        if slot is not None and not locked:
            self._deduct_pp(p, slot, move)
        # Showdown Pokemon.moveUsed: in gen 2 Sleep Talk leaves lastMove / lastMoveEncore empty (the move it calls
        # does not set them either), so Encore and the gen 2 Counter fail against it
        p.last_move = None if move.id == "sleeptalk" and self.rules["sleep_talk_no_last_move"] else move.id
        if slot is not None:
            p.revealed_moves.add(move.id)
        self.log(f"{p.name} used {move.name}!")
        self.action_log.append(("move", self.turn, p.side.index, move.id))
        # a locked continuation (Solar Beam's second turn, gen 1 Wrap) pays no PP and no Pressure
        ok = self.use_move(p, move, source_effect="lockedmove" if locked else None,
                           pressure_slot=None if locked else slot)
        p.last_move_succeeded = bool(ok)
        if not p.fainted:
            self.run_each(p, "on_after_move", ActiveMove(move, self.rules))
            if self.rules["status_damage_timing"] == "after_move":
                # gen 1-2 tryMoveHit has no Update after a single hit: a berry stolen with Thief (or a status the move
                # gave its user) reacts at the end of the action, after the after-move poison tick (gen2ou 1800063)
                self._status_update(p)
            else:
                self.update(p)       # gen 3 tryMoveHit: eachEvent('Update') right after the hit
            if not move.self_switch:
                self._after_move_status_damage(p)

    def _after_move_status_damage(self, p: Pokemon) -> None:
        """Gen 1-2 (status_damage_timing = after_move): poison / burn, then Leech Seed, Nightmare and Curse
        damage right after the Pokemon's own move (Showdown's AfterMoveSelf), unless the foe fainted."""
        if self.rules["status_damage_timing"] != "after_move" or p.fainted or not p.is_active:
            return
        foe = p.foe
        if foe is None or foe.fainted:
            return
        rd = p.volatiles.get("residualdmg")
        if rd is not None and p.status in AFTER_MOVE_STATUSES:
            rd["counter"] += 1                 # Showdown residualdmg.onAfterMoveSelf, priority 100: first
        if p.status in AFTER_MOVE_STATUSES:
            self._old_status_tick(p)
        for vid in AFTER_MOVE_VOLATILES:
            st = p.volatiles.get(vid)
            if st is not None and not p.fainted:
                CONDITIONS[vid]["on_residual"](self, p, st)

    def _after_switch_in_status_damage(self, p: Pokemon | None) -> None:
        """Gen 1-2: a poisoned or burned Pokemon takes its status damage right after switching in
        (a switch is its action for the turn). Not for replacements of fainted Pokemon or Roar targets."""
        if p is None or p.fainted or self.rules["status_damage_timing"] != "after_move":
            return
        if p.status not in ("brn", "psn", "tox"):
            return
        rd = p.volatiles.get("residualdmg")
        gen1 = self.rules["poison_damage"] == "sixteenth"

        def status_part():
            if p.fainted or p.status not in ("brn", "psn", "tox"):
                return
            if gen1 or rd is None:
                # gen 1: a flat 1/16 on entry; gen 2 without a Toxic counter: 1/8
                self._old_status_tick(p, entry=True)
            else:
                self.damage(p, max(1, (p.maxhp // 16) * rd["counter"]), effect=p.status)

        def counter_part():
            if rd is not None and p.status in ("brn", "psn", "tox"):
                rd["counter"] += 1
        # both are AfterSwitchInSelf handlers without priority: Showdown orders them by creation (effectOrder)
        if rd is not None and rd.get("order", 0) < p.status_state.get("order", 0):
            counter_part()
            status_part()
        else:
            status_part()
            counter_part()

    def _old_status_tick(self, p: Pokemon, entry: bool = False) -> None:
        """Gen 1-2 poison / burn / Toxic damage (Showdown gen 1-2 conditions with the residualdmg counter)."""
        rd = p.volatiles.get("residualdmg")
        sixteenth = max(1, p.maxhp // 16)
        if p.status == "tox":
            # without a residualdmg counter (a gen 3 switch-in reset under after-move timing) the stage counts up
            # itself, or a reset Toxic would deal 1/16 x 0 forever
            counter = rd["counter"] if rd is not None else min(15, p.status_state.get("stage", 0) + 1)
            p.status_state["stage"] = counter
            self.damage(p, sixteenth * counter, effect="tox")
            return
        rule = self.rules["burn_damage" if p.status == "brn" else "poison_damage"]
        if rule == "sixteenth":       # gen 1: 1/16 times the retained Toxic counter (1 without one)
            counter = 1 if entry or rd is None else rd["counter"]
            if sixteenth * counter:
                self.damage(p, sixteenth * counter, effect=p.status)
        elif rd is not None and not entry:   # gen 2 residualdmg(): the retained counter applies to psn / brn
            self.damage(p, max(1, (p.maxhp // 16) * rd["counter"]), effect=p.status)
        else:
            self.damage(p, max(1, p.maxhp // 8), effect=p.status)

    def _deduct_pp(self, p: Pokemon, slot, move: Move | None = None) -> None:
        """The move's own PP (Showdown runMove). Pressure is charged in :meth:`use_move` once the move's final
        target is known (non-Ghost Curse targets itself, Sleep Talk pays for the move it calls)."""
        if self.rules["partial_trap"] == "gen1_skip":
            # Showdown gen 1 deductPP: PP is 6 bits (trunc(pp, 6)), so a move forced at 0 PP (a partial trap renewed
            # on the newcomer) underflows to 63 (wide observe pass, gen1ubers case 1000065)
            slot.pp = (slot.pp - 1) % 64
            return
        slot.pp = max(0, slot.pp - 1)

    def _pressure_extra(self, user: Pokemon, move) -> int:
        """Showdown getMoveTargets 'pressure targets': the foe for moves aimed at it or at the whole field
        (weather, Haze, Perish Song), nobody for moves on the user or its own side, and for moves on the
        foe's side only with the ``mustpressure`` flag (Spikes)."""
        foe = user.foe
        if foe is None or foe.fainted or foe.hp <= 0:
            return 0
        if not move.has_flag("mustpressure") and (move.target == "foeSide" or move.target in PRESSURE_EXEMPT_TARGETS):
            return 0
        extra = 0
        for fn, st in self._handlers(foe, "on_deduct_pp"):
            extra += fn(self, foe, st, move, user) or 0
        return extra

    def _before_move(self, p: Pokemon, move: Move) -> bool:
        """Sleep / freeze / flinch / paralysis / Truant / Taunt checks. Returns False if the move is cancelled."""
        if p.status == "slp":
            st = p.status_state
            rule = self.rules["sleep_rule"]
            st["time"] = st.get("time", 1) - (2 if p.has_ability("earlybird") else 1)
            if st["time"] <= 0:
                self.cure_status(p)
                if rule == "gen1":
                    return False           # gen 1: the waking turn is lost (gen 2-3: the Pokemon acts)
            else:
                self.log(f"{p.name} is fast asleep.")
                if rule == "gen3":         # Showdown gen 3 skippedTime: Sleep Talk turns, returned on switch-in
                    st["skipped"] = st.get("skipped", 0) + 1 if move.sleep_usable else 0
                if rule == "gen1" or not move.sleep_usable:
                    return False
        if p.status == "frz":
            rule = self.rules["freeze_rule"]
            # gen 3: 20% to thaw when trying to move; gen 2: 25/256 at the end of the turn instead (see conditions._frz_residual)
            thawed = move.has_flag("defrost") or (rule == "thaw_20" and self.rng.chance(1, 5))
            if thawed:
                self.cure_status(p)
            else:
                self.log(f"{p.name} is frozen solid!")
                return False
        r = self.run_try(p, "on_before_move", move)   # Truant
        if r is False:
            return False
        if "flinch" in p.volatiles:
            p.volatiles.pop("flinch")
            self.log(f"{p.name} flinched and couldn't move!")
            return False
        trap = p.volatiles.get("partiallytrapped")
        if trap is not None and self.rules["partial_trap"] == "gen1_skip":
            # Showdown gen 1 partiallytrapped (onBeforeMovePriority 9): no move while the 2-turn volatile lasts,
            # even after the trapper has left
            self.log(f"{p.name} can't move!")
            return False
        foe = p.foe
        # Imprison (Showdown onFoeBeforeMove, priority 4): before confusion and paralysis
        if foe is not None and not foe.fainted and "imprison" in foe.volatiles and move.id != "struggle" \
                and foe.shares_move(move.id):
            self.log(f"{p.name} can't use the sealed {move.name}!")
            return False
        if "confusion" in p.volatiles:
            st = p.volatiles["confusion"]
            st["time"] = st.get("time", 1) - 1
            if st["time"] <= 0:
                p.volatiles.pop("confusion")
                self.log(f"{p.name} snapped out of its confusion!")
            else:
                self.log(f"{p.name} is confused!")
                # Showdown: randomChance(1, 2) means it acts normally; the other half it hurts itself
                if not self.rng.chance(1, 2):
                    self.log(f"{p.name} hurt itself in its confusion!")
                    formula = self.rules["damage_formula"]
                    if self.rules["partial_trap"] == "gen1_skip":
                        p.volatiles.pop("partialtrappinglock", None)
                    if formula == "gen1":
                        # Showdown gen 1: plain formula with the current stats, no roll, direct damage
                        dmg = ((2 * p.level) // 5 + 2) * self.old_stat(p, "atk") * 40 // self.old_stat(p, "def") // 50 + 2
                        if self.rules["counter_rule"] == "gen1":
                            self.last_damage = dmg       # gen 1: confusion damage can be Countered
                        self.direct_damage(p, dmg)
                    elif formula == "gen2":
                        # Showdown gen 2: getDamage(pokemon, pokemon, 40 BP typeless, no variance), Explosion's
                        # Defense halving included, direct damage
                        dmg = self._old_damage(p, p, None, 40, False, variance=False,
                                               selfdestruct=bool(move.selfdestruct))
                        self.direct_damage(p, dmg)
                    else:
                        atk, df = max(1, p.stage_stat("atk")), max(1, p.stage_stat("def"))
                        base = (((2 * p.level) // 5 + 2) * 40 * atk // df) // 50 + 2
                        self.damage(p, max(1, self.rng.damage_roll(base)), effect="confusion")
                    return False
        if p.status == "par":
            num, den = (63, 256) if self.rules["full_paralysis"] == "63_256" else (1, 4)
            if self.rng.chance(num, den):
                self.log(f"{p.name} is paralyzed! It can't move!")
                if self.rules["partial_trap"] == "gen1_skip":
                    p.volatiles.pop("partialtrappinglock", None)   # gen 1: full paralysis ends the user's Wrap
                return False
        if "taunt" in p.volatiles and move.category == "Status":
            self.log(f"{p.name} can't use {move.name} after the taunt!")
            return False
        if move.id != "destinybond":
            p.volatiles.pop("destinybond", None)    # Showdown onBeforeMove, priority -1: after every other check
        return True

    def use_move(self, user: Pokemon, move_data: Move, source_effect: str | None = None, pressure_slot=None) -> bool:
        """Execute *move_data* for *user* against the foe (or self/field).  Returns success.

        *pressure_slot* is the move slot that pays Pressure's extra PP: the move's own slot, or the calling
        move's (Sleep Talk, Pursuit's interception).  None for locked continuations, which never pay it.
        """
        try:
            return self._use_move(user, move_data, source_effect, pressure_slot)
        finally:
            self._finish_pending_faints()

    def _use_move(self, user: Pokemon, move_data: Move, source_effect: str | None, pressure_slot) -> bool:
        move = ActiveMove(move_data, self.rules)
        move.source_effect = source_effect
        self.active_move = move
        if source_effect and source_effect not in ("pursuit", "lockedmove"):
            self.log(f"{user.name} used {move.name} (via {source_effect})!")
        hooks = move_hooks(move)
        hook = hooks.get("on_modify_move")
        if hook:
            hook(self, user, move)
        self.run_each(user, "on_modify_move", move)

        if move.target in ("self", "allySide", "allyTeam", "all", "foeSide"):
            target: Pokemon | None = user
        else:
            target = user.foe
            if target is None or target.fainted:
                self.log("But there was no target...")
                return False

        # Pressure (Showdown useMoveInner): judged on the final target, after ModifyMove
        if pressure_slot is not None:
            extra = self._pressure_extra(user, move)
            if extra:
                pressure_slot.pp = max(0, pressure_slot.pp - extra)

        # Damp blocks self-destruction for everyone on the field
        gen1_boom = move.selfdestruct == "always" and self.rules["substitute_rule"] == "gen1"
        if move.selfdestruct == "always":
            for q in self.actives():
                if self.run_try(q, "on_any_try_move", move, user) is False:
                    return False
            if not gen1_boom:
                # Showdown only queues this faint: the user's boosts (and Intimidate's drop) still count for the hit
                self.faint(user, effect=move, defer_reset=True)
        if (move.self_effect or {}).get("volatileStatus") == "partialtrappinglock" and target is not None \
                and target is not user and self.rules["partial_trap"] == "gen1_skip":
            target.volatiles.pop("mustrecharge", None)   # gen 1 wrap.onTryMove: negates Hyper Beam's recharge
        if self.rules["counter_rule"] == "gen1":
            user.side.last_used_move = move.id          # Showdown gen 1 side.lastEnemyMove
            if move.id not in GEN1_SKIP_LASTDAMAGE:
                self.last_damage = 0

        hook = hooks.get("on_try")
        if hook:
            r = hook(self, user, target, move)
            if r is False:
                return False
            if r in ("done", "charging"):
                return True

        if move.target == "all":
            result = self._hit_field(user, move, hooks)
        elif move.target == "foeSide":
            result = self._hit_side(user, user.side.foe, move)
        elif move.target == "allySide":
            result = self._hit_side(user, user.side, move)
        elif move.target in ("self", "allyTeam"):
            hook = hooks.get("on_try_hit")
            if hook and hook(self, user, user, move) is False:
                result = False
            else:
                result = self._move_hit(user, user, move, hooks)
        else:
            result = self._try_move_hit(target, user, move, hooks)
        if gen1_boom and not move.sub_broken and not user.fainted:
            self.faint(user, effect=move)   # gen 1: the user survives only if it broke a Substitute
        if user.hp <= 0 and not user.fainted:
            self.faint(user)
        if result is False:
            return False
        return True

    def _hit_field(self, user: Pokemon, move: ActiveMove, hooks) -> bool:
        if move.weather:
            if not self.set_weather(move.weather, source=user):
                self.log("But it failed!")
                return False
            return True
        hook = hooks.get("on_hit_field")
        if hook:
            return hook(self, user, move) is not False
        return False

    def _hit_side(self, user: Pokemon, side: Side, move: ActiveMove) -> bool:
        sid = move.side_condition
        if not sid:
            return False
        spec = dict(SIDE_CONDITIONS.get(sid, {}))
        if sid == "spikes":
            spec["max_layers"] = self.rules["spikes_layers"]
            if spec["max_layers"] == 0:
                self.log("But it failed!")
                return False
        st = side.conditions.get(sid)
        if st is not None:
            if "max_layers" in spec and st["layers"] < spec["max_layers"]:
                st["layers"] += 1
                self.log(f"Spikes were scattered around {side.name}'s team! ({st['layers']} layers)")
                return True
            self.log("But it failed!")
            return False
        st = {"source": user}
        if "max_layers" in spec:
            st["layers"] = 1
        if spec.get("duration"):
            st["duration"] = spec["duration"]
        side.conditions[sid] = st
        self.log(f"{move.name} took effect on {side.name}'s side!")
        return True

    def remove_side_condition(self, side: Side, sid: str) -> None:
        side.conditions.pop(sid, None)

    def _try_move_hit(self, target: Pokemon, user: Pokemon, move: ActiveMove, hooks) -> int | bool:
        # Protect
        if target is not user and "protect" in target.volatiles and move.has_flag("protect"):
            self.log(f"{target.name} protected itself!")
            return False
        # immunity (type / Levitate / move-specific)
        ignore_imm = move.ignore_immunity if move.ignore_immunity is not None else move.category == "Status"
        immune = False
        if not ignore_imm:
            if self.dex.type_immune(move.type, target.types):
                immune = True
            elif self.run_immunity(target, move.type) is False:
                immune = True
        hook = hooks.get("on_try_immunity")
        if hook and hook(self, user, target, move) is False:
            immune = True
        if target is not user and move.has_flag("powder") and self.rules["status_immunities"] == "modern" \
                and target.has_type("Grass"):
            immune = True       # gen 6+: powder moves fail against Grass types
        # accuracy
        acc = move.accuracy
        acc_rule = self.rules["accuracy_rule"]
        ptrap = target.volatiles.get("partiallytrapped")
        if ptrap is not None and ptrap.get("source") is user and self.rules["partial_trap"] == "gen1_skip":
            acc = True   # gen 1 partiallytrapped.onAccuracy: the trapper never misses the trapped Pokemon
        if move.status == "slp" and "mustrecharge" in target.volatiles and acc_rule == "gen1":
            acc = True   # gen 1: sleep moves always hit a recharging target
        if acc is not True and acc_rule == "percent":
            a = user.boosts["accuracy"]
            acc = acc * ACC_TABLE[a] if a > 0 else acc / ACC_TABLE[-a]
            e = target.boosts["evasion"]
            acc = acc / ACC_TABLE[e] if e > 0 else acc * ACC_TABLE[-e]
            acc = self.run_modify(target, "on_modify_accuracy", acc, user, move)
            hit = self.rng.chance(acc, 100)
        elif acc is not True:
            # gen 1-2 (Showdown tryMoveHit): accuracy out of 256, floor(acc * 255 / 100)
            acc = int(acc) * 255 // 100
            a, e = user.boosts["accuracy"], target.boosts["evasion"]
            if acc_rule == "gen2":
                acc *= GEN2_ACC_POS[a] if a > 0 else GEN2_ACC_NEG[-a]
                if e > 0:
                    acc *= GEN2_ACC_NEG[e]
                elif e < 0:
                    acc *= GEN2_ACC_POS[-e]
                acc = max(1, min(255, int(acc)))
                # Showdown gen 2 tryMoveHit: ModifyAccuracy (Sand Veil, when abilities are on) after the stage table
                acc = max(1, int(self.run_modify(target, "on_modify_accuracy", acc, user, move)))
                hit = acc == 255 or self.rng.chance(acc, 256)     # gen 2: 255 never misses
            else:
                acc = acc * GEN1_ACC_TABLE[a + 6] // 100
                acc = acc * GEN1_ACC_TABLE[-e + 6] // 100
                acc = max(1, min(255, acc))
                acc = max(1, int(self.run_modify(target, "on_modify_accuracy", acc, user, move)))
                hit = self.rng.chance(acc, 256)                   # gen 1: even 255/256 can miss
        else:
            hit = True
        if not hit:
            if self.rules["partial_trap"] == "gen1_skip":
                user.volatiles.pop("partialtrappinglock", None)    # gen 1: a miss ends the user's Wrap
            if self.rules["counter_rule"] == "gen1":
                self.last_damage = 0
            if immune:
                self.log(f"It doesn't affect {target.name}...")
            else:
                self.log(f"{user.name}'s attack missed!")
            return False
        r = self.run_try(target, "on_try_hit", move, user)   # Volt Absorb, Flash Fire, Sturdy
        if r is False or r == "absorbed":
            return False
        if immune:
            self.log(f"It doesn't affect {target.name}...")
            return False
        hook = hooks.get("on_try_hit")
        if hook and hook(self, user, target, move) is False:
            return False
        # Showdown tryMoveHit: every hit of a multi-hit move checks the Substitute again (once a hit breaks
        # it, the next ones reach the Pokemon); a hit on a Substitute counts as 0 damage
        can_hit_sub = target is not user and not move.has_flag("bypasssub")
        total = 0
        if move.multihit:
            hits = move.multihit
            if isinstance(hits, (tuple, list)):
                hits = tuple(hits)
                hits = self.rng.sample([2, 2, 2, 3, 3, 3, 4, 5]) if hits == (2, 5) else self.rng.randint(hits[0], hits[1])
            n = 0
            for _ in range(hits):
                if target.fainted or target.hp <= 0 or user.fainted or user.hp <= 0:
                    break
                if user.status == "slp" and not move.sleep_usable and move.source_effect != "sleeptalk":
                    break
                dmg = self._hit_once(target, user, move, hooks, can_hit_sub)
                if dmg is False:
                    break
                total += dmg or 0
                n += 1
                if move.sub_broken and self.rules["substitute_rule"] == "gen1":
                    break      # Showdown gen 1 tryMoveHit: the hit that breaks a Substitute ends the move (gen1ou 200862)
            if n == 0:
                return False
            self.log(f"Hit {n} time(s)!")
        else:
            dmg = self._hit_once(target, user, move, hooks, can_hit_sub)
            if dmg is False:
                return False
            total = dmg or 0
        move.total_damage = total
        if total and move.recoil:
            self._recoil(user, total, move)
        if total:
            target.last_attacked_by = {"source": user, "damage": total, "move": move.id}
        return total if move.category != "Status" else True

    def _hit_once(self, target: Pokemon, user: Pokemon, move: ActiveMove, hooks, can_hit_sub: bool) -> int | bool:
        """One hit: on the Substitute if there is one (0 damage to the Pokemon itself), else on the Pokemon."""
        if can_hit_sub and "substitute" in target.volatiles:
            rule = self.rules["substitute_rule"]
            if move.heal and move.category == "Status" and self.dex.move(move.id).category != "Status":
                # Present's heal is still a 0 BP physical hit to the gen 2-4 Substitutes: getDamage gives nothing, so
                # it fails -- silently in gen 2 (substitute.onTryPrimaryHit returns null), with -fail from gen 3 on
                if rule == "gen3":
                    self.log("But it failed!")
                return False
            if rule != "gen3" and move.category == "Status" and not move.damage and not hooks.get("damage"):
                # gen 1-2 Substitutes only block some status moves (Showdown gen 1 / gen 2 substitute)
                if rule == "gen2":
                    blocked = bool(move.status) or (bool(move.boosts) and move.id != "swagger") \
                        or (move.volatile_status == "confusion" and move.id != "swagger") or move.id in SUB_BLOCKED_GEN2
                else:
                    blocked = move.status in ("psn", "tox") or bool(move.boosts) \
                        or move.volatile_status == "confusion" or move.id in SUB_BLOCKED_GEN1
                if blocked:
                    self.log("But it failed!")
                    return False
                if move.id == "swagger" and rule == "gen2":
                    move.volatile_status = None          # the Attack boost goes through, the confusion does not
                return self._move_hit(target, user, move, hooks, is_multi=bool(move.multihit))
            if rule == "gen2" and move.drain:
                self.log(f"{user.name}'s attack missed!")   # gen 2: draining moves always miss a Substitute
                return False
            return False if self._hit_substitute(target, user, move, hooks) is False else 0
        return self._move_hit(target, user, move, hooks, is_multi=bool(move.multihit))

    def _hit_substitute(self, target: Pokemon, user: Pokemon, move: ActiveMove, hooks) -> int | bool:
        if move.category == "Status" and not move.damage and not hooks.get("damage"):
            self.log("But it failed!")
            return False
        dmg = self.get_damage(user, target, move, hooks)
        if dmg is None or dmg is False:
            self.log("But it failed!")
            return False
        rule = self.rules["substitute_rule"]
        if rule == "gen1" and move.multihit and getattr(move, "first_hit_damage", None) is not None:
            dmg = move.first_hit_damage            # gen 1: every hit deals the first hit's damage
        move.first_hit_damage = dmg
        dealt = self.damage_substitute(target, dmg, user, move)
        move.hit_substitute = True
        if rule == "gen1":
            # Showdown gen 1: uncapped damage; recoil, drain and confusion only if the Substitute survives
            if "substitute" in target.volatiles:
                if move.recoil:
                    self._recoil(user, dmg, move)
                if move.drain:
                    self.heal(user, max(1, dmg * move.drain[0] // move.drain[1]), effect="drain")
                for sec in move.secondaries:
                    if sec.get("volatileStatus") == "confusion" and (
                            "chance" not in sec or self.rng.chance(-(-sec["chance"] * 256 // 100) - 1, 256)):
                        self.add_volatile(target, "confusion", source=user, effect=move)
                self._apply_self_effects(user, move)    # gen 1: no self effects (recharge) if the doll broke
            if (move.self_effect or {}).get("volatileStatus") == "partialtrappinglock" and hooks.get("on_hit"):
                move.last_damage = dmg                     # the lock repeats the uncapped damage dealt to the doll
                hooks["on_hit"](self, user, target, move)   # ... but a trapping move still locks its user
        elif rule == "gen2":
            if move.recoil and dealt:
                self.damage(user, 1, source=user, effect="recoil")      # gen 2: a flat 1 HP of recoil
            self._apply_self_effects(user, move)
        else:
            if dealt and move.recoil:
                self._recoil(user, dealt, move)
            if dealt and move.drain:
                # Showdown's Substitute rounds drain up (a direct hit rounds it down)
                if self.heal(user, -(-dealt * move.drain[0] // move.drain[1]), effect="drain"):
                    self.log(f"{user.name} had its energy drained!")
            # Showdown spreadMoveHit with the target replaced by the Substitute: the move's self effects and the
            # self part of its secondaries still apply (Meteor Mash's boost, Hyper Beam's recharge); secondaries
            # aimed at the target roll but do nothing
            self._apply_self_effects(user, move)
            self._apply_secondaries(user, None, move)
        hook = hooks.get("on_after_hit")
        if hook and not user.fainted:
            hook(self, user, target, move, True)     # only effects that ignore the flag act (Rapid Spin)
        return dealt

    def damage_substitute(self, target: Pokemon, dmg: int, user: Pokemon, move: ActiveMove) -> int:
        sub = target.volatiles["substitute"]
        dealt = min(dmg, sub["hp"])
        sub["hp"] -= dealt
        if self.rules["counter_rule"] == "gen1":
            self.last_damage = dmg               # gen 1 tracks the uncapped damage
        if sub["hp"] <= 0:
            move.sub_broken = True
            target.volatiles.pop("substitute")
            self.log(f"{target.name}'s substitute faded!")
        else:
            self.log(f"The substitute took damage for {target.name}!")
        return dealt

    def _move_hit(self, target: Pokemon, user: Pokemon, move: ActiveMove, hooks, is_multi: bool = False) -> int | bool:
        """One hit on a real target (Showdown spreadMoveHit). Returns damage dealt (0 for status moves) or False."""
        dmg = 0
        did_something = False
        status_move = move.category == "Status"

        def fail() -> bool:
            # Showdown runMoveEffects: an "if it hits" self-KO move (Memento) faints its user whenever it reached
            # the target, even if its effect then failed (Clear Body blocking the drops)
            if move.selfdestruct == "ifHit":
                self.faint(user, effect=move)
            return False

        if not status_move or move.damage or hooks.get("damage"):
            dmg = self.get_damage(user, target, move, hooks)
            if dmg is False or dmg is None:
                self.log("But it failed!")
                return False
            dealt = self.damage(target, dmg, source=user, effect=move)
            move.last_damage = dealt if dealt is not False else 0   # Showdown gen 1 lastDamage (capped)
            if dealt is False:
                return False
            dmg = dealt
            did_something = True
            if dealt and move.drain and target is not user:
                self._drain(user, dealt, move)       # per hit, as Showdown's spreadDamage
        if move.boosts and not target.fainted:
            if self.boost(target, move.boosts, source=user, effect=move):
                did_something = True
                self._gen1_reapply_foe_drop(user)
            elif status_move:
                return fail()
        if move.heal:
            if self.rules["damage_formula"] == "gen2":   # Showdown gen 2 moveHit: Math.round
                amt = (2 * target.maxhp * move.heal[0] + move.heal[1]) // (2 * move.heal[1])
            else:
                amt = (target.maxhp * move.heal[0]) // move.heal[1]
            if not self.heal(target, amt, effect=move):
                self.log(f"{target.name}'s HP is full!")
                return fail()
            did_something = True
        if move.status:
            # gen 1 bug (Showdown gen 1 moveHit): a sleep move on a Pokemon that must recharge overrides its status
            force = move.status == "slp" and "mustrecharge" in target.volatiles and self.rules["sleep_rule"] == "gen1"
            if not self.set_status(target, move.status, source=user, effect=move, force=force):
                if status_move:
                    self._log_status_fail(target, move.status)
                    return fail()
            else:
                did_something = True
        if move.volatile_status and not hooks.get("manual_volatile"):
            if self.add_volatile(target, move.volatile_status, source=user, effect=move, **move.volatile_state):
                did_something = True
            elif status_move:
                self.log("But it failed!")
                return fail()
        if move.slot_condition:
            if move.slot_condition in target.side.slot_conditions:
                self.log("But it failed!")
                return fail()
            # gen 3-4 Wish heals half of the *recipient's* max HP, decided when it comes true (residual.py)
            target.side.slot_conditions[move.slot_condition] = {
                "duration": SLOT_CONDITIONS[move.slot_condition]["duration"], "source": user}
            self.log(f"{user.name} made a wish!")
            did_something = True
        hook = hooks.get("on_hit")
        if hook:
            if hook(self, user, target, move) is False:
                return fail()
            did_something = True
        if move.selfdestruct == "ifHit":
            self.faint(user, effect=move)
        # Showdown spreadMoveHit steps 4-6: self effects, then secondaries, then a forced switch
        self._apply_self_effects(user, move, target)
        self._apply_secondaries(user, target, move)
        if move.force_switch:
            if self.rules["phazing_last_only"] and any(q.kind in ("move", "switch") for q in self.queue):
                # gen 2 (Showdown roar / whirlwind onTryHit): only works as the last action of the turn
                self.log("But it failed!")
                return False
            if not self.force_switch(target):
                self.log("But it failed!")
                return False
            did_something = True
        if dmg and target is not user:
            self._after_damaging_hit(target, user, move, hooks, dmg)
        if status_move and not did_something:
            self.log("But it failed!")
            return False
        return dmg

    def _after_damaging_hit(self, target: Pokemon, user: Pokemon, move: ActiveMove, hooks, dealt: int) -> None:
        """Per-hit reactions to damage, in Showdown's gen <= 4 order: the move's AfterHit, then DamagingHit."""
        hook = hooks.get("on_after_hit")
        if hook and not user.fainted:
            hook(self, user, target, move, False)                    # Knock Off, Thief, Rapid Spin
        self.run_each(target, "on_damaging_hit", dealt, user, move)  # Poison Point, Effect Spore...
        if target.status == "frz" and not target.fainted:
            if self.rules["freeze_rule"] == "thaw_20":
                # gen 3: a damaging Fire-type move thaws the target (typed Hidden Power does not count as Fire)
                thaw = move.type == "Fire" and move.base_id != "hiddenpower" and move.category != "Status"
            else:
                # gen 1-2: only a move that can burn thaws it (Fire Spin does not)
                thaw = any(s.get("status") == "brn" for s in move.secondaries)
            if thaw:
                self.cure_status(target)

    def _apply_secondaries(self, user: Pokemon, target: Pokemon | None, move: ActiveMove) -> None:
        """*target* is None when the hit landed on a Substitute: only the self part of a secondary applies."""
        acc_rule = self.rules["accuracy_rule"]
        same_type = self.rules["same_type_status"]
        # gen 1-2: no secondary once the target fainted, not even a self boost. The roll is still made, so the
        # random stream (and every seeded benchmark game) is unchanged where this case does not occur.
        no_self_boost = target is not None and target.fainted and acc_rule in ("gen1", "gen2")
        for sec in move.secondaries:
            if target is not None and sec.get("status") and target.has_type(move.type) and (
                    (same_type == "par_brn_frz" and sec["status"] in ("par", "brn", "frz"))
                    or (same_type == "brn_frz" and sec["status"] in ("brn", "frz"))):
                continue   # gen 1-2: checked before the roll (Body Slam cannot paralyze Normal types in gen 1)
            if target is not None and sec.get("volatileStatus") == "flinch" and target.status in ("slp", "frz") \
                    and self.rules["no_flinch_sleeping_frozen"]:
                continue   # gen 2: a sleeping or frozen target cannot flinch
            raw = sec.get("chance")
            if raw is None:
                pass
            elif acc_rule == "gen2":
                if not self.rng.chance(int(raw * move.secondary_multiplier) * 255 // 100, 256):
                    continue
            elif acc_rule == "gen1":
                c = -(-int(raw * move.secondary_multiplier) * 256 // 100)
                if sec.get("volatileStatus") == "confusion":
                    c -= 1
                if not self.rng.chance(c, 256):
                    continue
            elif not self.rng.chance(raw * move.secondary_multiplier, 100):
                continue
            if "self" in sec:
                if sec["self"].get("boosts") and not user.fainted and not no_self_boost:
                    if self.boost(user, sec["self"]["boosts"], source=user, effect=move):
                        self._gen1_reapply_foe_drop(user)
                continue
            if target is None or target.fainted:
                continue
            if "onHit" in (sec.get("handlers") or []):
                hook = MOVES.get(move.id, {}).get("on_secondary_hit")
                if hook:
                    hook(self, user, target, move)
            if sec.get("status"):
                self.set_status(target, sec["status"], source=user, effect=move)
            if sec.get("volatileStatus"):
                self.add_volatile(target, sec["volatileStatus"], source=user, effect=move)
            if sec.get("boosts"):
                if self.boost(target, sec["boosts"], source=user, effect=move):
                    self._gen1_reapply_foe_drop(user)

    def _apply_self_effects(self, user: Pokemon, move: ActiveMove, target: Pokemon | None = None) -> None:
        se = move.self_effect
        if not se or user.fainted:
            return
        if se.get("boosts"):
            chance = se.get("chance")
            if chance is None or self.rng.chance(chance, 100):
                if self.boost(user, se["boosts"], source=user, effect=move):
                    self._gen1_reapply_foe_drop(user)
        if se.get("volatileStatus"):
            if se["volatileStatus"] == "mustrecharge" and target is not None and target.fainted \
                    and not self.rules["hyper_beam_recharge_on_ko"]:
                return   # gen 1: no recharge after a KO
            if se["volatileStatus"] == "partialtrappinglock":
                return   # created with its turn counter by the trapping move's on_hit hook (gen 1 rule only)
            self.add_volatile(user, se["volatileStatus"], source=user, effect=move)

    def _recoil(self, user: Pokemon, dealt: int, move: ActiveMove) -> None:
        # gen 1-4: rounded down, at least 1 (Showdown gen 4 applyRecoilDamage)
        amt = max(1, dealt * move.recoil[0] // move.recoil[1])
        # Rock Head blocks ordinary recoil but not Struggle's (Showdown rockhead: activeMove.id !== 'struggle')
        effect = "strugglerecoil" if move.id == "struggle" else "recoil"
        self.damage(user, amt, source=user, effect=effect)   # logged once: "<name> lost N HP from recoil"

    def _drain(self, user: Pokemon, dealt: int, move: ActiveMove) -> None:
        amt = max(1, dealt * move.drain[0] // move.drain[1])   # gen 1-4: rounded down, at least 1
        if self.heal(user, amt, effect="drain"):
            self.log(f"{user.name} had its energy drained!")

    # ------------------------------------------------------------------ damage formula (gen 3)
    def get_damage(self, user: Pokemon, target: Pokemon, move: ActiveMove, hooks=None) -> int | bool | None:
        hooks = hooks if hooks is not None else move_hooks(move)
        if hooks.get("damage"):
            return hooks["damage"](self, user, target, move)
        if self.rules["partial_trap"] == "gen1_skip" and move.type == "Normal" and target.has_type("Ghost") \
                and (move.self_effect or {}).get("volatileStatus") == "partialtrappinglock":
            return 0                             # gen 1: Wrap / Bind hit a Ghost for 0 (and still trap it)
        tl = user.volatiles.get("partialtrappinglock")
        if tl is not None and tl.get("locked") is target and tl.get("move") == move.id:
            return tl["damage"]                  # gen 1: a continuing Wrap repeats the first hit's damage
        if move.damage == "level":
            return user.level
        if isinstance(move.damage, int):
            return move.damage
        if move.category == "Status":
            return None
        bp = move.base_power
        if hooks.get("base_power"):
            bp = hooks["base_power"](self, user, target, move)
        if not bp:
            return None
        bp = max(1, int(bp))
        # critical hit (rule-dependent chance and what the crit ignores)
        crit_rule = self.rules["crit_rule"]
        high = move.crit_ratio >= 2
        if crit_rule == "gen1":
            # Showdown gen 1: floor(base Speed / 2), doubled (max 255), then halved for ordinary moves or
            # quadrupled (max 255) for high-crit ones, out of 256 (Tauros 55/256; Slash nearly always)
            num = min(255, max(1, (user.species.base_stats["spe"] // 2) * 2))
            num = min(255, max(1, num * 4)) if high else num // 2
            crit = num > 0 and self.rng.chance(num, 256)
        elif crit_rule == "gen2":
            crit = self.rng.chance(64 if high else 17, 256)
        else:
            stage = max(0, min(5, move.crit_ratio))
            crit = self.rng.chance(1, CRIT_CHANCE[stage]) if stage else False
        if crit and ABILITIES.get(target.ability, {}).get("blocks_crit"):
            crit = False
        move.crit = crit
        # BasePower event: the user's, the move's own and the target's modifiers form one chained multiplier
        fns = [(hooks["on_base_power"], user, None)] if hooks.get("on_base_power") else None
        bp = self.run_modify(user, "on_base_power", bp, move, target, extra=[(target, "on_foe_base_power")], fns=fns)
        bp = max(1, int(bp))
        if self.rules["damage_formula"] != "gen3":
            return self._old_damage(user, target, move, bp, crit)
        physical = move.category == "Physical"
        atk_stat, def_stat = ("atk", "def") if physical else ("spa", "spd")
        # which stat stages the crit ignores
        if crit and crit_rule == "gen1":
            ignore_atk_neg, ignore_def_pos, ignore_all = True, True, True
        elif crit and crit_rule == "gen2":
            ignore_all = user.boosts[atk_stat] <= target.boosts[def_stat]
            ignore_atk_neg = ignore_def_pos = ignore_all
        else:
            ignore_all = False
            ignore_atk_neg = ignore_def_pos = crit
        allies = getattr(move, "beatup_allies", None)
        if allies:
            # gen 3 Beat Up: this hit's party member's base Attack against the target's base Defense, replacing
            # every stage and modifier (Showdown's beatup condition handlers, priority -101)
            ally = allies.pop(0)
            self.log(f"{ally.name}'s attack!")
            attack, defense = ally.species.base_stats["atk"], target.species.base_stats["def"]
        else:
            if ignore_all:
                attack, defense = user.stats[atk_stat], target.stats[def_stat]
            else:
                attack = user.stage_stat(atk_stat, ignore_negative=ignore_atk_neg)
                defense = target.stage_stat(def_stat, ignore_positive=ignore_def_pos)
            attack = self.run_modify(user, "on_modify_" + atk_stat, attack, move, target,
                                     extra=[(target, "on_source_modify_" + atk_stat)])
            defense = self.run_modify(target, "on_modify_" + def_stat, defense, move, user,
                                      extra=[(user, "on_foe_modify_" + def_stat)])
            if def_stat == "spd" and self.sand_spdef_boosted(target):
                defense = modify(defense, 1.5)      # gen 4+: Rock types in a sandstorm (sand_spdef_boost)
        if move.id in ("explosion", "selfdestruct") and self.rules["explosion_halves_defense"]:
            defense = max(1, defense // 2)
        attack, defense = max(1, attack), max(1, defense)
        level = user.level
        base = (((2 * level) // 5 + 2) * bp * attack // defense) // 50
        # --- gen 3 modifyDamage
        if user.status == "brn" and physical and not ABILITIES.get(user.ability, {}).get("ignores_burn") \
                and self._status_penalty_applies(user) and not ignore_all:
            base = modify(base, 0.5)
        # ModifyDamagePhase1 (Showdown gen 3-4): Reflect / Light Screen and Flash Fire are one chained modifier
        phase1 = 4096
        screen = "reflect" if physical else "lightscreen"
        if screen in target.side.conditions and not crit and target is not user:
            phase1 = chain_modifiers(phase1, modifier_4096(0.5))
        if "flashfire" in user.volatiles and move.type == "Fire":
            phase1 = chain_modifiers(phase1, modifier_4096(1.5))
        if phase1 != 4096:
            base = apply_modifier(base, phase1)
        if self.field.weather:
            fn = WEATHERS[self.field.weather].get("on_modify_damage")
            if fn:
                r = fn(self, move, base)
                if r is not None:
                    base = r
        if physical and base == 0:
            base = 1
        base += 2
        if crit:
            # gen 1 crit multiplier is (2L+5)/(L+5); gen 2+ is x2
            base = modify(base, (2 * level + 5) / (level + 5) if crit_rule == "gen1" else 2)
            self.log("A critical hit!")
        if move.type != "???" and user.has_type(move.type):
            base = modify(base, 1.5)
        eff = self.dex.effectiveness(move.type, target.types)
        if eff > 0:
            self.log("It's super effective!")
            base <<= eff
        elif eff < 0:
            self.log("It's not very effective...")
            base >>= -eff
        base = self.rng.damage_roll(base)
        return max(1, base)

    def sand_spdef_boosted(self, target: Pokemon) -> bool:
        """Rule ``sand_spdef_boost``: a Rock type in a sandstorm has x1.5 Special Defense."""
        return bool(self.rules["sand_spdef_boost"] and self.field.weather == "sandstorm" and target.has_type("Rock"))

    def _old_damage(self, user: Pokemon, target: Pokemon, move: ActiveMove | None, bp: int, crit: bool,
                    variance: bool = True, selfdestruct: bool = False) -> int:
        """Showdown's gen 1 / gen 2 ``getDamage`` (``damage_formula`` = gen1 / gen2).  *move* None is the
        typeless 40 BP confusion self-hit."""
        gen1 = self.rules["damage_formula"] == "gen1"
        mtype = move.type if move is not None else "???"
        physical = move is None or move.category == "Physical"
        atk_stat, def_stat = ("atk", "def") if physical else ("spa", "spd")
        level = user.level
        allies = getattr(move, "beatup_allies", None) if move is not None else None
        if gen1:
            attack, defense = self.old_stat(user, atk_stat), self.old_stat(target, def_stat)
            screen = "reflect" if def_stat == "def" else "lightscreen"
            if screen in target.volatiles or screen in target.side.conditions:
                defense *= 2          # gen 1 screens are volatiles; a gen 2+ pool's side condition counts the same
            if crit:
                level *= 2
                attack, defense = user.stats[atk_stat], target.stats[def_stat]   # unmodified stats
            level &= 255
        else:
            unboosted = crit and user.boosts[atk_stat] <= target.boosts[def_stat]
            attack = self.old_stat(user, atk_stat, unboosted, noburn=unboosted)
            defense = self.old_stat(target, def_stat, unboosted)
            screen = "reflect" if def_stat == "def" else "lightscreen"
            if not unboosted and (screen in target.side.conditions or screen in target.volatiles):
                defense *= 2                                                      # (a gen 1 pool's screen is a volatile)
            if def_stat == "spd" and self.sand_spdef_boosted(target):
                defense = defense * 3 // 2          # sand_spdef_boost
        if allies:
            ally = allies.pop(0)
            self.log(f"{ally.name}'s attack!")
            level = ally.level if not gen1 else level
            attack, defense = ally.species.base_stats["atk"], target.species.base_stats["def"]
        if crit and move is not None:
            self.log("A critical hit!")
        if not gen1 and move is not None and move.id == "present":
            # Showdown gen 2 Present glitch: Attack 10, Defense = index of the attacker's last type, level = index
            # of the defender's last type
            attack = 10
            defense = PRESENT_TYPE_INDEX.get(user.types[-1], 0) or 1
            level = PRESENT_TYPE_INDEX.get(target.types[-1], 0) or 1
        if attack >= 256 or defense >= 256:
            attack = max(1, (attack // 4) & 255)
            defense = max(1, (defense // 4) & 255)
        if (selfdestruct or (move is not None and move.selfdestruct)) and def_stat == "def" \
                and self.rules["explosion_halves_defense"]:
            defense = max(1, defense // 2)
        damage = ((level * 2) // 5 + 2) * bp * attack // defense
        if gen1:
            damage = min(997, damage // 50) + 2
        else:
            damage //= 50
            if crit:
                damage *= 2
            boost_type = GEN2_TYPE_ITEMS.get(user.item or "")
            if boost_type is not None and boost_type == mtype:
                damage = int(damage * 1.1)      # Showdown gen 2 type items: ModifyDamage x1.1, floored
            damage = max(1, min(997, damage)) + 2
            w = self.field.weather
            if (mtype == "Water" and w == "raindance") or (mtype == "Fire" and w == "sunnyday"):
                damage = damage * 3 // 2
            elif ((mtype == "Fire" or (move is not None and move.id == "solarbeam")) and w == "raindance") or \
                    (mtype == "Water" and w == "sunnyday"):
                damage //= 2
        if mtype != "???" and user.has_type(mtype):
            damage += damage // 2
        if mtype != "???":
            if gen1:
                for t in target.types:
                    e = self.dex.effectiveness(mtype, [t])
                    if e > 0:
                        damage = damage * 20 // 10
                    elif e < 0:
                        damage = damage * 5 // 10
                eff = self.dex.effectiveness(mtype, target.types)
            else:
                eff = self.dex.effectiveness(mtype, target.types)
                if eff > 0:
                    damage *= 2 if eff == 1 else 4
                elif eff < 0:
                    damage = damage // 2 if eff == -1 else damage // 4
            if eff > 0:
                self.log("It's super effective!")
            elif eff < 0:
                self.log("It's not very effective...")
        if gen1 and damage == 0:
            return 0
        if damage > 1 and variance:
            damage = damage * self.rng.range(217, 256) // 255
        return max(1, damage)

    # ------------------------------------------------------------------ HP changes
    def damage(self, target: Pokemon, amount: int, source: Pokemon | None = None, effect: Any = None) -> int | bool:
        if target.fainted:
            return False
        amount = int(amount)
        if amount > 0:
            amount = max(1, amount)
        amount = self.run_modify(target, "on_damage", amount, source, effect)   # Focus Band, Endure, Rock Head
        if "endure" in target.volatiles and self.is_move_effect(effect) and amount >= target.hp:
            amount = target.hp - 1
            self.log(f"{target.name} endured the hit!")
        if amount <= 0:
            return 0
        if self.rules["counter_rule"] == "gen1" and self.is_move_effect(effect):
            self.last_damage = min(amount, target.hp)   # gen 1 moveHit caps the damage at the target's HP first
        amount = min(amount, target.hp)
        target.hp -= amount
        if self.is_move_effect(effect):
            self.log(f"{target.name} lost {amount} HP ({target.hp}/{target.maxhp})")
            if source is not None and source is not target:
                target.hurt_this_turn = True
                target.damage_taken_this_turn.append({"source": source, "damage": amount, "category": effect.category,
                                                      "base_id": effect.base_id, "type": effect.type, "move": effect.id})
        else:
            self.log(f"{target.name} lost {amount} HP from {effect} ({target.hp}/{target.maxhp})")
        if target.hp <= 0:
            self.faint(target, source=source, effect=effect)
        else:
            self.update(target)   # HP-threshold items (Gold Berry, Berry) react immediately
        return amount

    def direct_damage(self, target: Pokemon, amount: int) -> None:
        """HP cost that bypasses Focus Band / Endure (Substitute, Curse, Pain Split)."""
        amount = max(1, min(int(amount), target.hp))
        target.hp -= amount
        self.log(f"{target.name} lost {amount} HP ({target.hp}/{target.maxhp})")
        if target.hp <= 0:
            self.faint(target)

    def set_hp(self, target: Pokemon, hp: int) -> None:
        target.hp = max(0, min(target.maxhp, int(hp)))
        if target.hp == 0:
            self.faint(target)

    def heal(self, target: Pokemon, amount: int, effect: Any = None) -> int:
        if target.fainted or target.hp >= target.maxhp:
            return 0
        amount = int(amount)
        if amount <= 0:
            return 0
        amount = min(amount, target.maxhp - target.hp)
        target.hp += amount
        self.log(f"{target.name} restored {amount} HP ({target.hp}/{target.maxhp})")
        return amount

    def faint(self, p: Pokemon, source: Pokemon | None = None, effect: Any = None, defer_reset: bool = False) -> None:
        """Knock *p* out.  With *defer_reset* (Explosion / Self-Destruct) the user is out at once but keeps
        its boosts and volatiles until its move ends: Showdown only queues that faint before the hit."""
        if p.fainted:
            return
        p.hp = 0
        p.fainted = True
        self.last_faint = (p, effect)
        self.log(f"{p.name} fainted!")
        if "destinybond" in p.volatiles and self.is_move_effect(effect) and source is not None \
                and source.side is not p.side and not source.fainted:
            self.log(f"{p.name} took {source.name} down with it!")
            self.faint(source, effect="destinybond")
        self._release_links(p)
        if defer_reset:
            self._pending_faint_reset.append(p)
        else:
            p.volatiles = {}
            p.boosts = {k: 0 for k in p.boosts}

    def _finish_pending_faints(self) -> None:
        while self._pending_faint_reset:
            p = self._pending_faint_reset.pop()
            p.volatiles = {}
            p.boosts = {k: 0 for k in p.boosts}

    def eat_item(self, p: Pokemon) -> None:
        if p.item:
            self.log(f"{p.name} ate its {self.dex.items[p.item].name if p.item in self.dex.items else p.item}!")
            p.item_consumed = p.item
            p.revealed_item = True
            p.item = None

    # ------------------------------------------------------------------ boosts / status / volatiles
    def boost(self, target: Pokemon, boosts: dict[str, int], source: Pokemon | None = None, effect: Any = None) -> bool:
        if target.fainted or target.hp <= 0:
            return False
        boosts = dict(boosts)
        direction = {s: d for s, d in boosts.items()}
        if not self.gen1_mod_stats():
            # Showdown boost() caps the change (getCappedBoost) *before* the TryBoost event, so Clear Body / Keen Eye
            # see a drop on a stat already at -6 as 0 and stay silent (differential gen3ou case 1701359)
            boosts = {s: max(-6, min(6, target.boosts[s] + d)) - target.boosts[s] for s, d in boosts.items() if d}
        if source is not None and source is not target:
            boosts = self.run_modify(target, "on_try_boost", boosts, source, effect)
        if self.gen1_mod_stats():
            return self._boost_gen1(target, boosts)
        changed = False
        old_rules = self.rules["damage_formula"] != "gen3"
        for stat, delta in boosts.items():
            if not delta:
                self.log(f"{target.name}'s {stat} won't go any {'higher' if direction[stat] > 0 else 'lower'}!")
                continue
            if old_rules and delta > 0 and stat not in ("accuracy", "evasion") \
                    and self.old_stat(target, stat, noburn=True) == 999:
                # gen 1-2 (Showdown boostBy): a stat already at 999 cannot be raised further
                self.log(f"{target.name}'s {stat} won't go any higher!")
                continue
            cur = target.boosts[stat]
            new = max(-6, min(6, cur + delta))
            if new != cur:
                target.boosts[stat] = new
                changed = True
                self.log(f"{target.name}'s {stat} {'rose' if delta > 0 else 'fell'} to {new:+d}")
            else:
                self.log(f"{target.name}'s {stat} won't go any {'higher' if delta > 0 else 'lower'}!")
        if changed and self.rules["status_stat_glitch"]:
            target.status_penalty = False   # gen 1: paralysis / burn drop is recalculated away
        return changed

    # ---------------------------------------------------------------- gen 1 modified stats
    def gen1_mod_stats(self) -> bool:
        """Showdown gen 1 keeps a stored 'modified stat' per stat (damage_formula gen1 + the stat glitch)."""
        return self.rules["damage_formula"] == "gen1" and self.rules["status_stat_glitch"]

    @staticmethod
    def _mod_stat(p: Pokemon, stat: str, factor: float) -> None:
        p.mod_stats[stat] = max(1, math.floor(p.mod_stats[stat] * factor))

    def reset_mod_stats(self, p: Pokemon) -> None:
        """Showdown gen 1 setSpecies: modified stats back to the stored stats, then the paralysis / burn drops."""
        p.mod_stats = {k: p.stats[k] for k in ("atk", "def", "spa", "spd", "spe")}
        if p.status == "par":
            self._mod_stat(p, "spe", 1 / self.par_divisor())
        elif p.status == "brn":
            self._mod_stat(p, "atk", 0.5)

    def _gen1_reapply_foe_drop(self, user: Pokemon) -> None:
        """Gen 1 glitch (Showdown gen 1 moveHit): every stat change made by a move (primary, secondary or self)
        re-applies the paralysis / burn drop of the move user's opponent, stacking it."""
        foe = user.foe
        if self.gen1_mod_stats() and foe is not None and not foe.fainted and foe.status in ("par", "brn"):
            self._mod_stat(foe, "spe" if foe.status == "par" else "atk", 1 / self.par_divisor() if foe.status == "par" else 0.5)

    def recompute_mod_stats(self, p: Pokemon, status_drop: bool = True) -> None:
        """Modified stats rebuilt from the current stages and status (no glitch history): for positions set up by
        hand (tests, the verifier's public battle).  *status_drop* False models a drop already recalculated away."""
        self.reset_mod_stats(p)
        if not status_drop:
            p.mod_stats = {k: p.stats[k] for k in p.mod_stats}
        for stat in p.mod_stats:
            b = p.boosts[stat]
            if b:
                p.mod_stats[stat] = p.stats[stat]
                self._mod_stat(p, stat, (1, 1.5, 2, 2.5, 3, 3.5, 4)[b] if b > 0 else (100, 66, 50, 40, 33, 28, 25)[-b] / 100)
                p.mod_stats[stat] = min(999, p.mod_stats[stat])

    def _boost_gen1(self, target: Pokemon, boosts: dict[str, int]) -> bool:
        """Showdown gen 1 boostBy: recompute the modified stat from the stored stat (dropping any paralysis /
        burn penalty on it); a stat at 999 (or 1) cannot move and gives the stage back."""
        changed: bool | int = False
        success = False
        for stat, delta in boosts.items():
            if not delta or (delta > 0 and target.boosts[stat] >= 6) or (delta < 0 and target.boosts[stat] <= -6):
                self.log(f"{target.name}'s {stat} won't go any {'higher' if delta > 0 else 'lower'}!")
                continue
            if stat in ("accuracy", "evasion"):
                target.boosts[stat] = max(-6, min(6, target.boosts[stat] + delta))
                changed = success = True
                continue
            if (delta > 0 and target.mod_stats[stat] == 999) or (delta < 0 and target.mod_stats[stat] == 1):
                target.boosts[stat] = max(-6, min(6, target.boosts[stat] + delta)) + (-1 if delta > 0 else 1)
                changed = 0
            else:
                target.boosts[stat] = max(-6, min(6, target.boosts[stat] + delta))
                changed = success = True
            if changed:
                b = target.boosts[stat]
                target.mod_stats[stat] = target.stats[stat]
                if b >= 0:
                    self._mod_stat(target, stat, (1, 1.5, 2, 2.5, 3, 3.5, 4)[b])
                else:
                    self._mod_stat(target, stat, (100, 66, 50, 40, 33, 28, 25)[-b] / 100)
                if delta > 0 and target.mod_stats[stat] > 999:
                    target.mod_stats[stat] = 999
            self.log(f"{target.name}'s {stat} {'rose' if delta > 0 else 'fell'} to {target.boosts[stat]:+d}")
        return success   # Showdown gen 1 battle.boost: a stat stuck at 999 / 1 is not a success (the move fails)

    def set_status(self, target: Pokemon, status: str, source: Pokemon | None = None, effect: Any = None,
                   force: bool = False) -> bool:
        if target.fainted or target.hp <= 0 or (target.status and not force) or target.status == status:
            return False
        if self.dex.status_immune_by_type(status, [t for t in target.types if not (
                self.rules["gen2_status_immunities"] and GEN2_NO_STATUS_IMMUNITY.get(status) == t)]):
            return False
        if status == "par" and self.rules["status_immunities"] == "modern" and target.has_type("Electric"):
            return False        # gen 6+: Electric types cannot be paralysed (any source)
        if status == "frz" and self.field.weather == "sunnyday":
            return False
        if self.run_try(target, "on_set_status", status, source, effect) is False:
            return False
        if self.run_immunity(target, status) is False:
            return False
        # Sleep/Freeze Clause Mod (Showdown onSetStatus): any status the foe inflicts, by move *or ability*
        # (Effect Spore), is blocked while one of the team is already asleep/frozen by the foe (Rest does not count)
        from_foe = source is not None and source.side is not target.side
        if from_foe and status == "slp" and self.sleep_clause and any(
                m.status == "slp" and not m.fainted and not m.status_state.get("self_inflicted") for m in target.side.team):
            self.log("Sleep Clause Mod activated.")
            return False
        if from_foe and status == "frz" and self.freeze_clause and any(
                m.status == "frz" and not m.fainted for m in target.side.team):
            self.log("Freeze Clause Mod activated.")
            return False
        target.status = status
        target.status_penalty = True
        self._effect_order += 1
        self_inflicted = source is not None and source.side is target.side
        if status == "slp":
            rule = self.rules["sleep_rule"]
            time = self.rng.range(*SLEEP_TURNS.get(rule, SLEEP_TURNS["gen3"]))
            # "start": the drawn length, so the turns already slept (public) can be told from the turns left (hidden)
            target.status_state = {"time": time, "self_inflicted": self_inflicted, "skipped": 0, "start": time}
            target.volatiles.pop("nightmare", None)         # Showdown slp.onStart
            if rule == "gen1":
                target.volatiles.pop("mustrecharge", None)   # gen 1: falling asleep cancels a pending recharge
        elif status == "tox":
            target.status_state = {"stage": 0}
            if self.rules["status_damage_timing"] == "after_move":
                # gen 1-2 (Showdown tox.onStart): the Toxic counter lives in a residualdmg volatile, which outlasts
                # the status (Rest, Heal Bell), applies to later poison / burn and is passed by Baton Pass
                rd = target.volatiles.setdefault("residualdmg", {"order": self._effect_order + 0.5})
                rd["counter"] = 0
        else:
            target.status_state = {}
        target.status_state["order"] = self._effect_order
        self.log(f"{target.name} {STATUS_NAMES[status]}!")
        if self.gen1_mod_stats() and status in ("par", "brn"):
            self._mod_stat(target, "spe" if status == "par" else "atk", 1 / self.par_divisor() if status == "par" else 0.5)
        self.run_each(target, "on_after_set_status", status, source, effect)   # Synchronize
        self._status_update(target)                                              # Lum / Chesto
        return True

    def _status_update(self, p: Pokemon) -> None:
        """Item / ability reactions to a new status or confusion: at once outside an action, else when it ends."""
        if not self._defer_updates:
            self.update(p)
        elif p not in self._pending_updates:
            self._pending_updates.append(p)

    def _flush_updates(self) -> None:
        """Showdown eachEvent('Update') at the end of an action, for the Pokemon whose reaction waited (fastest
        first; a Pokemon that has left the field since reacts on its next entry, as in Showdown)."""
        pending, self._pending_updates = self._pending_updates, []
        if len(pending) > 1:
            pending = self.speed_sort(pending, lambda q: -self.action_speed(q))
        for p in pending:
            if p.is_active and not p.fainted:
                self.update(p)

    def _log_status_fail(self, target: Pokemon, status: str) -> None:
        if target.status:
            self.log(f"{target.name} is already {STATUS_NAMES[target.status]}!")
        else:
            self.log(f"It doesn't affect {target.name}...")

    def cure_status(self, target: Pokemon, silent: bool = False) -> None:
        if not target.status:
            return
        old = target.status
        target.status = None
        target.status_state = {}
        if old == "slp":
            target.volatiles.pop("nightmare", None)     # Nightmare ends when the Pokemon wakes up
        if not silent:
            self.log(f"{target.name} was cured of {old}!" if old not in ("slp", "frz") else
                     f"{target.name} {'woke up' if old == 'slp' else 'thawed out'}!")

    def add_volatile(self, target: Pokemon, vid: str, source: Pokemon | None = None, effect: Any = None, **state) -> bool:
        if target.fainted or target.hp <= 0 or vid in target.volatiles:
            return False
        if self.run_try(target, "on_try_add_volatile", vid, source) is False:
            return False
        cond = CONDITIONS.get(vid, {})
        st: dict = {"source": source, **state}
        dur = cond.get("duration")
        if callable(dur):
            dur = dur(self, target, source)
        if dur:
            st["duration"] = dur
            if vid in ("encore", "partiallytrapped"):
                st["start"] = dur            # drawn length: the turns elapsed are public, the turns left are not
        if vid == "confusion":
            st["time"] = st["start"] = self.rng.range(*CONFUSION_TURNS)   # 1-4 turns (decremented before each move)
        target.volatiles[vid] = st
        if vid not in SILENT_VOLATILES:
            self.log(f"{target.name} is now affected by {vid}")
        if vid == "confusion":
            self._status_update(target)   # Showdown eachEvent('Update'): Lum / Miracle Berry, at the action's end
        if vid == "flinch" and not self.rules["hyper_beam_recharge_on_ko"]:
            target.volatiles.pop("mustrecharge", None)   # gen 1 flinch.onStart: the recharge is skipped
        return True

    def update(self, p: Pokemon) -> None:
        """Immediate item/ability reactions (Lum, Chesto, Immunity...)."""
        if not p.fainted:
            self.run_each(p, "on_update")

    def set_weather(self, weather: str, source: Pokemon | None = None, indefinite: bool = False) -> bool:
        rule = self.rules["weather"]
        if rule == "none" or (indefinite and rule != "moves_and_abilities"):
            return False
        if indefinite and self.rules["ability_weather_turns"] == "five":
            # gen 6+: a weather started by an ability lasts 5 turns like a weather move's, and cannot extend or
            # restart the same weather that is already up
            if self.field.weather == weather:
                return False
            indefinite = False
        if self.field.weather == weather:
            # Showdown Field.setWeather: gen 3-5 an ability makes a move-set weather of the same kind permanent;
            # gen 2 a weather move restarts the same weather's timer (except Sandstorm)
            if indefinite and self.field.weather_turns is not None:
                self.field.weather_turns = None
                return True
            if not indefinite and rule == "moves_only" and weather != "sandstorm":
                self.field.weather_turns = 5
                self.log(f"{WEATHERS[weather]['name']} continues!")
                return True
            return False
        self.field.weather = weather
        self.field.weather_turns = None if indefinite else 5
        self.field.weather_source = source.name if source else None
        self.log(f"{WEATHERS[weather]['name']} started!")
        return True

    def clear_weather(self) -> None:
        if self.field.weather:
            self.log(f"{WEATHERS[self.field.weather]['name']} stopped.")
        self.field.weather = None
        self.field.weather_turns = None

    # ------------------------------------------------------------------ end of turn
    def _residual(self) -> None:
        """End-of-turn effects in Showdown order (see engine/residual.py)."""
        run_residual(self)

    def _by_speed(self) -> list[Pokemon]:
        ps = [s.active for s in self.sides if s.active is not None and not s.active.fainted]
        ps.sort(key=lambda p: -self.action_speed(p))
        return ps

    # ------------------------------------------------------------------ introspection
    def summary(self) -> str:
        lines = [f"Turn {self.turn} phase={self.phase} weather={self.field.weather}"]
        for side in self.sides:
            lines.append(f"{side.name}: " + ", ".join(
                f"{p.name}{'*' if p is side.active else ''} {p.hp}/{p.maxhp}{' ' + p.status if p.status else ''}"
                for p in side.team))
        return "\n".join(lines)
