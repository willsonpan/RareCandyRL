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
from dataclasses import dataclass, field
from typing import Any

from .actions import Action, Request
from .bag import BAG_ITEMS, bag_targets, use_bag_item
from .dex import Dex, Move
from .effects import ABILITIES, CONDITIONS, ITEMS, MOVES, SIDE_CONDITIONS, WEATHERS
from .effects.conditions import SLOT_CONDITIONS, STATUSES
from .residual import AFTER_MOVE_STATUSES, AFTER_MOVE_VOLATILES, run_residual
from .rng import BattleRNG
from .rules import Rules
from .state import Field, Pokemon, PokemonSet, Side
from .stats import ACC_TABLE, modify

CRIT_CHANCE = (0, 16, 8, 4, 3, 2)      # 1/x by crit stage (gen 3)
FOE_TARGETS = {"normal", "any", "allAdjacent", "allAdjacentFoes", "randomNormal", "scripted", "adjacentFoe"}
STATUS_NAMES = {"brn": "burned", "par": "paralyzed", "psn": "poisoned", "tox": "badly poisoned",
                "slp": "fell asleep", "frz": "frozen solid"}
SILENT_VOLATILES = {"flinch", "mustrecharge", "stall", "focuspunch", "choicelock", "twoturnmove", "protect", "endure"}


class ActiveMove:
    """A mutable copy of a :class:`Move` for one use."""

    def __init__(self, move: Move):
        self.data = move
        self.id = move.id
        self.base_id = move.base_id
        self.name = move.name
        self.type = move.type
        self.category = move.category
        self.base_power = move.base_power
        self.accuracy = move.accuracy
        self.priority = move.priority
        self.target = move.target
        self.flags = set(move.flags)
        self.crit_ratio = move.crit_ratio
        self.secondaries: list[dict] = list(move.secondaries or ([move.secondary] if move.secondary else []))
        self.secondary_multiplier = 1
        self.volatile_state: dict = {}
        self.crit = False
        self.total_damage = 0
        self.hit_substitute = False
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
    order: int = field(default=0)

    def sort_key(self):
        bracket = {"switch": 0, "item": 1}.get(self.kind, 2)   # switches, then bag items, then moves
        return (bracket, -self.priority, -self.speed, self.tiebreak)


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
            if self.rules["bag_items"]:
                side.bag = {k: int(v) for k, v in self.rules["bag_contents"].items() if k in BAG_ITEMS and int(v) > 0}
        self.turn = 0
        self.phase = "start"
        self.ended = False
        self.winner: int | None = None
        self.max_turns = max_turns if max_turns is not None else self.rules["turn_limit"]
        self.sleep_clause = self.rules["sleep_clause"]
        self.freeze_clause = self.rules["freeze_clause"]
        self.last_self_ko_side: int | None = None   # for the Self-KO Clause
        self.log_enabled = log
        self.log_lines: list[str] = []
        self.queue: list[QueueItem] = []
        self.awaiting: list[int] = []            # sides that must send a replacement
        self.midturn_replacement = False         # the pending replacement request interrupted the turn (gen 1-3): resume it afterwards
        self.pending_switch: dict | None = None  # Baton Pass: {"side": idx, "copy": bool, "pokemon": Pokemon}
        self.pursuit_target: Pokemon | None = None
        self.active_move: ActiveMove | None = None

    # ------------------------------------------------------------------ utilities
    def log(self, msg: str) -> None:
        if self.log_enabled:
            self.log_lines.append(msg)

    def clone(self) -> "Battle":
        return copy.deepcopy(self)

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

    def run_modify(self, p: Pokemon, event: str, value, *args):
        for fn, st in self._handlers(p, event):
            r = fn(self, p, st, value, *args)
            if r is not None:
                value = r
        return value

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
            placed = [self._place(self.sides[idx], self.sides[idx].team[choices[idx].index]) for idx in list(self.awaiting)]
            self.awaiting = []
            self._run_switch_in_effects(placed)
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
            self._switch_in(side, side.team[choices[idx].index], copy_from=self.pending_switch["pokemon"])
            self.pending_switch = None
            self._after_switch_in_status_damage(side.active)
            self._continue_turn()
            return
        # normal turn
        for side in self.sides:
            if side.index not in choices:
                raise ValueError(f"side {side.index} must choose an action")
            side.pending_action = choices[side.index]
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
                    return [Action.move(i, ms.id)]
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
        moves: list[Action] = []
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
            if foe_imprison and foe.has_move(ms.id):
                continue
            moves.append(Action.move(i, ms.id))
        if not moves:
            moves = [Action.struggle()]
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
        if "partialtrappinglock" in p.volatiles or "twoturnmove" in p.volatiles or "mustrecharge" in p.volatiles:
            return True
        if "partiallytrapped" in p.volatiles and self.rules["partial_trap"] == "chip":
            return True   # gen 2+: a trapped Pokemon cannot switch (in gen 1 it can, it just cannot move)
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
    def action_speed(self, p: Pokemon) -> int:
        spe = p.stage_stat("spe")
        if p.status == "par" and self._status_penalty_applies(p):
            spe = modify(spe, 0.25 if self.rules["paralysis_speed"] == "quarter" else 0.5)
        spe = self.run_modify(p, "on_modify_spe", spe)
        return spe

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
                items.append(QueueItem("switch", side, p, a, 0, sw_speed, self.rng.range(0, 1 << 30)))
            else:
                mv = self._move_for_action(p, a)
                prio = mv.priority if mv else 0
                items.append(QueueItem(a.kind, side, p, a, prio, speed, self.rng.range(0, 1 << 30)))
        items.sort(key=QueueItem.sort_key)
        # start-of-turn move hooks (Focus Punch)
        for it in items:
            if it.kind == "move":
                mv = self._move_for_action(it.pokemon, it.action)
                hook = MOVES.get(mv.id, {}).get("before_turn")
                if hook:
                    hook(self, it.pokemon, ActiveMove(mv))
        self.queue = items
        self._continue_turn()

    def _continue_turn(self) -> None:
        while self.queue and not self.ended:
            item = self.queue.pop(0)
            if item.kind == "switch":
                # each switch resolves completely (entry hazards, switch-in ability) before the next action, as in
                # Showdown: a Pokemon that switches in first Intimidates the foe that is about to leave
                placed = self._do_switch_action(item)
                if placed is not None:
                    self._run_switch_in_effects([placed])
                    if not item.pokemon.fainted:          # voluntary switch (not a Pursuit KO): gen 1-2 status tick
                        self._after_switch_in_status_damage(placed)
            elif item.kind == "item":
                use_bag_item(self, item.side, item.action.item_id, item.action.index)
            else:
                self._run_move(item)
            self._check_end()
            if self.ended:
                return
            if self.pending_switch is not None:
                self.phase = "midturn_switch"
                return
            if self._handle_faints():
                return
        if self.ended:
            return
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
        if self.turn >= self.max_turns:
            self._end(None, "turn limit reached")
            return
        self.phase = "move"

    def _check_end(self) -> None:
        if self.ended:
            return
        alive = [s.has_alive() for s in self.sides]
        if all(alive):
            return
        if not alive[0] and not alive[1]:
            if self.rules["self_ko_clause"] and self.last_self_ko_side is not None:
                self.log("Self-KO Clause: the user of the self-KO move loses.")
                self._end(1 - self.last_self_ko_side)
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
    def _do_switch_action(self, item: QueueItem) -> None:
        side, outgoing = item.side, item.pokemon
        # Pursuit interrupts the switch (gen 3: only start-of-turn switches)
        foe = side.foe.active
        for qi in list(self.queue):
            if qi.kind != "move" or qi.side is not side.foe or qi.pokemon is not foe:
                continue
            mv = self._move_for_action(foe, qi.action)
            if mv is None or mv.id != "pursuit" or foe.fainted or foe.status in ("slp", "frz") or "truant" in foe.volatiles:
                break
            self.queue.remove(qi)
            self.pursuit_target = outgoing
            self.log(f"{outgoing.name} is being withdrawn... {foe.name} pursues it!")
            self._run_move(qi)
            self.pursuit_target = None
            break
        target = side.team[item.action.index]
        if target.fainted:
            return None
        return self._place(side, target)

    def _switch_in(self, side: Side, new: Pokemon, copy_from: Pokemon | None = None) -> None:
        """Place *new* and immediately run its entry effects (mid-turn switches, replacements)."""
        self._place(side, new, copy_from)
        self._run_switch_in_effects([new])

    def _place(self, side: Side, new: Pokemon, copy_from: Pokemon | None = None) -> Pokemon:
        old = side.active
        passed_boosts = passed_volatiles = None
        if old is not None and old is not new:
            if not old.fainted:
                self.run_each(old, "on_switch_out")
                self.log(f"{old.name} was withdrawn")
            # a trapping user leaving frees its target; a trapped target leaving frees the user
            foe = side.foe.active
            if foe is not None:
                if "partialtrappinglock" in old.volatiles:
                    foe.volatiles.pop("partiallytrapped", None)
                if "partiallytrapped" in old.volatiles:
                    foe.volatiles.pop("partialtrappinglock", None)
            if copy_from is not None:
                passed_boosts = dict(old.boosts)
                passed_volatiles = {k: v for k, v in old.volatiles.items() if not CONDITIONS.get(k, {}).get("no_copy")}
            old.reset_on_switch_out()
        new.is_active = True
        new.revealed = True
        side.active = new
        new.active_turns = 0
        new.active_move_actions = 0
        self.log(f"{side.name} sent out {new.name}!")
        if passed_boosts is not None:
            new.boosts = passed_boosts
            new.volatiles = passed_volatiles or {}
        return new

    def _run_switch_in_effects(self, placed: list[Pokemon]) -> None:
        """Entry hazards, then switch-in abilities (Intimidate, Sand Stream, Trace), in speed order."""
        placed = sorted(placed, key=lambda p: -self.action_speed(p))
        for new in placed:
            for sid, st in list(new.side.conditions.items()):
                fn = SIDE_CONDITIONS.get(sid, {}).get("on_switch_in")
                if fn:
                    fn(self, new, st)
        for new in placed:
            if new.fainted:
                continue
            self.run_each(new, "on_switch_in")
            self._ability_start(new)
            self.update(new)

    def _ability_start(self, p: Pokemon) -> None:
        fn = ABILITIES.get(p.ability, {}).get("on_start")
        if fn:
            p.revealed_ability = True
            fn(self, p, None)

    def set_ability(self, p: Pokemon, ability: str) -> None:
        p.ability = ability
        p.revealed_ability = True
        self._ability_start(p)

    def request_self_switch(self, user: Pokemon, copy_volatiles: bool) -> None:
        self.pending_switch = {"side": user.side.index, "copy": copy_volatiles, "pokemon": user if copy_volatiles else None}

    def force_switch(self, target: Pokemon) -> bool:
        cands = target.side.switch_candidates()
        if not cands:
            return False
        new = self.rng.sample(cands)
        self.log(f"{target.name} was dragged out!")
        self._switch_in(target.side, new)
        return True

    # ------------------------------------------------------------------ move execution
    def _run_move(self, item: QueueItem) -> None:
        p = item.pokemon
        if p.fainted or not p.is_active:
            return
        p.active_move_actions += 1
        p.moved_this_turn = True
        if item.action.kind == "recharge":
            p.volatiles.pop("mustrecharge", None)
            self.log(f"{p.name} must recharge!")
            return
        locked = p.volatiles.get("twoturnmove") or p.volatiles.get("partialtrappinglock")
        slot = None
        if locked:
            move = self.dex.move(locked["move"])
        elif item.action.index == -1:
            move = self.dex.move("struggle")
        else:
            slot = p.moves[item.action.index]
            move = self.dex.move(slot.id)
        # Encore applied earlier this turn overrides the chosen move
        enc = p.volatiles.get("encore")
        if enc and move.id != enc["move"]:
            enc_slot = p.get_move_slot(enc["move"])
            if enc_slot is not None and enc_slot.pp > 0:
                slot, move = enc_slot, self.dex.move(enc_slot.id)
        if not self._before_move(p, move):
            p.volatiles.pop("twoturnmove", None)
            self._after_move_status_damage(p)     # gen 1-2: sleep / paralysis still trigger the after-move tick
            return
        if slot is not None and not locked:
            self._deduct_pp(p, slot, move)
        p.last_move = move.id
        if slot is not None:
            p.revealed_moves.add(move.id)
        self.log(f"{p.name} used {move.name}!")
        ok = self.use_move(p, move)
        p.last_move_succeeded = bool(ok)
        if not p.fainted:
            self.run_each(p, "on_after_move", ActiveMove(move))
            self.update(p)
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
        if p.status in AFTER_MOVE_STATUSES:
            STATUSES[p.status]["on_residual"](self, p, p.status_state)
        for vid in AFTER_MOVE_VOLATILES:
            st = p.volatiles.get(vid)
            if st is not None and not p.fainted:
                CONDITIONS[vid]["on_residual"](self, p, st)

    def _after_switch_in_status_damage(self, p: Pokemon | None) -> None:
        """Gen 1-2: a poisoned or burned Pokemon takes its status damage right after switching in
        (a switch is its action for the turn). Not for replacements of fainted Pokemon or Roar targets."""
        if p is None or p.fainted or self.rules["status_damage_timing"] != "after_move":
            return
        if p.status in ("brn", "psn"):
            STATUSES[p.status]["on_residual"](self, p, p.status_state)

    def _deduct_pp(self, p: Pokemon, slot, move: Move) -> None:
        slot.pp -= 1
        foe = p.foe
        if foe is not None and not foe.fainted and (move.target in FOE_TARGETS or move.target == "foeSide" or "mustpressure" in move.flags):
            extra = 0
            for fn, st in self._handlers(foe, "on_deduct_pp"):
                extra += fn(self, foe, st, move, p) or 0
            slot.pp -= extra
        if slot.pp < 0:
            slot.pp = 0

    def _before_move(self, p: Pokemon, move: Move) -> bool:
        """Sleep / freeze / flinch / paralysis / Truant / Taunt checks. Returns False if the move is cancelled."""
        if p.status == "slp":
            st = p.status_state
            st["time"] = st.get("time", 1) - (2 if p.has_ability("earlybird") else 1)
            if st["time"] <= 0:
                self.cure_status(p)
                if self.rules["sleep_rule"] in ("gen1", "gen2"):
                    return False           # gen 1-2: the waking turn is lost
            else:
                self.log(f"{p.name} is fast asleep.")
                if not move.sleep_usable:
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
            src = trap.get("source")
            still_held = src is not None and src.is_active and not src.fainted and "partialtrappinglock" in src.volatiles
            if still_held or trap.get("duration"):   # duration set == final trapping turn, still lost
                self.log(f"{p.name} can't move!")
                return False
            p.volatiles.pop("partiallytrapped", None)
        if "confusion" in p.volatiles:
            st = p.volatiles["confusion"]
            st["time"] = st.get("time", 1) - 1
            if st["time"] <= 0:
                p.volatiles.pop("confusion")
                self.log(f"{p.name} snapped out of its confusion!")
            else:
                self.log(f"{p.name} is confused!")
                if self.rng.chance(1, 2):
                    atk, df = max(1, p.stage_stat("atk")), max(1, p.stage_stat("def"))
                    base = (((2 * p.level) // 5 + 2) * 40 * atk // df) // 50 + 2
                    self.log(f"{p.name} hurt itself in its confusion!")
                    self.damage(p, max(1, self.rng.damage_roll(base)), effect="confusion")
                    return False
        if p.status == "par" and self.rng.chance(1, 4):
            self.log(f"{p.name} is paralyzed! It can't move!")
            return False
        if move.id != "destinybond":
            p.volatiles.pop("destinybond", None)
        if "taunt" in p.volatiles and move.category == "Status":
            self.log(f"{p.name} can't use {move.name} after the taunt!")
            return False
        foe = p.foe
        if foe is not None and not foe.fainted and "imprison" in foe.volatiles and foe.has_move(move.id):
            self.log(f"{p.name} can't use the sealed {move.name}!")
            return False
        return True

    def use_move(self, user: Pokemon, move_data: Move, source_effect: str | None = None) -> bool:
        """Execute *move_data* for *user* against the foe (or self/field).  Returns success."""
        move = ActiveMove(move_data)
        move.source_effect = source_effect
        self.active_move = move
        if source_effect:
            self.log(f"{user.name} used {move.name} (via {source_effect})!")
        hooks = MOVES.get(move.id, {})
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

        # Damp blocks self-destruction for everyone on the field
        if move.selfdestruct == "always":
            for q in self.actives():
                if self.run_try(q, "on_any_try_move", move, user) is False:
                    return False
            self.last_self_ko_side = user.side.index
            self.faint(user, effect=move)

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
        # accuracy
        acc = move.accuracy
        if acc is not True:
            a = user.boosts["accuracy"]
            acc = acc * ACC_TABLE[a] if a > 0 else acc / ACC_TABLE[-a]
            e = target.boosts["evasion"]
            acc = acc / ACC_TABLE[e] if e > 0 else acc * ACC_TABLE[-e]
            acc = self.run_modify(target, "on_modify_accuracy", acc, user, move)
        lock = user.volatiles.get("partialtrappinglock")
        if lock and lock.get("move") == move.id and lock.get("turns", 0) > 0:
            acc = True   # continuing a gen 1 trapping move never misses
        hit = acc is True or self.rng.chance(acc, 100)
        if hit and acc is not True and self.rules["miss_1_256"] and self.rng.chance(1, 256):
            hit = False   # gen 1: every accuracy check has a 1/256 chance to fail
        if not hit:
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
        # Substitute
        if target is not user and "substitute" in target.volatiles and not move.has_flag("bypasssub"):
            return self._hit_substitute(target, user, move, hooks)
        # hits
        total = 0
        if move.multihit:
            hits = move.multihit
            if isinstance(hits, tuple):
                hits = self.rng.sample([2, 2, 2, 3, 3, 3, 4, 5]) if hits == (2, 5) else self.rng.randint(hits[0], hits[1])
            n = 0
            for _ in range(hits):
                if target.fainted or user.fainted:
                    break
                dmg = self._move_hit(target, user, move, hooks, is_multi=True)
                if dmg is False:
                    break
                total += dmg or 0
                n += 1
            if n == 0:
                return False
            self.log(f"Hit {n} time(s)!")
        else:
            dmg = self._move_hit(target, user, move, hooks)
            if dmg is False:
                return False
            total = dmg or 0
        move.total_damage = total
        if total and move.recoil:
            self._recoil(user, total, move)
        if total and move.drain:
            self._drain(user, total, move)
        if total:
            target.last_attacked_by = {"source": user, "damage": total, "move": move.id}
            hook = hooks.get("on_after_hit")
            if hook:
                hook(self, user, target, move, False)
            self.run_each(target, "on_damaging_hit", total, user, move)   # Poison Point, Effect Spore...
            # a Fire-type move thaws the target (typed Hidden Power does not count as Fire)
            if move.type == "Fire" and move.base_id != "hiddenpower" and target.status == "frz":
                self.cure_status(target)
        return total if move.category != "Status" else True

    def _hit_substitute(self, target: Pokemon, user: Pokemon, move: ActiveMove, hooks) -> int | bool:
        if move.category == "Status" and not move.damage and not hooks.get("damage"):
            self.log("But it failed!")
            return False
        dmg = self.get_damage(user, target, move, hooks)
        if not dmg:
            self.log("But it failed!")
            return False
        dealt = self.damage_substitute(target, dmg, user, move)
        move.hit_substitute = True
        move.total_damage = dealt
        if move.recoil:
            self._recoil(user, dealt, move)
        if move.drain:
            self._drain(user, dealt, move)
        self._apply_self_effects(user, move)
        hook = hooks.get("on_after_hit")
        if hook:
            hook(self, user, target, move, True)
        return dealt

    def damage_substitute(self, target: Pokemon, dmg: int, user: Pokemon, move: ActiveMove) -> int:
        sub = target.volatiles["substitute"]
        dealt = min(dmg, sub["hp"])
        sub["hp"] -= dealt
        if sub["hp"] <= 0:
            target.volatiles.pop("substitute")
            self.log(f"{target.name}'s substitute faded!")
        else:
            self.log(f"The substitute took damage for {target.name}!")
        return dealt

    def _move_hit(self, target: Pokemon, user: Pokemon, move: ActiveMove, hooks, is_multi: bool = False) -> int | bool:
        """One hit on a real target. Returns damage dealt (0 for status moves) or False on failure."""
        dmg = 0
        did_something = False
        if move.category != "Status" or move.damage or hooks.get("damage"):
            dmg = self.get_damage(user, target, move, hooks)
            if dmg is False or dmg is None:
                self.log("But it failed!")
                return False
            dealt = self.damage(target, dmg, source=user, effect=move)
            if dealt is False:
                return False
            dmg = dealt
            did_something = True
        if move.boosts:
            if self.boost(target, move.boosts, source=user, effect=move):
                did_something = True
            elif move.category == "Status":
                return False
        if move.heal:
            amt = (target.maxhp * move.heal[0]) // move.heal[1]
            if not self.heal(target, amt, effect=move):
                self.log(f"{target.name}'s HP is full!")
                return False
            did_something = True
        if move.status:
            if not self.set_status(target, move.status, source=user, effect=move):
                if move.category == "Status":
                    self._log_status_fail(target, move.status)
                    return False
            else:
                did_something = True
        if move.volatile_status and not hooks.get("manual_volatile"):
            if self.add_volatile(target, move.volatile_status, source=user, effect=move, **move.volatile_state):
                did_something = True
            elif move.category == "Status":
                self.log("But it failed!")
                return False
        if move.slot_condition:
            if move.slot_condition in target.side.slot_conditions:
                self.log("But it failed!")
                return False
            target.side.slot_conditions[move.slot_condition] = {"hp": user.maxhp // 2, "duration": SLOT_CONDITIONS[move.slot_condition]["duration"], "source": user}
            self.log(f"{user.name} made a wish!")
            did_something = True
        hook = hooks.get("on_hit")
        if hook:
            if hook(self, user, target, move) is False:
                return False
            did_something = True
        if move.selfdestruct == "ifHit":
            self.last_self_ko_side = user.side.index
            self.faint(user, effect=move)
        if move.force_switch:
            if not self.force_switch(target):
                self.log("But it failed!")
                return False
            did_something = True
        self._apply_secondaries(user, target, move)
        self._apply_self_effects(user, move, target)
        if move.category == "Status" and not did_something:
            self.log("But it failed!")
            return False
        return dmg

    def _apply_secondaries(self, user: Pokemon, target: Pokemon, move: ActiveMove) -> None:
        for sec in move.secondaries:
            chance = sec.get("chance", 100) * move.secondary_multiplier
            if not self.rng.chance(chance, 100):
                continue
            if "self" in sec:
                if sec["self"].get("boosts") and not user.fainted:
                    self.boost(user, sec["self"]["boosts"], source=user, effect=move)
                continue
            if target.fainted:
                continue
            if sec.get("status"):
                if self.rules["same_type_status_immunity"] and target.has_type(move.type):
                    continue   # gen 1: e.g. Body Slam cannot paralyze Normal types
                self.set_status(target, sec["status"], source=user, effect=move)
            if sec.get("volatileStatus"):
                self.add_volatile(target, sec["volatileStatus"], source=user, effect=move)
            if sec.get("boosts"):
                self.boost(target, sec["boosts"], source=user, effect=move)

    def _apply_self_effects(self, user: Pokemon, move: ActiveMove, target: Pokemon | None = None) -> None:
        se = move.self_effect
        if not se or user.fainted:
            return
        if se.get("boosts"):
            chance = se.get("chance")
            if chance is None or self.rng.chance(chance, 100):
                self.boost(user, se["boosts"], source=user, effect=move)
        if se.get("volatileStatus"):
            if se["volatileStatus"] == "mustrecharge" and target is not None and target.fainted \
                    and not self.rules["hyper_beam_recharge_on_ko"]:
                return   # gen 1: no recharge after a KO
            if se["volatileStatus"] == "partialtrappinglock":
                return   # created with its turn counter by the trapping move's on_hit hook (gen 1 rule only)
            self.add_volatile(user, se["volatileStatus"], source=user, effect=move)

    def _recoil(self, user: Pokemon, dealt: int, move: ActiveMove) -> None:
        amt = max(1, int(dealt * move.recoil[0] / move.recoil[1] + 0.5))
        # Gen 2-3 cartridge behaviour: Rock Head does not prevent Struggle's recoil
        # (Showdown's gen 3 mod treats it as ordinary recoil; we follow the games here).
        effect = "strugglerecoil" if move.id == "struggle" else "recoil"
        if self.damage(user, amt, source=user, effect=effect):
            self.log(f"{user.name} is damaged by recoil!")

    def _drain(self, user: Pokemon, dealt: int, move: ActiveMove) -> None:
        amt = -(-dealt * move.drain[0] // move.drain[1])
        if self.heal(user, amt, effect="drain"):
            self.log(f"{user.name} had its energy drained!")

    # ------------------------------------------------------------------ damage formula (gen 3)
    def get_damage(self, user: Pokemon, target: Pokemon, move: ActiveMove, hooks=None) -> int | bool | None:
        hooks = hooks if hooks is not None else MOVES.get(move.id, {})
        if hooks.get("damage"):
            return hooks["damage"](self, user, target, move)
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
        # critical hit (rule-dependent chance and what the crit ignores)
        crit_rule = self.rules["crit_rule"]
        high = move.crit_ratio >= 2
        if crit_rule == "gen1":
            num = min(255, user.species.base_stats["spe"] * (8 if high else 1) // 2)
            crit = self.rng.chance(max(1, num), 512)
        elif crit_rule == "gen2":
            crit = self.rng.chance(64 if high else 17, 256)
        else:
            stage = max(0, min(5, move.crit_ratio))
            crit = self.rng.chance(1, CRIT_CHANCE[stage]) if stage else False
        if crit and ABILITIES.get(target.ability, {}).get("blocks_crit"):
            crit = False
        move.crit = crit
        # base power modifiers
        bp = self.run_modify(user, "on_base_power", bp, move, target)
        bp = self.run_modify(target, "on_foe_base_power", bp, move, user)
        bp = max(1, int(bp))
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
        if ignore_all:
            attack, defense = user.stats[atk_stat], target.stats[def_stat]
        else:
            attack = user.stage_stat(atk_stat, ignore_negative=ignore_atk_neg)
            defense = target.stage_stat(def_stat, ignore_positive=ignore_def_pos)
        attack = self.run_modify(user, "on_modify_" + atk_stat, attack, move, target)
        defense = self.run_modify(target, "on_modify_" + def_stat, defense, move, user)
        if move.id in ("explosion", "selfdestruct") and self.rules["explosion_halves_defense"]:
            defense = max(1, defense // 2)
        attack, defense = max(1, attack), max(1, defense)
        level = user.level
        base = (((2 * level) // 5 + 2) * bp * attack // defense) // 50
        # --- gen 3 modifyDamage
        if user.status == "brn" and physical and not ABILITIES.get(user.ability, {}).get("ignores_burn") \
                and self._status_penalty_applies(user) and not ignore_all:
            base = modify(base, 0.5)
        screen = "reflect" if physical else "lightscreen"
        if screen in target.side.conditions and not crit and target is not user:
            base = modify(base, 0.5)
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
        amount = min(amount, target.hp)
        target.hp -= amount
        if self.is_move_effect(effect):
            self.log(f"{target.name} lost {amount} HP ({target.hp}/{target.maxhp})")
            if source is not None and source is not target:
                target.hurt_this_turn = True
                target.damage_taken_this_turn.append({"source": source, "damage": amount, "category": effect.category,
                                                      "base_id": effect.base_id, "type": effect.type})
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

    def faint(self, p: Pokemon, source: Pokemon | None = None, effect: Any = None) -> None:
        if p.fainted:
            return
        p.hp = 0
        p.fainted = True
        self.log(f"{p.name} fainted!")
        if "destinybond" in p.volatiles and self.is_move_effect(effect) and source is not None \
                and source is not p and not source.fainted:
            self.log(f"{p.name} took {source.name} down with it!")
            self.last_self_ko_side = p.side.index
            self.faint(source, effect="destinybond")
        foe = p.side.foe.active
        if foe is not None:
            if "partialtrappinglock" in p.volatiles:
                foe.volatiles.pop("partiallytrapped", None)
            if "partiallytrapped" in p.volatiles:
                foe.volatiles.pop("partialtrappinglock", None)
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
        if target.fainted:
            return False
        boosts = dict(boosts)
        if source is not None and source is not target:
            boosts = self.run_modify(target, "on_try_boost", boosts, source, effect)
        changed = False
        for stat, delta in boosts.items():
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

    def set_status(self, target: Pokemon, status: str, source: Pokemon | None = None, effect: Any = None) -> bool:
        if target.fainted or target.status:
            return False
        if self.dex.status_immune_by_type(status, target.types):
            return False
        if status == "frz" and self.field.weather == "sunnyday":
            return False
        if self.run_try(target, "on_set_status", status, source, effect) is False:
            return False
        if self.run_immunity(target, status) is False:
            return False
        from_foe_move = self.is_move_effect(effect) and source is not None and source.side is not target.side
        # Sleep/Freeze Clause Mod: only one foe-inflicted sleep/freeze per team at a time (Rest does not count)
        if from_foe_move and status == "slp" and self.sleep_clause and any(
                m.status == "slp" and not m.fainted and not m.status_state.get("self_inflicted") for m in target.side.team):
            self.log("Sleep Clause Mod activated.")
            return False
        if from_foe_move and status == "frz" and self.freeze_clause and any(
                m.status == "frz" and not m.fainted for m in target.side.team):
            self.log("Freeze Clause Mod activated.")
            return False
        target.status = status
        target.status_penalty = True
        self_inflicted = source is not None and source.side is target.side
        if status == "slp":
            max_turns = {"gen1": 7, "gen2": 6}.get(self.rules["sleep_rule"], 4)
            target.status_state = {"time": self.rng.range(2, max_turns + 2), "self_inflicted": self_inflicted}
        elif status == "tox":
            target.status_state = {"stage": 0}
        else:
            target.status_state = {}
        self.log(f"{target.name} {STATUS_NAMES[status]}!")
        self.run_each(target, "on_after_set_status", status, source, effect)   # Synchronize
        self.update(target)                                                      # Lum / Chesto
        return True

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
        if not silent:
            self.log(f"{target.name} was cured of {old}!" if old not in ("slp", "frz") else
                     f"{target.name} {'woke up' if old == 'slp' else 'thawed out'}!")

    def add_volatile(self, target: Pokemon, vid: str, source: Pokemon | None = None, effect: Any = None, **state) -> bool:
        if target.fainted or vid in target.volatiles:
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
        if vid == "confusion":
            st["time"] = self.rng.range(2, 6)   # 1-4 turns of confusion (decremented before each move)
        target.volatiles[vid] = st
        if vid not in SILENT_VOLATILES:
            self.log(f"{target.name} is now affected by {vid}")
        return True

    def update(self, p: Pokemon) -> None:
        """Immediate item/ability reactions (Lum, Chesto, Immunity...)."""
        if not p.fainted:
            self.run_each(p, "on_update")

    def set_weather(self, weather: str, source: Pokemon | None = None, indefinite: bool = False) -> bool:
        rule = self.rules["weather"]
        if rule == "none" or (indefinite and rule != "moves_and_abilities"):
            return False
        if self.field.weather == weather:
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
