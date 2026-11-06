"""Showdown protocol for one side of an engine battle: the façade's message layer.

``SideProtocol.update`` describes everything that happened since its last call as Showdown messages, built from the
action log (who used which move, who switched) and from that side's public view: HP bars, statuses, boosts and
public volatiles of the active Pokemon, and the opponent's item and ability only once ``observe()`` reveals them.
So it never tells a player more than ``observe()`` allows. ``request`` builds the ``|request|`` JSON from the side's
own team and the engine's legal actions; ``parse_choice`` turns a Showdown choice ("move 2", "move bodyslam",
"switch 3", "switch starmie", "default") back into the engine Action, and ``choice_for`` does the reverse.

Within a turn, order and some cause tags are simplified (switch-ins carry their end-of-step HP, damage follows the
moves); what a client must reconstruct at each decision is the state, and the tests compare it with ``observe()``.
"""

from __future__ import annotations

import math
import re
from typing import Any

from engine import observe
from engine.actions import Action, Request

WEATHER = {"raindance": "RainDance", "sunnyday": "SunnyDay", "sandstorm": "Sandstorm", "hail": "Hail"}
SIDE_CONDITIONS = {"spikes": "Spikes", "reflect": "Reflect", "lightscreen": "move: Light Screen",
                   "safeguard": "Safeguard", "mist": "Mist"}
# public volatile -> (message, effect) when it starts; the ones in ENDS also get an -end message when they stop
VOLATILES = {
    "substitute": ("-start", "Substitute"), "confusion": ("-start", "confusion"),
    "leechseed": ("-start", "move: Leech Seed"), "taunt": ("-start", "move: Taunt"), "encore": ("-start", "Encore"),
    "torment": ("-start", "Torment"), "curse": ("-start", "Curse"), "imprison": ("-start", "move: Imprison"),
    "flashfire": ("-start", "ability: Flash Fire"), "partiallytrapped": ("-start", "partiallytrapped"),
    "trapped": ("-activate", "trapped"), "destinybond": ("-singlemove", "Destiny Bond"),
    "focuspunch": ("-singleturn", "move: Focus Punch"),
}
ENDS = {"substitute", "confusion", "leechseed", "taunt", "encore", "torment", "imprison", "partiallytrapped"}
RULE_TEXT = {
    "species_clause": "Species Clause: Limit one of each Pokémon",
    "sleep_clause": "Sleep Clause Mod: Limit one foe put to sleep",
    "freeze_clause": "Freeze Clause Mod: Limit one foe frozen",
    "ohko_clause": "OHKO Clause: OHKO moves are banned",
    "evasion_moves_clause": "Evasion Moves Clause: Evasion moves are banned",
    "item_clause": "Item Clause: Limit one of each item",
    "sleep_moves_clause": "Sleep Moves Clause: Sleep-inducing moves are banned",
}
SELF_TARGETS = {"self", "allySide", "allyTeam", "all"}


class ChoiceError(ValueError):
    """An invalid Showdown choice; the message is what the server sends back after ``|error|``."""


def to_id(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def pool_gen(rules) -> int:
    """The generation of the species pool: the format a Showdown client is told it is playing."""
    m = re.search(r"\d", str(rules["species_pool"]))
    return int(m.group()) if m else int(getattr(rules, "gen", 3))


def format_id(rules, gen: int | None = None) -> str:
    return f"gen{gen or pool_gen(rules)}ou"


def hp_text(p, own: bool) -> str:
    """Showdown's HP condition: exact for one's own Pokemon, the percentage bar for the opponent's."""
    if p.fainted or p.hp <= 0:
        return "0 fnt"
    if own:
        text = f"{p.hp}/{p.maxhp}"
    else:
        ratio = p.hp / max(1, p.maxhp)
        pct = math.ceil(ratio * 100)
        if pct == 100 and ratio < 1.0:
            pct = 99
        text = f"{pct}/100"
    return f"{text} {p.status}" if p.status else text


def _hp_value(text: str) -> float:
    head = text.split(" ")[0]
    if head == "0" or "/" not in head:
        return 0.0
    num, den = head.split("/")
    return float(num) / max(1.0, float(den))


def details(p) -> str:
    out = p.species.name
    if p.level != 100:
        out += f", L{p.level}"
    if getattr(p.set, "gender", None) in ("M", "F"):
        out += f", {p.set.gender}"
    return out


def _display_names(side) -> list[str]:
    """Unique per-side names (Showdown identifies a Pokemon by its nickname)."""
    names: list[str] = []
    for p in side.team:
        base = (getattr(p.set, "nickname", None) or p.species.name).replace("|", "")
        name, k = base, 2
        while name in names:
            name, k = f"{base} {k}", k + 1
        names.append(name)
    return names


def _index(side, p) -> int | None:
    return next((i for i, q in enumerate(side.team) if q is p), None) if p is not None else None


class SideProtocol:
    """The Showdown view of one side (0 or 1) of an engine battle. Call ``update`` after ``start()`` and after every
    ``step()``; call ``request`` whenever the side may have something to decide."""

    def __init__(self, battle, side: int, usernames: tuple[str, str] = ("Player 1", "Player 2"),
                 gen: int | None = None):
        self.battle, self.side = battle, side
        self.usernames = tuple(u.replace("|", "") for u in usernames)
        self.gen = gen or pool_gen(battle.rules)
        self.names = [_display_names(s) for s in battle.sides]
        self._started = self._ended = False
        self._log_pos = 0
        self._active: dict[int, int | None] = {0: None, 1: None}
        self._prev: dict | None = None
        self._turn = 0
        self._phase = battle.phase
        self._rqid = 0
        self._last: tuple[Request, str | None] | None = None

    # ------------------------------------------------------------------ identities
    def ident(self, s: int, i: int) -> str:
        p = self.battle.sides[s].team[i]
        pos = "a" if p is self.battle.sides[s].active else ""
        return f"p{s + 1}{pos}: {self.names[s][i]}"

    def _switch_line(self, kind: str, s: int, i: int, hp: str | None = None) -> str:
        p = self.battle.sides[s].team[i]
        return f"|{kind}|p{s + 1}a: {self.names[s][i]}|{details(p)}|{hp or hp_text(p, s == self.side)}"

    def _entry_hp(self, prev: dict, s: int, i: int) -> str:
        """The HP a Pokemon switches in with, as Showdown shows it: what this side last saw of it (bench HP
        doesn't change in gens 1-3); an opponent never seen yet is at full HP."""
        old = prev["mons"].get((s, i))
        if old is not None:
            return old["hp"]
        p = self.battle.sides[s].team[i]
        if self._prev is None:                                   # the leads at the start
            return hp_text(p, s == self.side)
        return f"{p.maxhp}/{p.maxhp}" if s == self.side else "100/100"

    def _move_line(self, s: int, move_id: str, running: dict[int, int | None]) -> str | None:
        user_i = running.get(s)
        if user_i is None:
            return None
        mv = self.battle.dex.moves.get(move_id)
        name = "Hidden Power" if mv is not None and mv.base_id == "hiddenpower" else (mv.name if mv else move_id)
        user = f"p{s + 1}a: {self.names[s][user_i]}"
        foe_i = running.get(1 - s)
        target = user if (mv is not None and mv.target in SELF_TARGETS) or foe_i is None \
            else f"p{2 - s}a: {self.names[1 - s][foe_i]}"
        return f"|move|{user}|{name}|{target}"

    # ------------------------------------------------------------------ start of battle
    def _start_lines(self) -> list[str]:
        b, u, g = self.battle, self.usernames, self.gen
        lines = ["|init|battle", f"|title|{u[0]} vs. {u[1]}", f"|player|p1|{u[0]}|1|", f"|player|p2|{u[1]}|2|",
                 f"|teamsize|p1|{len(b.sides[0].team)}", f"|teamsize|p2|{len(b.sides[1].team)}",
                 f"|gen|{g}", f"|tier|[Gen {g}] OU"]
        lines += [f"|rule|{text}" for key, text in RULE_TEXT.items() if b.rules.values.get(key)]
        lines.append("|start")
        return lines

    # ------------------------------------------------------------------ public snapshot
    def _snapshot(self) -> dict:
        b, me = self.battle, self.side
        obs = observe(b, me)
        snap: dict = {"weather": obs.get("weather"), "conds": {}, "mons": {}}
        for s, block in ((me, obs["me"]), (1 - me, obs["opp"])):
            snap["conds"][s] = {k: int((v or {}).get("layers", 1)) for k, v in (block.get("conditions") or {}).items()}
            for i, e in enumerate(block.get("team") or []):
                if not e.get("revealed"):
                    continue
                p = b.sides[s].team[i]
                own = s == me
                snap["mons"][(s, i)] = {
                    "hp": hp_text(p, own), "status": p.status or "", "fainted": bool(p.fainted),
                    "active": p is b.sides[s].active,
                    "boosts": {k: v for k, v in (e.get("boosts") or {}).items() if v},
                    "vols": {v["id"]: v.get("turns") for v in (e.get("volatiles") or [])},
                    "item": None if own or not e.get("item") else e.get("itemName"),
                    "lost": None if own else e.get("lostItem"),
                    "ability": None if own or not e.get("ability") else e.get("abilityName"),
                }
        return snap

    def update(self) -> list[str]:
        b = self.battle
        lines: list[str] = []
        if not self._started:
            lines += self._start_lines()
            self._started = True
        snap = self._snapshot()
        prev = self._prev or {"mons": {}, "conds": {0: {}, 1: {}}, "weather": None}
        entered: dict[tuple[int, int], str] = {}        # switched in this step -> the HP shown on entry
        running = dict(self._active)

        # 1. executed actions, in order
        for entry in b.action_log[self._log_pos:]:
            kind, _turn, s, x = entry[0], entry[1], entry[2], entry[3]
            if kind == "switch":
                running[s] = x
                entered[(s, x)] = self._entry_hp(prev, s, x)
                lines.append(self._switch_line("switch", s, x, entered[(s, x)]))
            elif kind == "move":
                line = self._move_line(s, x, running)
                if line:
                    lines.append(line)
        self._log_pos = len(b.action_log)

        # 2. active Pokemon that changed without a logged switch: replacements and Baton Pass (switch), Roar (drag)
        for s in (0, 1):
            now = _index(b.sides[s], b.sides[s].active)
            if now is not None and now != running.get(s):
                old = running.get(s)
                old_p = b.sides[s].team[old] if old is not None else None
                chosen = old_p is None or old_p.fainted or self._phase in ("switch", "midturn_switch", "start", "preview")
                entered[(s, now)] = self._entry_hp(prev, s, now)
                lines.append(self._switch_line("switch" if chosen else "drag", s, now, entered[(s, now)]))
            self._active[s] = now

        # 3. what changed on each Pokemon (for one that switched in: since it entered)
        for key in sorted(snap["mons"]):
            lines += self._mon_lines(key, prev["mons"].get(key), snap["mons"][key], entered.get(key))

        # 4. the field
        if snap["weather"] != prev.get("weather"):
            lines.append(f"|-weather|{WEATHER.get(snap['weather'], snap['weather'])}" if snap["weather"]
                         else "|-weather|none")
        for s in (0, 1):
            old, new = prev["conds"].get(s, {}), snap["conds"].get(s, {})
            who = f"p{s + 1}: {self.usernames[s]}"
            for cond, layers in new.items():
                for _ in range(max(0, layers - old.get(cond, 0))):
                    lines.append(f"|-sidestart|{who}|{SIDE_CONDITIONS.get(cond, cond)}")
            for cond in old:
                if cond not in new:
                    lines.append(f"|-sideend|{who}|{SIDE_CONDITIONS.get(cond, cond)}")

        # 5. a new turn, or the end
        if b.ended and not self._ended:
            w = b.winner
            lines.append(f"|win|{self.usernames[w]}" if w in (0, 1) else "|tie|")
            self._ended = True
        elif b.phase == "move" and not b.ended and b.turn + 1 > self._turn:
            if self._turn > 0:
                lines.append("|upkeep")
            self._turn = b.turn + 1
            lines.append(f"|turn|{self._turn}")
        self._prev = snap
        self._phase = b.phase
        return lines

    def _mon_lines(self, key: tuple[int, int], old: dict | None, new: dict, entry_hp: str | None) -> list[str]:
        s, i = key
        p = self.battle.sides[s].team[i]
        ident = self.ident(s, i)
        out: list[str] = []
        base = old or {"hp": new["hp"], "status": new["status"], "fainted": False, "active": new["active"],
                       "boosts": new["boosts"], "vols": new["vols"], "item": None, "lost": None, "ability": None}
        if entry_hp is not None:
            # switched in this step showing entry_hp, as on Showdown: report what happened to it since
            if new["hp"].split(" ")[0] != entry_hp.split(" ")[0]:
                kind = "-damage" if _hp_value(new["hp"]) < _hp_value(entry_hp) else "-heal"
                out.append(f"|{kind}|{ident}|{new['hp']}")
            entry_status = entry_hp.split(" ")[1] if " " in entry_hp else ""
            if not new["fainted"] and new["status"] != entry_status:
                out.append(f"|-status|{ident}|{new['status']}" if new["status"]
                           else f"|-curestatus|{ident}|{entry_status}")
            # a Pokemon that switched in starts with no boosts, so any boost it has now came in this step (Intimidate
            # on entry, say); Showdown announces them, and a client that is not told cannot see them
            if new["active"] and not new["fainted"]:
                for stat in sorted(new["boosts"]):
                    d = new["boosts"][stat]
                    if d:
                        out.append(f"|{'-boost' if d > 0 else '-unboost'}|{ident}|{stat}|{abs(d)}")
                # volatiles it gained after entering in this step (the foe's Leech Seed right after our switch, say)
                out += self._volatile_lines(ident, p, {}, new["vols"])
        elif old is not None:
            if new["hp"].split(" ")[0] != base["hp"].split(" ")[0]:
                kind = "-damage" if _hp_value(new["hp"]) < _hp_value(base["hp"]) else "-heal"
                out.append(f"|{kind}|{ident}|{new['hp']}")
            if not new["fainted"] and new["status"] != base["status"]:
                out.append(f"|-status|{ident}|{new['status']}" if new["status"]
                           else f"|-curestatus|{ident}|{base['status']}")
            if new["active"] and base["active"]:
                for stat in sorted(set(base["boosts"]) | set(new["boosts"])):
                    d = new["boosts"].get(stat, 0) - base["boosts"].get(stat, 0)
                    if d:
                        out.append(f"|{'-boost' if d > 0 else '-unboost'}|{ident}|{stat}|{abs(d)}")
                out += self._volatile_lines(ident, p, base["vols"], new["vols"])
        
        # (the item / enditem / ability / faint lines below stay unchanged)
        if new["item"] and new["item"] != base["item"] and not new["lost"]:
            out.append(f"|-item|{ident}|{new['item']}")
        if new["lost"] and new["lost"] != base["lost"]:
            out.append(f"|-enditem|{ident}|{new['lost']}")
        if new["ability"] and new["ability"] != base["ability"]:
            out.append(f"|-ability|{ident}|{new['ability']}")
        if new["fainted"] and not base["fainted"]:
            out.append(f"|faint|{ident}")
        return out

    def _volatile_lines(self, ident: str, p, old: dict, new: dict) -> list[str]:
        out: list[str] = []
        for vid in new:
            if vid in old:
                if vid == "perishsong" and new[vid] != old[vid] and new[vid] is not None:
                    out.append(f"|-start|{ident}|perish{max(0, int(new[vid]))}")
                continue
            if vid == "mustrecharge":
                out.append(f"|-mustrecharge|{ident}")
            elif vid == "perishsong":
                out.append(f"|-start|{ident}|perish{max(0, int(new[vid] if new[vid] is not None else 3))}")
            elif vid == "twoturnmove":
                mid = (p.volatiles.get("twoturnmove") or {}).get("move")
                mv = self.battle.dex.moves.get(mid) if mid else None
                if mv is not None:
                    out.append(f"|-prepare|{ident}|{mv.name}")
            elif vid in VOLATILES:
                msg, effect = VOLATILES[vid]
                out.append(f"|{msg}|{ident}|{effect}")
        for vid in old:
            if vid in new:
                continue
            if vid == "mustrecharge" and not p.fainted:
                out.append(f"|cant|{ident}|recharge")
            elif vid in ENDS:
                out.append(f"|-end|{ident}|{VOLATILES[vid][1]}")
        return out

    # ------------------------------------------------------------------ the request
    def request(self) -> dict | None:
        """The ``|request|`` JSON for this side right now (None once the battle is over)."""
        b, s = self.battle, self.side
        req = b.request(s)
        if req.kind == "end":
            self._last = None
            return None
        self._rqid += 1
        side_json, rqid = self._side_json(), self._rqid
        mode = None
        if req.kind == "wait":
            out: dict = {"wait": True, "side": side_json, "rqid": rqid}
        elif req.kind == "switch":
            out = {"forceSwitch": [True], "side": side_json, "rqid": rqid, "noCancel": True}
        elif req.kind == "preview":
            out = {"teamPreview": True, "side": side_json, "rqid": rqid, "maxTeamSize": len(b.sides[s].team)}
        else:
            moves, mode = self._moves_json(req)
            active: dict = {"moves": moves}
            if self._trapped(req):
                active["trapped"] = True
            out = {"active": [active], "side": side_json, "rqid": rqid}
        self._last = (req, mode)
        return out

    def _moves_json(self, req: Request) -> tuple[list[dict], str | None]:
        if any(a.kind == "recharge" for a in req.actions):
            return [{"move": "Recharge", "id": "recharge"}], "recharge"
        move_actions = [a for a in req.actions if a.kind == "move"]
        if move_actions and all(a.index == -1 for a in move_actions):
            return [{"move": "Struggle", "id": "struggle", "target": "randomNormal", "disabled": False}], "struggle"
        legal = set(req.actions)
        p = self.battle.sides[self.side].active
        out = []
        for j, ms in enumerate(p.moves):
            mv = self.battle.dex.moves[ms.id]
            out.append({"move": mv.name, "id": ms.id, "pp": ms.pp, "maxpp": ms.maxpp, "target": mv.target,
                        "disabled": Action("move", j) not in legal})
        return out, None

    def _trapped(self, req: Request) -> bool:
        side = self.battle.sides[self.side]
        return not any(a.kind == "switch" for a in req.actions) and bool(side.switch_candidates())

    def _side_json(self) -> dict:
        s = self.side
        side = self.battle.sides[s]
        mons = []
        for p in side.slot_order:
            i = _index(side, p)
            mons.append({
                "ident": f"p{s + 1}: {self.names[s][i]}", "details": details(p), "condition": hp_text(p, True),
                "active": p is side.active, "stats": {k: v for k, v in p.stats.items() if k != "hp"},
                "moves": [ms.id for ms in p.moves], "baseAbility": getattr(p, "base_ability", "") or "noability",
                "item": p.item or "", "pokeball": "pokeball", "ability": p.ability or "noability",
            })
        return {"name": self.usernames[s], "id": f"p{s + 1}", "pokemon": mons}

    # ------------------------------------------------------------------ choices
    def parse_choice(self, text: str) -> Action:
        """A Showdown choice for the last request -> the legal engine Action. Raises ChoiceError."""
        if self._last is None:
            raise ChoiceError("[Invalid choice] There's nothing to choose")
        req, mode = self._last
        if req.kind == "wait":
            raise ChoiceError("[Invalid choice] There's nothing to choose")
        t = text.strip()
        if t.startswith("/choose"):
            t = t[len("/choose"):].strip()
        t = t.split("|")[0].strip()
        verb, _, arg = t.partition(" ")
        verb, arg = verb.lower(), arg.strip()
        if verb in ("", "default"):
            return self._default(req, mode)
        if verb == "move":
            return self._legal(req, self._move_action(arg, mode), f"[Invalid choice] Can't move: no move matching {arg}")
        if verb in ("switch", "team"):
            return self._switch_action(req, arg, preview=verb == "team")
        raise ChoiceError(f"[Invalid choice] Unrecognized choice: {t}")

    def _legal(self, req: Request, cand: Action | None, error: str) -> Action:
        for a in req.actions:
            if cand is not None and a == cand:
                return a
        raise ChoiceError(error)

    def _move_action(self, arg: str, mode: str | None) -> Action | None:
        tokens = arg.split()
        extras = {"mega", "zmove", "max", "dynamax", "terastallize"}
        while len(tokens) > 1 and (tokens[-1].lower() in extras or re.fullmatch(r"[+-]?\d", tokens[-1])):
            tokens.pop()                                  # trailing gimmick flags and target numbers
        if mode == "recharge":
            return Action.recharge()
        key = " ".join(tokens)
        if mode == "struggle" or to_id(key) == "struggle":
            return Action.struggle()
        if key.isdigit():
            return Action("move", int(key) - 1)
        mid = to_id(key)
        p = self.battle.sides[self.side].active
        for j, ms in enumerate(p.moves):
            if to_id(ms.id) == mid or (mid.startswith("hiddenpower") and ms.id.startswith("hiddenpower")):
                return Action("move", j)
        return None

    def _switch_action(self, req: Request, arg: str, preview: bool) -> Action:
        side = self.battle.sides[self.side]
        order = side.team if preview else side.slot_order
        p = None
        key = arg.split()[0] if preview and arg else arg
        if key.isdigit():
            k = int(key[0]) if preview else int(key)
            p = order[k - 1] if 1 <= k <= len(order) else None
        else:
            want = to_id(arg)
            p = next((q for q in side.team if want in (to_id(self.names[self.side][_index(side, q)]),
                                                     to_id(q.species.id), to_id(q.species.name))), None)
        if p is None:
            raise ChoiceError(f"[Invalid choice] Can't switch: You do not have a Pokémon named \"{arg}\" to switch to")
        if p.fainted:
            raise ChoiceError("[Invalid choice] Can't switch: You can't switch to a fainted Pokémon")
        if p is side.active and not preview:
            raise ChoiceError("[Invalid choice] Can't switch: You can't switch to an active Pokémon")
        idx = _index(side, p)
        for a in req.actions:
            if a.kind in ("switch",) and a.index == idx:
                return a
        if req.kind == "move" and not any(a.kind == "switch" for a in req.actions):
            raise ChoiceError("[Invalid choice] Can't switch: The active Pokémon is trapped")
        raise ChoiceError(f"[Invalid choice] Can't switch to {self.names[self.side][idx]}")

    def _default(self, req: Request, mode: str | None) -> Action:
        if mode == "recharge":
            return self._legal(req, Action.recharge(), "[Invalid choice] no default")
        moves = [a for a in req.actions if a.kind == "move"]
        if req.kind == "move" and moves:
            return moves[0]
        switches = [a for a in req.actions if a.kind == "switch"]
        if switches:
            return switches[0]
        if req.actions:
            return req.actions[0]
        raise ChoiceError("[Invalid choice] There's nothing to choose")

    def choice_for(self, action: Action) -> str:
        """The Showdown choice that ``parse_choice`` maps back to ``action`` (for the last request)."""
        side = self.battle.sides[self.side]
        if action.kind == "recharge" or (action.kind == "move" and action.index == -1):
            return "move 1"
        if action.kind == "move":
            return f"move {action.index + 1}"
        if action.kind == "switch":
            p = side.team[action.index]
            req = self._last[0] if self._last else None
            if req is not None and req.kind == "preview":
                return f"team {action.index + 1}"
            return f"switch {next(k for k, q in enumerate(side.slot_order) if q is p) + 1}"
        raise ChoiceError(f"no Showdown choice for {action}")