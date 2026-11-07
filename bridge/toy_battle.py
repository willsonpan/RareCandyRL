"""Protocol-shaped toy battle: a stand-in backend for testing bridge/server.py.

Not Pokémon. Every move hits for 15-45% (nothing with stall=True, so games run
into the turn limit). It exercises everything the transport must carry: the
start block, move and switch requests, forced switches with 'wait', fainting,
wins, and the hidden-trap path (facing Dugtrio/Diglett/Wobbuffet/Wynaut gives
maybeTrapped; trying to switch gets [Unavailable choice] and a new request).
"""
from __future__ import annotations

import random

from bridge.teams import to_id

TRAPPERS = {"dugtrio", "diglett", "wobbuffet", "wynaut"}
STATS = ("atk", "def", "spa", "spd", "spe")


def _display(move_id: str) -> str:
    return "Hidden Power" if move_id.startswith("hiddenpower") else move_id


class ToyBattle:
    def __init__(self, fmt: str, teams, seed: int, stall: bool = False):
        self.rng, self.stall = random.Random(seed), stall
        self.sides = [[{"name": s["name"] or s["species"], "species": s["species"],
                        "moves": [to_id(m) for m in s["moves"]][:4] or ["tackle"],
                        "item": to_id(s["item"]), "ability": to_id(s["ability"]), "hp": 100}
                       for s in team] for team in teams]
        self.ended, self.winner, self.turn = False, None, 1
        self.force, self.revealed = [False, False], [False, False]
        self._out = [[], []]
        self._emit("|start")
        for s in (0, 1):
            self._emit(self._switch_line(s))
        self._emit("|turn|1")

    # ---- Backend contract
    def updates(self, side):
        out, self._out[side] = self._out[side], []
        return out

    def request(self, side):
        if self.ended:
            return None
        body = {"name": "", "id": f"p{side + 1}", "pokemon": [
            {"ident": f"p{side + 1}: {m['name']}", "details": m["species"],
             "condition": f"{m['hp']}/100" if m["hp"] else "0 fnt", "active": i == 0,
             "stats": dict.fromkeys(STATS, 100), "moves": m["moves"],
             "baseAbility": m["ability"], "item": m["item"], "pokeball": "pokeball"}
            for i, m in enumerate(self.sides[side])]}
        if any(self.force):
            if self.force[side]:
                return {"forceSwitch": [True], "side": body, "noCancel": True}
            return {"wait": True, "side": body}
        active = {"moves": [{"move": _display(m), "id": m, "pp": 16, "maxpp": 16,
                             "target": "normal", "disabled": False}
                            for m in self.sides[side][0]["moves"]]}
        if self._facing_trapper(side):
            active["trapped" if self.revealed[side] else "maybeTrapped"] = True
        return {"active": [active], "side": body}

    def check(self, side, choice):
        kind, _, arg = choice.partition(" ")
        arg, forced, mon = arg.strip(), self.force[side], self.sides[side][0]
        if kind == "default":
            return None, False
        if kind == "move":
            if forced:
                return "[Invalid choice] Can't move: You need a switch response", False
            if self._move_index(side, arg) is None:
                return f"[Invalid choice] Can't move: {mon['name']} doesn't have a move matching {arg}", False
            return None, False
        if kind == "switch":
            k = self._switch_index(side, arg)
            if k is None:
                return f'[Invalid choice] Can\'t switch: You do not have a Pokémon named "{arg}" to switch to', False
            if k == 0:
                return "[Invalid choice] Can't switch: You can't switch to an active Pokémon", False
            if self.sides[side][k]["hp"] <= 0:
                return "[Invalid choice] Can't switch: You can't switch to a fainted Pokémon", False
            if not forced and self._facing_trapper(side):
                if self.revealed[side]:
                    return "[Invalid choice] Can't switch: The active Pokémon is trapped", False
                self.revealed[side] = True
                return "[Unavailable choice] Can't switch: The active Pokémon is trapped", True
            return None, False
        return f"[Invalid choice] Unrecognized choice: {choice}", False

    def commit(self, choices):
        if any(self.force):                             # forced switches only
            for s, c in choices.items():
                self._switch(s, self._target(s, c))
            self.force = [False, False]
            self._end_turn()
            return
        order = sorted(choices, key=lambda s: (not choices[s].startswith("switch"), self.rng.random()))
        for s in order:
            if choices[s].startswith("switch"):
                self._switch(s, self._target(s, choices[s]))
            elif self.sides[s][0]["hp"] > 0:
                self._attack(s, choices[s])
        for s in (0, 1):
            if self.sides[s][0]["hp"] <= 0:
                if all(m["hp"] <= 0 for m in self.sides[s]):
                    self.ended, self.winner = True, 1 - s
                    return
                self.force[s] = True
        if not any(self.force):
            self._end_turn()

    # ---- internals
    def _end_turn(self):
        self.turn += 1
        for line in ("|", "|upkeep", f"|turn|{self.turn}"):
            self._emit(line)

    def _attack(self, s, choice):
        mon, foe, foe_id = self.sides[s][0], self.sides[1 - s][0], self._ident(1 - s)
        k = 0 if choice == "default" else self._move_index(s, choice.partition(" ")[2].strip())
        self._emit(f"|move|{self._ident(s)}|{_display(mon['moves'][k or 0])}|{foe_id}")
        if self.stall:
            self._emit(f"|-immune|{foe_id}")
            return
        foe["hp"] = max(0, foe["hp"] - self.rng.randint(15, 45))
        if foe["hp"]:
            self._emit(f"|-damage|{foe_id}|{foe['hp']}/100")
        else:
            self._emit(f"|-damage|{foe_id}|0 fnt")
            self._emit(f"|faint|{foe_id}")

    def _switch(self, s, k):
        team = self.sides[s]
        team[0], team[k] = team[k], team[0]            # Showdown keeps the active Pokémon in slot 1
        self.revealed = [False, False]
        self._emit(self._switch_line(s))

    def _target(self, s, choice):
        if choice != "default":
            return self._switch_index(s, choice.partition(" ")[2].strip())
        return next(i for i, m in enumerate(self.sides[s]) if i and m["hp"] > 0)

    def _move_index(self, s, arg):
        moves = self.sides[s][0]["moves"]
        if arg.isdigit():
            return int(arg) - 1 if 1 <= int(arg) <= len(moves) else None
        want = to_id(arg)
        return next((i for i, m in enumerate(moves)
                     if m == want or (want.startswith("hiddenpower") and m.startswith("hiddenpower"))), None)

    def _switch_index(self, s, arg):
        team = self.sides[s]
        if arg.isdigit():
            return int(arg) - 1 if 1 <= int(arg) <= len(team) else None
        want = to_id(arg)
        return next((i for i, m in enumerate(team) if want in (to_id(m["name"]), to_id(m["species"]))), None)

    def _facing_trapper(self, s):
        foe = self.sides[1 - s][0]
        return foe["hp"] > 0 and to_id(foe["species"]) in TRAPPERS

    def _ident(self, s):
        return f"p{s + 1}a: {self.sides[s][0]['name']}"

    def _switch_line(self, s):
        m = self.sides[s][0]
        return f"|switch|{self._ident(s)}|{m['species']}|{m['hp']}/100"

    def _emit(self, line):
        for out in self._out:
            out.append(line)