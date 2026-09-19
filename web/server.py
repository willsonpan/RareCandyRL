"""Flask server: team builder, rooms, bot / multiplayer battles.

Run from the repository root:

    python -m web.server            # http://127.0.0.1:5000  (also reachable on the LAN)

Rooms are kept in memory.  Each browser tab gets a token identifying its side.
Multiplayer works across devices on the same network: the second player opens
the printed LAN URL and enters the room code.
"""

from __future__ import annotations

import json
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import Action, Battle, Dex, PokemonSet, Rules, TeamValidationError, random_team, validate_team  # noqa: E402
from engine.dex import DATA_DIR  # noqa: E402
from engine.rules import schema as rules_schema  # noqa: E402
from web.bots import BOTS, RandomBot  # noqa: E402
from web.text import MECHANICS, MOVE_SUMMARY  # noqa: E402

app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"), static_url_path="/static")
dex = Dex.load()
LOCK = threading.Lock()
ROOMS: dict[str, "Room"] = {}
ROOM_TTL = 6 * 3600

PUBLIC_VOLATILES = {"substitute", "leechseed", "curse", "perishsong", "taunt", "encore", "torment", "imprison",
                    "trapped", "destinybond", "focuspunch", "twoturnmove", "mustrecharge", "flashfire"}


# --------------------------------------------------------------------------- static dex payload
def _load_json_dir(name: str) -> dict:
    out = {}
    for f in sorted((DATA_DIR / name).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[d["id"]] = d
    return out


def build_dex_payload() -> dict:
    species_raw = _load_json_dir("pokemon")
    moves_raw = _load_json_dir("move")
    items_raw = _load_json_dir("item")
    abilities_raw = _load_json_dir("ability")
    species = {}
    for sid, sp in dex.species.items():
        usage = species_raw[sid].get("usageGen3OU", {})
        species[sid] = {
            "name": sp.name, "types": list(sp.types), "baseStats": sp.base_stats, "abilities": list(sp.abilities),
            "learnset": sorted(sp.learnset_pool if not sp.can_sketch else dex.moves.keys()),
            "tier": sp.tier,
            "usage": {
                "usage": usage.get("usage"),
                "moves": list(usage.get("moves", {}).items())[:14],
                "items": list(usage.get("items", {}).items())[:6],
                "abilities": list(usage.get("abilities", {}).items()),
                "spreads": usage.get("spreads", [])[:4],
            },
        }
    moves = {mid: {"name": m.name, "type": m.type, "category": m.category, "basePower": m.base_power,
                   "accuracy": m.accuracy, "pp": (m.pp * 8) // 5, "priority": m.priority, "target": m.target,
                   "summary": MOVE_SUMMARY.get(mid, moves_raw[mid].get("shortDesc", "")),
                   "shortDesc": moves_raw[mid].get("shortDesc", ""), "desc": moves_raw[mid].get("desc", ""),
                   "flags": sorted(moves_raw[mid].get("flags", {}).keys())} for mid, m in dex.moves.items()}
    items = {iid: {"name": it.name, "shortDesc": items_raw[iid].get("shortDesc", ""), "desc": items_raw[iid].get("desc", "")}
             for iid, it in dex.items.items()}
    abilities = {aid: {"name": ab.name, "shortDesc": abilities_raw[aid].get("shortDesc", ""), "desc": abilities_raw[aid].get("desc", ""),
                       "banned": abilities_raw[aid].get("bannedInGen3OU", False),
                       "species": [s.name for s in dex.species.values() if aid in s.abilities]} for aid, ab in dex.abilities.items()}
    natures = {nid: {"plus": n.plus, "minus": n.minus} for nid, n in dex.natures.items()}
    return {"species": species, "moves": moves, "items": items, "abilities": abilities, "natures": natures,
            "mechanics": MECHANICS,
            "format": dex.format_rules, "bots": [{"id": "random", "name": RandomBot.name, "description": RandomBot.description, "available": True},
                                                  {"id": "trained", "name": "Trained Bot", "description": "Plays with a trained policy. Not available yet.", "available": False}]}


DEX_PAYLOAD = build_dex_payload()


# --------------------------------------------------------------------------- rooms
class Slot:
    def __init__(self, name: str, token: str | None, bot=None):
        self.name = name
        self.token = token
        self.bot = bot
        self.team: list[PokemonSet] | None = None
        self.pending: Action | None = None

    @property
    def is_bot(self) -> bool:
        return self.bot is not None


class Room:
    def __init__(self, code: str, mode: str, bot_id: str | None, rules: Rules | None = None):
        self.code = code
        self.mode = mode                       # "bot" | "pvp"
        self.bot_id = bot_id
        self.rules = rules if rules is not None else Rules()
        self.created = time.time()
        self.slots: list[Slot | None] = [None, None]
        self.battle: Battle | None = None
        self.seed = secrets.randbits(31)
        self.error: str | None = None

    def set_rules(self, rules: Rules) -> None:
        """Replace the rules before the battle starts; teams must be re-submitted (legality changed)."""
        if self.battle is not None:
            raise ValueError("battle already started")
        self.rules = rules
        for slot in self.slots:
            if slot is None:
                continue
            if slot.is_bot:
                slot.team = slot.bot.team(dex, rules)
            else:
                slot.team = None

    # -- players
    def add_player(self, name: str) -> tuple[str, int]:
        for i in (0, 1):
            if self.slots[i] is None:
                token = secrets.token_urlsafe(12)
                self.slots[i] = Slot(name, token)
                return token, i
        raise ValueError("room is full")

    def side_of(self, token: str) -> int:
        for i, s in enumerate(self.slots):
            if s is not None and s.token == token:
                return i
        raise ValueError("unknown player token")

    def ready_to_start(self) -> bool:
        return all(s is not None and s.team is not None for s in self.slots)

    def start(self) -> None:
        names = tuple(s.name for s in self.slots)
        self.battle = Battle(dex, self.slots[0].team, self.slots[1].team, seed=self.seed, names=names, rules=self.rules)
        self.battle.start()
        self.advance()

    def rules_view(self, side: int) -> dict:
        return {"summary": self.rules.summary(), "preset": self.rules.preset, "values": self.rules.values,
                "derived": self.rules.derived, "mechanics": self.rules.generation_mechanics,
                "canEdit": side == 0 and self.battle is None}

    # -- battle flow
    def advance(self) -> None:
        """Let bots decide, then step whenever every side that is asked has answered."""
        b = self.battle
        while b is not None and not b.ended:
            needed = []
            for i, slot in enumerate(self.slots):
                req = b.request(i)
                if req.kind in ("wait", "end"):
                    slot.pending = None
                    continue
                needed.append(i)
                if slot.is_bot and slot.pending is None:
                    slot.pending = slot.bot.choose(b, i)
            if not needed:
                break
            if any(self.slots[i].pending is None for i in needed):
                break
            choices = {i: self.slots[i].pending for i in needed}
            for i in needed:
                self.slots[i].pending = None
            b.step(choices)

    def submit(self, side: int, action: Action) -> None:
        b = self.battle
        if b is None:
            raise ValueError("battle has not started")
        req = b.request(side)
        if req.kind in ("wait", "end"):
            raise ValueError("no decision is pending for you")
        if action not in req.actions:
            raise ValueError("illegal action")
        self.slots[side].pending = action
        self.advance()

    # -- views
    def view(self, side: int, since: int) -> dict:
        b = self.battle
        out = {
            "code": self.code, "mode": self.mode, "you": side,
            "players": [{"name": s.name if s else None, "isBot": bool(s and s.is_bot), "ready": bool(s and s.team is not None), "joined": s is not None}
                        for s in self.slots],
            "phase": "battle" if b else "teambuilder",
            "rules": self.rules_view(side),
        }
        if b is None:
            return out
        me, opp = b.sides[side], b.sides[1 - side]
        req = b.request(side)
        waiting = [self.slots[i].name for i in (0, 1) if b.request(i).kind not in ("wait", "end") and self.slots[i].pending is None and i != side]
        out["battle"] = {
            "turn": b.turn, "phase": b.phase, "ended": b.ended,
            "winner": None if b.winner is None else b.winner, "winnerName": None if b.winner is None else self.slots[b.winner].name,
            "weather": b.field.weather, "weatherTurns": b.field.weather_turns,
            "request": {"kind": req.kind, "actions": [self._action_view(a, me.active) for a in req.actions]},
            "waitingFor": waiting, "chosen": self.slots[side].pending is not None,
            "me": self._own_side(me), "opp": self._foe_side(opp),
            "log": b.log_lines[since:], "logLength": len(b.log_lines),
        }
        return out

    @staticmethod
    def _action_view(a: Action, active) -> dict:
        d = {"kind": a.kind, "index": a.index}
        if a.kind == "move":
            d["moveId"] = a.move_id
        elif a.kind == "switch":
            d["species"] = active.side.team[a.index].name
        return d

    @staticmethod
    def _pokemon_common(p) -> dict:
        return {
            "name": p.name, "species": p.species.id, "speciesName": p.species.name, "types": list(p.types),
            "status": p.status, "fainted": p.fainted, "position": p.position, "isActive": p.is_active and not p.fainted,
        }

    def _own_side(self, side) -> dict:
        team = []
        for p in side.team:
            d = self._pokemon_common(p)
            d.update({
                "hp": p.hp, "maxhp": p.maxhp, "item": p.item, "itemName": dex.items[p.item].name if p.item in dex.items else p.item,
                "ability": p.ability, "abilityName": dex.abilities[p.ability].name if p.ability in dex.abilities else (p.ability or "no ability"),
                "stats": p.stats, "level": p.level,
                "moves": [{"id": ms.id, "name": dex.moves[ms.id].name, "pp": ms.pp, "maxpp": ms.maxpp,
                           "type": dex.moves[ms.id].type, "category": dex.moves[ms.id].category,
                           "basePower": dex.moves[ms.id].base_power, "accuracy": dex.moves[ms.id].accuracy} for ms in p.moves],
                "boosts": {k: v for k, v in p.boosts.items() if v} if p.is_active else {},
                "volatiles": self._volatiles(p) if p.is_active else [],
            })
            team.append(d)
        return {"team": team, "conditions": {k: {kk: vv for kk, vv in v.items() if kk in ("layers", "duration")} for k, v in side.conditions.items()},
                "wish": "wish" in side.slot_conditions}

    def _foe_side(self, side) -> dict:
        team = []
        for p in side.team:
            if not p.revealed:
                team.append({"revealed": False, "fainted": False})
                continue
            d = self._pokemon_common(p)
            d.update({
                "revealed": True, "hpPct": round(100 * p.hp / p.maxhp, 1),
                "revealedMoves": [dex.moves[m].name for m in sorted(p.revealed_moves)],
                "lostItem": dex.items[p.item_consumed].name if p.item_consumed in dex.items else None,
                "boosts": {k: v for k, v in p.boosts.items() if v} if p.is_active else {},
                "volatiles": self._volatiles(p) if p.is_active else [],
            })
            team.append(d)
        return {"team": team, "conditions": {k: {kk: vv for kk, vv in v.items() if kk in ("layers", "duration")} for k, v in side.conditions.items()}}

    @staticmethod
    def _volatiles(p) -> list[dict]:
        out = []
        for k, st in p.volatiles.items():
            if k in PUBLIC_VOLATILES:
                d = {"id": k}
                if "duration" in st:
                    d["turns"] = st["duration"]
                if k == "substitute":
                    d["hp"] = st.get("hp")
                out.append(d)
        return out


def _cleanup() -> None:
    now = time.time()
    for code in [c for c, r in ROOMS.items() if now - r.created > ROOM_TTL]:
        del ROOMS[code]


def _room(code: str) -> Room:
    room = ROOMS.get(code.upper())
    if room is None:
        raise ValueError("room not found")
    return room


def _lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def _parse_team(raw, rules: Rules) -> list[PokemonSet]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("team must be a non-empty list")
    team = []
    for i, d in enumerate(raw):
        try:
            team.append(PokemonSet.from_dict(d))
        except (KeyError, TypeError) as e:
            raise ValueError(f"slot {i + 1}: malformed set ({e})")
    validate_team(dex, team, rules)
    return team


def _parse_rules(raw) -> Rules:
    try:
        return Rules.from_dict(raw) if raw else Rules()
    except (ValueError, TypeError, KeyError) as e:
        raise ValueError(f"invalid rules: {e}")


# --------------------------------------------------------------------------- routes
def _err(msg: str, status: int = 400):
    return jsonify({"error": msg}), status


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/dex")
def api_dex():
    return jsonify(DEX_PAYLOAD)


@app.get("/api/info")
def api_info():
    return jsonify({"lanUrl": f"http://{_lan_ip()}:{app.config.get('PORT', 5000)}"})


@app.get("/api/rules/schema")
def api_rules_schema():
    return jsonify(rules_schema())


@app.post("/api/rules/validate")
def api_rules_validate():
    """Normalise a rule configuration: returns the effective values, derived fields and problems."""
    body = request.get_json(force=True) or {}
    try:
        r = _parse_rules(body.get("rules"))
    except ValueError as e:
        return jsonify({"ok": False, "problems": [str(e)]})
    return jsonify({"ok": True, "problems": [], "rules": r.to_dict(), "derived": r.derived,
                    "summary": r.summary(), "mechanics": r.generation_mechanics})


@app.post("/api/random_team")
def api_random_team():
    body = request.get_json(silent=True) or {}
    try:
        rules = _parse_rules(body.get("rules"))
    except ValueError as e:
        return _err(str(e))
    team = random_team(dex, seed=secrets.randbits(31), rules=rules)
    return jsonify({"team": [p.to_dict() for p in team]})


@app.post("/api/validate")
def api_validate():
    body = request.get_json(force=True) or {}
    try:
        rules = _parse_rules(body.get("rules"))
        _parse_team(body.get("team"), rules)
    except TeamValidationError as e:
        return jsonify({"ok": False, "problems": e.problems})
    except ValueError as e:
        return jsonify({"ok": False, "problems": [str(e)]})
    return jsonify({"ok": True, "problems": []})


@app.post("/api/room")
def api_create_room():
    body = request.get_json(force=True) or {}
    mode = body.get("mode", "bot")
    name = (body.get("name") or "Player").strip()[:24] or "Player"
    bot_id = body.get("bot", "random") if mode == "bot" else None
    if mode not in ("bot", "pvp"):
        return _err("mode must be 'bot' or 'pvp'")
    if mode == "bot":
        bot_cls = BOTS.get(bot_id)
        if bot_cls is None:
            return _err("unknown bot")
        if not getattr(bot_cls, "available", True):
            return _err(f"{bot_cls.name} is not available yet")
    try:
        rules = _parse_rules(body.get("rules"))
    except ValueError as e:
        return _err(str(e))
    with LOCK:
        _cleanup()
        code = secrets.token_hex(2).upper()
        while code in ROOMS:
            code = secrets.token_hex(2).upper()
        room = Room(code, mode, bot_id, rules)
        token, side = room.add_player(name)
        if mode == "bot":
            bot = bot_cls(seed=room.seed)
            slot = Slot(bot.name, None, bot)
            slot.team = bot.team(dex, rules)
            room.slots[1] = slot
        ROOMS[code] = room
    return jsonify({"code": code, "token": token, "side": side, "mode": mode, "rules": room.rules_view(side)})


@app.post("/api/room/<code>/rules")
def api_set_rules(code):
    """Room creator changes the rules before the battle; all human teams must be re-submitted."""
    body = request.get_json(force=True) or {}
    with LOCK:
        try:
            room = _room(code)
            side = room.side_of(body.get("token", ""))
            if side != 0:
                return _err("only the room creator can change the rules")
            room.set_rules(_parse_rules(body.get("rules")))
        except ValueError as e:
            return _err(str(e))
        return jsonify({"ok": True, "rules": room.rules_view(side)})


@app.post("/api/room/<code>/join")
def api_join(code):
    body = request.get_json(force=True) or {}
    name = (body.get("name") or "Player 2").strip()[:24] or "Player 2"
    with LOCK:
        try:
            room = _room(code)
            if room.mode != "pvp":
                return _err("this room is a bot battle")
            token, side = room.add_player(name)
        except ValueError as e:
            return _err(str(e), 404 if "not found" in str(e) else 400)
    return jsonify({"code": room.code, "token": token, "side": side, "mode": room.mode})


@app.post("/api/room/<code>/team")
def api_set_team(code):
    body = request.get_json(force=True) or {}
    with LOCK:
        try:
            room = _room(code)
            side = room.side_of(body.get("token", ""))
            if room.battle is not None:
                return _err("battle already started")
            room.slots[side].team = _parse_team(body.get("team"), room.rules)
            if room.ready_to_start():
                room.start()
        except TeamValidationError as e:
            return jsonify({"ok": False, "problems": e.problems}), 400
        except ValueError as e:
            return _err(str(e))
    return jsonify({"ok": True})


@app.get("/api/room/<code>/state")
def api_state(code):
    token = request.args.get("token", "")
    since = int(request.args.get("since", 0) or 0)
    with LOCK:
        try:
            room = _room(code)
            side = room.side_of(token)
            return jsonify(room.view(side, since))
        except ValueError as e:
            return _err(str(e), 404)


@app.post("/api/room/<code>/action")
def api_action(code):
    body = request.get_json(force=True) or {}
    a = body.get("action") or {}
    with LOCK:
        try:
            room = _room(code)
            side = room.side_of(body.get("token", ""))
            kind = a.get("kind")
            if kind == "move":
                action = Action.move(int(a.get("index", 0)))
            elif kind == "switch":
                action = Action.switch(int(a.get("index", 0)))
            elif kind == "recharge":
                action = Action.recharge()
            else:
                return _err("unknown action kind")
            room.submit(side, action)
        except ValueError as e:
            return _err(str(e))
    return jsonify({"ok": True})


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    app.config["PORT"] = args.port
    print(f"Local:  http://127.0.0.1:{args.port}")
    print(f"LAN:    http://{_lan_ip()}:{args.port}   (share this with the other player)")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
