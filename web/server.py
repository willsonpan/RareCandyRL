"""Flask server: team builder, rooms, bot / multiplayer battles.

Run from the RareCandyRL folder (the old ``pokemon_battle`` directory was renamed):

    cd RareCandyRL
    python -m web.server            # prints http://127.0.0.1:5000 ; leave it running and open that URL yourself

Do not run it from the parent ``GT research`` folder (``No module named 'web'``), and do not add ``--debug`` unless you want Flask's debugger. The server does not open a browser.

Rooms are kept in memory.  Each browser tab gets a token identifying its side.
Multiplayer works across devices on the same network: the second player opens
the printed LAN URL and enters the room code.
"""

from __future__ import annotations

import json
import os
import random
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
from engine.bag import BAG_ITEMS, BAG_KIND_LABELS  # noqa: E402
from engine.dex import DATA_DIR, DEFAULT_CHART  # noqa: E402
from engine.observe import observe  # noqa: E402
from engine.rules import schema as rules_schema  # noqa: E402
from web.bots import BOTS, bot_catalog  # noqa: E402
from web.models import (  # noqa: E402
    ANALYZERS, METAS, PREDICTORS, SELECTORS, VERIFIERS,
    analyzer_catalog, meta_catalog, predictor_catalog, selector_catalog, verifier_catalog,
)
from web.text import ABILITY_CATEGORIES, ABILITY_CATEGORY, ITEM_CATEGORIES, ITEM_CATEGORY, MECHANICS, MOVE_SUMMARY  # noqa: E402

app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"), static_url_path="/static")
AVAILABLE_GENS = tuple(g for g in (1, 2, 3) if (DATA_DIR / f"gen{g}").exists())
AVAILABLE_CHARTS = tuple(sorted(p.stem for p in (DATA_DIR / "typecharts").glob("*.json")))
dex = Dex.load(3)                    # default / gen 3 pool under its native chart
LOCK = threading.Lock()
ROOMS: dict[str, "Room"] = {}
ROOM_TTL = 6 * 3600


# --------------------------------------------------------------------------- static dex payload
def _load_json_dir(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for f in sorted(path.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[d["id"]] = d
    return out


def build_dex_payload(dex: Dex) -> dict:
    gen_dir = DATA_DIR / f"gen{dex.gen}"
    species_raw = _load_json_dir(gen_dir / "pokemon")
    moves_raw = _load_json_dir(gen_dir / "move")
    items_raw = _load_json_dir(gen_dir / "item")
    abilities_raw = _load_json_dir(gen_dir / "ability")
    species = {}
    for sid, sp in dex.species.items():
        usage = species_raw[sid].get("usage", {})
        species[sid] = {
            "name": sp.name, "types": list(sp.types), "baseStats": sp.base_stats, "abilities": list(sp.abilities),
            "learnset": sorted(sp.learnset_pool if not sp.can_sketch else dex.moves.keys()),
            "tier": sp.tier, "gen": species_raw[sid].get("gen"),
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
                   "gen": moves_raw[mid].get("gen"),
                   "flags": sorted(moves_raw[mid].get("flags", {}).keys())} for mid, m in dex.moves.items()}
    items = {iid: {"name": it.name, "shortDesc": items_raw[iid].get("shortDesc", ""), "desc": items_raw[iid].get("desc", ""),
                   "gen": items_raw[iid].get("gen"), "categories": ITEM_CATEGORY.get(iid, ["Other"])}
             for iid, it in dex.items.items()}
    abilities = {aid: {"name": ab.name, "shortDesc": abilities_raw[aid].get("shortDesc", ""), "desc": abilities_raw[aid].get("desc", ""),
                       "banned": abilities_raw[aid].get("bannedInOU", False), "gen": 3, "categories": ABILITY_CATEGORY.get(aid, ["Other"]),
                       "species": [s.name for s in dex.species.values() if aid in s.abilities]} for aid, ab in dex.abilities.items()}
    natures = {nid: {"plus": n.plus, "minus": n.minus} for nid, n in dex.natures.items()}
    mods = dex.modifications
    modifications = {
        "removedSpecies": [species_raw[s]["name"] for s in mods["removedSpecies"]],
        "retypedSpecies": {species_raw[s]["name"]: {"from": species_raw[s]["types"], "to": t} for s, t in mods["retypedSpecies"].items()},
        "removedMoves": [moves_raw[m]["name"] for m in mods["removedMoves"]],
        "retypedMoves": {moves_raw[m]["name"]: {"from": moves_raw[m]["type"], "to": t} for m, t in mods["retypedMoves"].items()},
    }
    return {"gen": dex.gen, "chart": dex.chart, "species": species, "moves": moves, "items": items, "abilities": abilities, "natures": natures,
            "typeNames": list(dex.type_names), "modifications": modifications, "mechanics": MECHANICS,
            "abilityCategories": ABILITY_CATEGORIES, "itemCategories": ITEM_CATEGORIES,
            "bagItems": [{"id": b.id, "name": b.name, "desc": b.desc, "kind": BAG_KIND_LABELS[b.kind], "gen": 1} for b in BAG_ITEMS.values()],
            "bagKinds": list(dict.fromkeys(BAG_KIND_LABELS.values())),
            "format": dex.format_rules, "bots": bot_catalog(),
            "selectors": selector_catalog(), "analyzers": analyzer_catalog(),
            "predictors": predictor_catalog(), "verifiers": verifier_catalog(),
            "metas": meta_catalog()}


DEX_PAYLOADS: dict[tuple[int, str], dict] = {}
DEX_PAYLOAD = build_dex_payload(dex)
DEX_PAYLOADS[(dex.gen, dex.chart)] = DEX_PAYLOAD


def dex_for(rules: Rules) -> Dex:
    if rules.gen not in AVAILABLE_GENS:
        raise ValueError(f"no data for the gen {rules.gen} pool")
    if rules.chart not in AVAILABLE_CHARTS:
        raise ValueError(f"no data for the {rules.chart} type chart")
    return Dex.load(rules.gen, rules.chart)


def dex_payload(gen: int, chart: str) -> dict:
    key = (gen, chart)
    if key not in DEX_PAYLOADS:
        DEX_PAYLOADS[key] = build_dex_payload(Dex.load(gen, chart))
    # Catalogs are live so a stale cached payload cannot hide newly registered entries.
    payload = dict(DEX_PAYLOADS[key])
    payload["bots"] = bot_catalog()
    payload["selectors"] = selector_catalog()
    payload["analyzers"] = analyzer_catalog()
    payload["predictors"] = predictor_catalog()
    payload["verifiers"] = verifier_catalog()
    payload["metas"] = meta_catalog()
    return payload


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

    def set_bot(self, bot_id: str) -> str:
        """Swap the opponent bot of a bot room before the battle (a new bot builds its own team)."""
        if self.mode != "bot":
            raise ValueError("only bot rooms have an opponent bot")
        if self.battle is not None:
            raise ValueError("battle already started")
        bot_cls = BOTS.get(bot_id)
        if bot_cls is None:
            raise ValueError("unknown bot")
        if not getattr(bot_cls, "available", True):
            raise ValueError(f"{bot_cls.name} is not available yet")
        bot = bot_cls(seed=self.seed)
        slot = Slot(bot.name, None, bot)
        slot.team = bot.team(self.dex, self.rules)
        self.slots[1] = slot
        self.bot_id = bot_id
        return bot.name

    def set_rules(self, rules: Rules) -> None:
        """Replace the rules before the battle starts; teams must be re-submitted (legality changed)."""
        if self.battle is not None:
            raise ValueError("battle already started")
        self.rules = rules
        for slot in self.slots:
            if slot is None:
                continue
            if slot.is_bot:
                slot.team = slot.bot.team(self.dex, rules)
            else:
                slot.team = None

    @property
    def dex(self) -> Dex:
        return dex_for(self.rules)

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
        self.battle = Battle(self.dex, self.slots[0].team, self.slots[1].team, seed=self.seed, names=names, rules=self.rules)
        self.battle.start()
        self.advance()

    def rules_view(self, side: int) -> dict:
        d = self.rules.to_dict()
        return {"summary": self.rules.summary(), "preset": self.rules.preset, "values": self.rules.values,
                "bannedSpecies": d["bannedSpecies"], "bannedMoves": d["bannedMoves"], "bannedItems": d["bannedItems"], "bannedAbilities": d["bannedAbilities"],
                "bans": self.rules.banlist(),
                "derived": self.rules.derived, "mechanics": self.rules.generation_mechanics, "gen": self.rules.gen, "chart": self.rules.chart,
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
                    if getattr(slot.bot, "needs_battle", False):         # search bots copy and simulate the battle
                        slot.pending = slot.bot.choose_in_battle(b, i, req)
                    else:
                        slot.pending = slot.bot.choose(observe(b, i), req)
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
    def view(self, side: int, since: int, analysis: str | None = None,
             prediction: str | None = None, rating: float = 1500,
             verify: str | None = None) -> dict:
        b = self.battle
        out = {
            "code": self.code, "mode": self.mode, "you": side,
            "players": [{"name": s.name if s else None, "isBot": bool(s and s.is_bot), "ready": bool(s and s.team is not None), "joined": s is not None}
                        for s in self.slots],
            "phase": "battle" if b else "teambuilder",
            "rules": self.rules_view(side),
            "botId": self.bot_id,
        }
        if b is None:
            return out
        me, opp = b.sides[side], b.sides[1 - side]
        req = b.request(side)
        waiting = [self.slots[i].name for i in (0, 1) if b.request(i).kind not in ("wait", "end") and self.slots[i].pending is None and i != side]
        obs = observe(b, side)
        out["battle"] = {
            "turn": b.turn, "phase": b.phase, "ended": b.ended,
            "winner": None if b.winner is None else b.winner, "winnerName": None if b.winner is None else self.slots[b.winner].name,
            "weather": b.field.weather, "weatherTurns": b.field.weather_turns,
            "request": {"kind": req.kind, "actions": [self._action_view(a, me) for a in req.actions]},
            "waitingFor": waiting, "chosen": self.slots[side].pending is not None,
            "me": obs["me"], "opp": obs["opp"],
            "bag": [{"id": k, "name": BAG_ITEMS[k].name, "desc": BAG_ITEMS[k].desc, "count": n} for k, n in me.bag.items()] if b.rules["bag_items"] else None,
            "oppBag": obs["opp"]["bagCount"] if b.rules["bag_items"] else None,
            "log": b.log_lines[since:], "logLength": len(b.log_lines),
        }
        if analysis:
            out["battle"]["analysis"] = self._analysis(analysis, obs)
        if prediction:
            out["battle"]["prediction"] = self._predict(prediction, obs, req, rating)
        if verify:
            out["battle"]["verification"] = self._verify(verify, obs, req)
        return out

    def _analysis(self, analyzer_id: str, obs: dict) -> dict:
        """Run an opponent analyzer on this side's observation only (never the raw Battle)."""
        cls = ANALYZERS.get(analyzer_id)
        if cls is None:
            return {"error": f"unknown analyzer {analyzer_id!r}"}
        if not getattr(cls, "available", True):
            return {"error": f"{cls.name} is not available yet"}
        try:
            return cls().analyze(obs, self.dex, self.rules)
        except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as e:
            return {"error": f"{cls.name} failed: {e}"}

    def _predict(self, predictor_id: str, obs: dict, req, rating: float) -> dict:
        cls = PREDICTORS.get(predictor_id)
        if cls is None:
            return {"error": f"unknown predictor {predictor_id!r}"}
        if not getattr(cls, "available", True):
            return {"error": f"{cls.name} is not available yet"}
        try:
            return cls().predict(obs, req, self.dex, self.rules, rating)
        except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as e:
            return {"error": f"{cls.name} failed: {e}"}

    def _verify(self, verifier_id: str, obs: dict, req) -> dict:
        cls = VERIFIERS.get(verifier_id)
        if cls is None:
            return {"error": f"unknown verifier {verifier_id!r}"}
        if not getattr(cls, "available", True):
            return {"error": f"{cls.name} is not available yet"}
        try:
            return cls().verify(obs, req, self.dex, self.rules)
        except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as e:
            return {"error": f"{cls.name} failed: {e}"}

    @staticmethod
    def _action_view(a: Action, side) -> dict:
        d = {"kind": a.kind, "index": a.index}
        if a.kind == "move":
            d["moveId"] = a.move_id
        elif a.kind == "switch":
            d["species"] = side.team[a.index].name
        elif a.kind == "item":
            d["itemId"] = a.item_id
            d["itemName"] = BAG_ITEMS[a.item_id].name
            d["target"] = side.team[a.index].name
        return d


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
    validate_team(dex_for(rules), team, rules)
    return team


def _parse_rules(raw) -> Rules:
    try:
        r = Rules.from_dict(raw) if raw else Rules()
        dex_for(r)   # the pool's data must exist
        return r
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
    try:
        gen = int(request.args.get("gen", 3) or 3)
    except ValueError:
        return _err("gen must be an integer", 400)
    chart = request.args.get("chart") or DEFAULT_CHART.get(gen, "gen2_5")
    if gen not in AVAILABLE_GENS or chart not in AVAILABLE_CHARTS:
        return _err(f"no data for generation {gen} / chart {chart}", 404)
    return jsonify(dex_payload(gen, chart))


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


@app.post("/api/rules/random")
def api_rules_random():
    """A random valid ruleset: each implemented field is drawn independently."""
    try:
        r = Rules.sample(random.Random(secrets.randbits(31)))
        dex_for(r)                      # only offer rulesets whose pool we actually have
    except (ValueError, TypeError) as e:
        return _err(str(e))
    return jsonify({"ok": True, "rules": r.to_dict(), "derived": r.derived,
                    "summary": r.summary(), "mechanics": r.generation_mechanics})


@app.post("/api/random_team")
def api_random_team():
    body = request.get_json(silent=True) or {}
    try:
        rules = _parse_rules(body.get("rules"))
        team = random_team(dex_for(rules), seed=secrets.randbits(31), rules=rules)
    except ValueError as e:
        return _err(str(e))
    return jsonify({"team": [p.to_dict() for p in team]})


@app.post("/api/team/build")
def api_build_team():
    """Build a team with one of the registered selectors (random / heuristic / model)."""
    body = request.get_json(silent=True) or {}
    selector_id = body.get("selector", "random")
    cls = SELECTORS.get(selector_id)
    if cls is None:
        return _err(f"unknown team selector {selector_id!r}")
    if not getattr(cls, "available", True):
        return _err(f"{cls.name} is not available yet")
    try:
        rules = _parse_rules(body.get("rules"))
        rng = secrets.SystemRandom()
        team = cls().build(dex_for(rules), rules, rng)
        validate_team(dex_for(rules), team, rules)
    except TeamValidationError as e:
        return jsonify({"error": "; ".join(e.problems)}), 400
    except (ValueError, NotImplementedError) as e:
        return _err(str(e))
    return jsonify({"selector": selector_id, "team": [p.to_dict() for p in team]})


@app.post("/api/meta")
def api_meta():
    """Predicted species usage for the posted ruleset (roadmap model J)."""
    body = request.get_json(silent=True) or {}
    meta_id = body.get("meta", "heuristic")
    cls = METAS.get(meta_id)
    if cls is None:
        return _err(f"unknown metagame helper {meta_id!r}")
    if not getattr(cls, "available", True):
        return _err(f"{cls.name} is not available yet")
    try:
        rules = _parse_rules(body.get("rules"))
        out = cls().predict(dex_for(rules), rules, int(body.get("limit") or 12))
    except (ValueError, NotImplementedError) as e:
        return _err(str(e))
    return jsonify(out)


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
            slot.team = bot.team(room.dex, rules)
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


@app.post("/api/room/<code>/bot")
def api_set_bot(code):
    """Room creator picks a different opponent bot before the battle."""
    body = request.get_json(force=True) or {}
    with LOCK:
        try:
            room = _room(code)
            if room.side_of(body.get("token", "")) != 0:
                return _err("only the room creator can change the bot")
            name = room.set_bot(str(body.get("bot") or ""))
        except ValueError as e:
            return _err(str(e))
        return jsonify({"ok": True, "bot": room.bot_id, "name": name})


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
    return jsonify({"code": room.code, "token": token, "side": side, "mode": room.mode, "rules": room.rules_view(side)})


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


@app.post("/api/room/<code>/validate")
def api_validate_for_room(code):
    """Validate a team against the room's own rules.

    The team builder uses this instead of ``/api/validate`` so the Validate
    button and the Ready button can never disagree: both check the ruleset the
    room is actually holding, not a copy the browser sent along.
    """
    body = request.get_json(force=True) or {}
    with LOCK:
        try:                                  # an unknown room or token is an error, not a team problem
            room = _room(code)
            room.side_of(body.get("token", ""))
        except ValueError as e:
            return _err(str(e), 404)
        try:
            _parse_team(body.get("team"), room.rules)
        except TeamValidationError as e:
            return jsonify({"ok": False, "problems": e.problems, "summary": room.rules.summary()})
        except ValueError as e:
            return jsonify({"ok": False, "problems": [str(e)], "summary": room.rules.summary()})
        return jsonify({"ok": True, "problems": [], "summary": room.rules.summary()})


@app.get("/api/room/<code>/state")
def api_state(code):
    token = request.args.get("token", "")
    since = int(request.args.get("since", 0) or 0)
    analysis = request.args.get("analysis") or None
    prediction = request.args.get("prediction") or None
    verify = request.args.get("verify") or None
    try:
        rating = float(request.args.get("rating") or 1500)
    except (TypeError, ValueError):
        rating = 1500
    with LOCK:
        try:
            room = _room(code)
            side = room.side_of(token)
            return jsonify(room.view(side, since, analysis, prediction, rating, verify))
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
            elif kind == "item":
                action = Action.item(str(a.get("itemId", "")), int(a.get("index", 0)))
            else:
                return _err("unknown action kind")
            room.submit(side, action)
        except ValueError as e:
            return _err(str(e))
    return jsonify({"ok": True})


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="RareCandyRL local battle server. Leave this process running and open the printed URL yourself.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--open", action="store_true", help="open the local URL in a browser (off by default)")
    args = ap.parse_args()
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    app.config["PORT"] = args.port
    local = f"http://127.0.0.1:{args.port}"
    print(f"Serving from {ROOT}", flush=True)
    print(f"Leave this window open. In your browser open:  {local}", flush=True)
    print(f"LAN (other devices):  http://{_lan_ip()}:{args.port}", flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(local)
    try:
        # Never use the reloader: the parent process would exit immediately and
        # look like a page/window that opened and closed.
        app.run(host=args.host, port=args.port, debug=args.debug, threaded=True,
                use_reloader=False)
    except OSError as e:
        print(f"Could not start the server on port {args.port}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
