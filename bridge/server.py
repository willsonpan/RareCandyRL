"""Showdown-protocol façade for the RareCandy engine (Metamon wrapper, Step 2).

To poke_env / Metamon clients this looks like a local Pokémon Showdown server;
battles run in a pluggable backend (see Backend below):
    bridge/toy_battle.py     protocol-shaped stand-in, for transport tests
    bridge/engine_battle.py  our engine through bridge/protocol.py (next step)

Frame shapes and their order are copied from frames recorded against the real
server (frames_challenge.txt, frames_ladder.txt; Showdown d62d3a398). The rule:
clients get only what they have seen from the real server, in the same order.

    python -m bridge.server --backend toy      # binds :8000, so stop Showdown first
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import secrets
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from bridge.teams import to_id, unpack

log = logging.getLogger("bridge.server")

# ------------------------------------------------------------ recorded constants
SETTINGS = ('{"blockChallenges":false,"blockPMs":false,"ignoreTickets":false,'
            '"hideBattlesFromTrainerCard":false,"blockInvites":false,"doNotDisturb":false,'
            '"blockFriendRequests":false,"allowFriendNotifications":false,'
            '"displayBattlesToFriends":false,"hideLogins":false,"hiddenNextBattle":false,'
            '"inviteOnlyNextBattle":false,"language":null}')
CUSTOMGROUPS = ('[{"symbol":"~","name":"Administrator","type":"leadership"},'
                '{"symbol":"#","name":"Room Owner","type":"leadership"},'
                '{"symbol":"★","name":"Host","type":"leadership"},'
                '{"symbol":"@","name":"Moderator","type":"staff"},'
                '{"symbol":"%","name":"Driver","type":"staff"},'
                '{"symbol":"*","name":"Bot","type":"normal"},'
                '{"symbol":"☆","name":"Player","type":"normal"},'
                '{"symbol":"+","name":"Voice","type":"normal"},'
                '{"symbol":"^","name":"Prize Winner","type":"normal"},'
                '{"symbol":"whitelist","name":"Whitelist","type":"normal"},'
                '{"symbol":" ","name":null,"type":"normal"},'
                '{"symbol":"‽","name":"Locked","type":"punishment"},'
                '{"symbol":"!","name":"Muted","type":"punishment"}]')

GEN1_RULES = (
    "Desync Clause Mod: Desyncs changed to move failure.",
    "HP Percentage Mod: HP is shown in percentages",
    "Endless Battle Clause: Forcing endless battles is banned",
    "Sleep Clause Mod: Limit one foe put to sleep",
    "Freeze Clause Mod: Limit one foe frozen",
    "Species Clause: Limit one of each Pokémon",
    "OHKO Clause: OHKO moves are banned",
    "Evasion Moves Clause: Evasion moves are banned",
)
GEN2_RULES = (
    "HP Percentage Mod: HP is shown in percentages",
    "Beat Up Nicknames Mod: Beat Up will not reveal any party members",
    "Endless Battle Clause: Forcing endless battles is banned",
    "Sleep Clause Mod: Limit one foe put to sleep",
    "Freeze Clause Mod: Limit one foe frozen",
    "Species Clause: Limit one of each Pokémon",
    "OHKO Clause: OHKO moves are banned",
    "Evasion Items Clause: Evasion items are banned",
    "Evasion Moves Clause: Evasion moves are banned",
)
GEN3_RULES = (
    "HP Percentage Mod: HP is shown in percentages",
    "Beat Up Nicknames Mod: Beat Up will not reveal any party members",
    "Endless Battle Clause: Forcing endless battles is banned",
    "Sleep Clause Mod: Limit one foe put to sleep",
    "Switch Priority Clause Mod: Faster Pokémon switch first",
    "Species Clause: Limit one of each Pokémon",
    "OHKO Clause: OHKO moves are banned",
    "Evasion Items Clause: Evasion items are banned",
    "Evasion Moves Clause: Evasion moves are banned",
    "One Boost Passer Clause: Limit one Baton Passer that has a way to boost its stats",
    "Freeze Clause Mod: Limit one foe frozen",
    "Baton Pass Stat Clause: No Baton Passer may have a way to boost its Speed",
)


@dataclass(frozen=True)
class Format:
    id: str
    gen: int
    name: str
    rules: tuple = ()


FORMATS = {
    "gen1ou": Format("gen1ou", 1, "[Gen 1] OU", GEN1_RULES),
    "gen2ou": Format("gen2ou", 2, "[Gen 2] OU", GEN2_RULES),
    "gen3ou": Format("gen3ou", 3, "[Gen 3] OU", GEN3_RULES),
}
TURN_LIMIT = 1000
QUIET = {"leave", "timer", "join", "part", "noreply", "cmd", "autojoin", "away", "back",
         "blockchallenges", "unblockchallenges"}


# ------------------------------------------------------------ backend contract
class Backend(Protocol):
    """What the server needs from a battle. Sides are 0 (p1) and 1 (p2).

    ended, winner    winner is 0 or 1, or None for a tie; read once ended is True.
    updates(side)    log lines since the previous call, as `side` sees them. The first
                     call returns '|start' .. '|turn|1'. Never |win| or |tie: the
                     server owns endings (it also enforces the turn limit).
    request(side)    the Showdown request for `side` without rqid ('side.name' may be
                     ''), or None once the battle has ended.
    check(side, c)   validate the argument of /choose. (None, False) = accepted;
                     (error, False) = rejected with Showdown's error text;
                     (error, True) = Showdown's [Unavailable choice] path: hidden info
                     was just revealed (e.g. a trap), so the server re-sends request().
    commit(choices)  resolve, once every side whose request isn't 'wait' has an
                     accepted choice.
    """
    ended: bool
    winner: Optional[int]

    def updates(self, side: int) -> list[str]: ...
    def request(self, side: int) -> Optional[dict]: ...
    def check(self, side: int, choice: str) -> tuple[Optional[str], bool]: ...
    def commit(self, choices: dict[int, str]) -> None: ...


Factory = Callable[[str, tuple, int], Backend]       # (format, (team1, team2), seed)
Assigner = Callable[[str, int], tuple[str, str]]     # (format, game index) -> packed teams


def turn_limit_lines(turn: int, limit: int = TURN_LIMIT) -> tuple[list[str], bool]:
    """Showdown's turn limit (sim/battle.ts maybeTriggerEndlessBattleClause): turn `limit` is still
    played, after a final '0 turns' warning; the game ties when turn limit+1 would start.
    Warnings every 100 turns from limit-500, every 10 from limit-100, every turn from limit-10."""
    if turn > limit:
        return [f"|message|It is turn {limit}. You have hit the turn limit!"], True
    left = limit - turn
    if left <= 500 and (turn % 100 == 0 or (left <= 100 and turn % 10 == 0) or left <= 10):
        text = "1 turn" if left == 1 else f"{left} turns"
        return [f"|bigerror|You will auto-tie if the battle doesn't end in {text} (on turn {limit})."], False
    return [], False


def basic_validate(fmt: str, team: list[dict]) -> list[str]:
    """Shape checks only, until the engine's validator is wired in. Calibration
    teams are pre-validated by Showdown (bridge/compete_ref.py)."""
    errors = []
    if not team:
        errors.append("Your team is empty.")
    if len(team) > 6:
        errors.append(f"You may only bring up to 6 Pokémon (your team has {len(team)}).")
    species = [to_id(s["species"]) for s in team]
    if len(set(species)) < len(species):
        errors.append("You are limited to one of each Pokémon by Species Clause.")
    return errors


def _json(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _turn_of(lines: list[str]) -> Optional[int]:
    for line in reversed(lines):
        if line.startswith("|turn|"):
            return int(line[6:])
    return None


def _splice_turn(lines, turn, extra, drop_turn):
    tag = f"|turn|{turn}"
    i = max(i for i, line in enumerate(lines) if line == tag)
    return lines[:i] + extra + ([] if drop_turn else [tag]) + lines[i + 1:]


# ------------------------------------------------------------ users and rooms
@dataclass(eq=False)
class User:
    name: str
    outbox: asyncio.Queue
    avatar: str = "1"
    named: bool = False
    team: str = ""
    searching: Optional[str] = None
    challenges: dict = field(default_factory=dict)     # incoming: challenger id -> format
    rooms: set = field(default_factory=set)

    @property
    def id(self) -> str:
        return to_id(self.name)

    def send(self, frame: str) -> None:
        self.outbox.put_nowait(frame)

    def updateuser(self) -> str:
        return f"|updateuser| {self.name}|{int(self.named)}|{self.avatar}|{SETTINGS}"


class Room:
    def __init__(self, server, rid, fmt, players, backend, sizes, rated):
        self.server, self.id, self.fmt, self.players = server, rid, fmt, players
        self.backend, self.sizes, self.rated = backend, sizes, rated
        self.rqid = 1                       # the real server's first request carries rqid 2
        self.requests: list[Optional[dict]] = [None, None]
        self.pending: dict[int, str] = {}
        self.turn, self.warnings = 1, 0
        self.error = self.ended = False
        self.species = ()

    @property
    def title(self) -> str:
        return f"{self.fmt.name} Battle" + ("*" if self.rated else "")

    def frame(self, lines) -> str:
        return "\n".join([f">{self.id}", *lines])

    def side_of(self, user) -> Optional[int]:
        return next((i for i, p in enumerate(self.players) if p is user), None)

    def start(self, notice: Optional[str]) -> None:
        p1, p2 = self.players
        rating, ts = ("1000" if self.rated else ""), int(time.time())
        for u in self.players:                          # recorded: games:null, then the game twice
            u.send(self.server.updatesearch(u))
        for u in self.players:
            u.rooms.add(self.id)
        for u in self.players:
            u.send(self.server.updatesearch(u))
            u.send(self.server.updatesearch(u))
        title = ["|init|battle", f"|title|{p1.name} vs. {p2.name}", f"|j|☆{p1.name}"]
        p1.send(self.frame(title + [""]))
        p1.send(self.frame([f"|j|☆{p2.name}"]))
        p2.send(self.frame(title + [f"|j|☆{p2.name}", ""]))
        head = [f"|player|p2|{p2.name}|{p2.avatar}|{rating}", f"|gen|{self.fmt.gen}",
                f"|tier|{self.fmt.name}"] + (["|rated|"] if self.rated else [])
        head += [f"|rule|{r}" for r in self.fmt.rules]
        head += ["|", f"|t:|{ts}", f"|teamsize|p1|{self.sizes[0]}", f"|teamsize|p2|{self.sizes[1]}"]
        for side, u in enumerate(self.players):
            if notice:
                u.send(notice)
            u.send(self.frame([f"|t:|{ts}", "|gametype|singles"]))
            u.send(self.frame([f"|player|p1|{p1.name}|{p1.avatar}|{rating}"]))
            u.send(self.frame(head + self.backend.updates(side)))
        self.send_requests()

    def log_state(self, side: int, user) -> None:
        """Ground truth for the bot client check (off unless --state-log is given): the engine's observe() view of
        this side at the moment of a request. The client's rebuilt view is compared with it."""
        if not self.server.state_log_path:
            return
        battle = getattr(self.backend, "battle", None)
        if battle is None:
            return
        from engine import observe
        row = {"room": self.id, "turn": battle.turn, "side": side, "user": user.name,
               "observe": observe(battle, side)}
        with open(self.server.state_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def send_requests(self, only: Optional[int] = None, update: bool = False) -> None:
        for side, user in enumerate(self.players):
            if only is not None and side != only:
                continue
            req = self.backend.request(side)
            self.requests[side] = req
            if req is None:
                continue
            if not update and not req.get("wait"):      # only the requests the client answers (see bridge/bot_check.py)
                self.log_state(side, user)
            req = dict(req)
            if "side" in req:
                req["side"] = {**req["side"], "name": user.name}
            if update:
                req["update"] = True
            self.rqid += 1
            req["rqid"] = self.rqid
            user.send(self.frame(["|request|" + _json(req)]))
            house = self.server.houses.get(user.id)
            if house is not None and not req.get("wait"):
                house.on_request(self, side, self.requests[side])

    def choose(self, user, arg: str) -> None:
        side = self.side_of(user)
        if side is None:
            return
        head, sep, tail = arg.rpartition("|")           # web client appends |rqid; poke_env doesn't
        choice = (head if sep and tail.isdigit() else arg).strip()
        req = self.requests[side]
        if self.ended or req is None or req.get("wait"):
            user.send(self.frame(["|error|[Invalid choice] There's nothing to choose"]))
            return
        error, reveal = self.backend.check(side, choice)
        if error:
            user.send(self.frame([f"|error|{error}"]))
            if reveal:
                self.server.stats["reveals"] += 1
                self.send_requests(only=side, update=True)
            return
        self.server.log_decision(self, user, side, choice, req)
        self.pending[side] = choice
        needed = {s for s, r in enumerate(self.requests) if r and not r.get("wait")}
        if needed <= self.pending.keys():
            self.advance()

    def advance(self) -> None:
        choices, self.pending = self.pending, {}
        self.requests = [None, None]
        result = None                                   # ("win", side) or ("tie", None)
        try:
            self.backend.commit(choices)
            out = [self.backend.updates(s) for s in (0, 1)]
        except Exception:                               # flagged in results, never silent
            log.exception("backend failed in %s; ending it as a tie", self.id)
            self.server.stats["errors"] += 1
            self.error, out, result = True, [[], []], ("tie", None)
        if result is None and self.backend.ended:
            w = self.backend.winner
            result = ("tie", None) if w is None else ("win", w)
        if result is None:
            turn = _turn_of(out[0])
            if turn is not None:
                extra, tie = turn_limit_lines(turn, self.server.turn_limit)
                if not tie:
                    self.turn = turn
                if extra:
                    self.warnings += extra[0].startswith("|bigerror|")
                    out = [_splice_turn(lines, turn, extra, tie) for lines in out]
                if tie:
                    result = ("tie", None)
        ts = int(time.time())
        for side, user in enumerate(self.players):
            lines = ["|", f"|t:|{ts}", *out[side]]
            if result:
                lines += ["|", f"|win|{self.players[result[1]].name}" if result[0] == "win" else "|tie"]
            user.send(self.frame(lines))
        if result:
            self.finish(result)
        else:
            self.send_requests()

    def forfeit(self, user) -> None:
        side = self.side_of(user)
        if side is None or self.ended:
            return
        self.forfeited = user.name
        lines = ["|", f"|t:|{int(time.time())}", f"|-message|{user.name} forfeited.",
                 "|", f"|win|{self.players[1 - side].name}"]
        for u in self.players:
            u.send(self.frame(lines))
        self.finish(("win", 1 - side))

    def finish(self, result) -> None:
        self.ended, self.requests = True, [None, None]
        winner = self.players[result[1]].name if result[0] == "win" else None
        self.server.record(self, winner)
        self.server.rooms.pop(self.id, None)
        for u in self.players:
            u.rooms.discard(self.id)
            u.send(self.server.updatesearch(u))
            if u.id in self.server.houses:
                self.server.houses[u.id].forget(self.id)


# ------------------------------------------------------------ server
class Server:
    def __init__(self, factory: Factory, formats=("gen1ou", "gen2ou", "gen3ou"), *,
                 assign: Optional[Assigner] = None, seed: int = 7_700_000,
                 turn_limit: int = TURN_LIMIT, validate=None, results_path=None, fail_fast: bool = True,
                 decision_log_path=None, decision_user=None, decision_value=None, state_log_path=None):
        self.factory, self.assign, self.seed, self.turn_limit = factory, assign, seed, turn_limit
        self.formats = {f: FORMATS[f] for f in formats}
        self.validate = validate or basic_validate
        self.results_path = results_path
        self.decision_log_path, self.decision_user = decision_log_path, decision_user
        self.state_log_path = state_log_path      # ground truth for the real-Showdown bot client (see bridge/bot_client.py)
        self.decision_value = decision_value      # (battle, side) -> float, or None: I2's value-net column
        self.users: dict[str, User] = {}
        self.queues: dict[str, list[User]] = {f: [] for f in self.formats}
        self.rooms: dict[str, Room] = {}
        self.games = self.guests = 0
        self.results: list[dict] = []
        self.stats: Counter = Counter()
        self.fail_fast = fail_fast
        self.failed = asyncio.Event()
        self.houses: dict[str, object] = {}       # user id -> HousePlayer
        self.seen_quiet: set[str] = set()

    def add_house(self, house) -> None:
        """Put our bot in the lobby: it accepts every challenge (bridge/house.py)."""
        self.houses[house.user.id] = house
        self.users[house.user.id] = house.user

    def log_decision(self, room, user, side: int, choice: str, req) -> None:
        """Decision log for the Phase 2 probe (off unless --decision-log is given).

        One JSON line per accepted choice of --decision-user: the room and turn, the choice
        string as received, the request the choice answered, and the engine state encoded
        with battle_bot.state_features.encode_state (None when the backend has no engine).
        With decision_value set (--decision-value), the row carries "v" instead: the value of the
        state for this side, from the engine state, and no features (the probe's join needs neither)."""
        if not self.decision_log_path or to_id(user.name) != to_id(self.decision_user or ""):
            return
        row = {"t": time.time(), "room": room.id, "turn": room.turn, "user": user.name,
               "side": side, "arg": choice, "request": req, "features": None}
        battle = getattr(room.backend, "battle", None)
        if battle is not None and self.decision_value is not None:
            try:
                row["v"] = float(self.decision_value(battle, side))
            except Exception as exc:                      # recorded, never silent
                row["v_error"] = repr(exc)
                self.stats["v_errors"] += 1
        elif battle is not None:
            try:
                import numpy as np
                from battle_bot.state_features import encode_state
                row["features"] = [np.asarray(a).tolist() for a in encode_state(battle, side)]
            except Exception as exc:                      # recorded, never silent
                row["feature_error"] = repr(exc)
                self.stats["feature_errors"] += 1
            try:                                       # Phase A: the reference options (Greedy, MaxDamage) in this state
                from battle_bot.behavior import make_policy
                from battle_bot.student_policy import option_actions
                options = option_actions(battle, side)
                for name in ("greedy", "maxdamage"):
                    act = make_policy(name, battle.dex, battle.rules, self.seed)(battle, side)
                    row[f"{name}_option"] = next((k for k, a in options.items() if a == act), None)
            except Exception as exc:                  # recorded, never silent
                row["reference_error"] = repr(exc)
                self.stats["reference_errors"] = self.stats.get("reference_errors", 0) + 1
        with open(self.decision_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        self.stats["decisions_logged"] += 1

    # -- connection
    async def serve_ws(self, ws, path=None):
        self.guests += 1
        user = User(name=f"Guest {self.guests}", outbox=asyncio.Queue())
        writer = asyncio.create_task(_drain(ws, user.outbox))
        user.send(f"{user.updateuser()}\n|customgroups|{CUSTOMGROUPS}\n|formats|{self.formats_line()}")
        user.send(f"|challstr|4|{secrets.token_hex(128)}")
        try:
            async for raw in ws:
                try:
                    self.dispatch(user, raw if isinstance(raw, str) else raw.decode())
                except Exception:
                    log.exception("while handling %r from %s", raw[:120], user.name)
        except Exception as exc:
            log.debug("connection of %s closed: %s", user.name, exc)
        finally:
            self.disconnect(user)
            writer.cancel()

    def dispatch(self, user: User, raw: str) -> None:
        log.debug("%s -> %r", user.name, raw[:200])
        room, _, text = raw.partition("|")
        for line in text.split("\n"):
            if line.startswith("/"):                     # anything else is chat; ignored
                cmd, _, arg = line[1:].partition(" ")
                self.command(user, room, cmd.lower(), arg.strip())

    def command(self, user: User, room: str, cmd: str, arg: str) -> None:
        if cmd == "trn":
            self.login(user, arg.split(",")[0].strip())
        elif cmd == "utm":
            user.team = "" if arg == "null" else arg
        elif cmd == "avatar":
            user.avatar = arg.split(",")[0].strip() or user.avatar
            user.send(user.updateuser())
        elif cmd == "challenge":
            target, _, fmt = arg.partition(",")
            self.challenge(user, to_id(target), fmt.strip().split("@@@")[0])
        elif cmd == "accept":
            self.accept(user, to_id(arg))
        elif cmd in ("reject", "cancelchallenge"):
            self.drop_challenge(user, to_id(arg), cmd)
        elif cmd == "search":
            self.search(user, arg)
        elif cmd == "cancelsearch":
            self.cancel_search(user)
        elif cmd in ("choose", "forfeit"):
            r = self.rooms.get(room)
            if r is not None:
                r.choose(user, arg) if cmd == "choose" else r.forfeit(user)
        elif cmd in QUIET:
            if cmd not in self.seen_quiet:                # once per command, to spot what clients expect
                self.seen_quiet.add(cmd)
                log.info("first /%s from %s (ignored): %s", cmd, user.name, arg[:120])
        else:
            log.warning("ignored /%s %s from %s (room %r)", cmd, arg[:80], user.name, room)

    def login(self, user: User, name: str) -> None:
        uid = to_id(name)
        if not uid:
            return
        other = self.users.get(uid)
        if other is not None and other is not user:
            user.send(f'|nametaken|{name}|Someone is already using the name "{name}".')
            return
        if user.named:
            self.users.pop(user.id, None)
        user.name, user.named = name, True
        self.users[uid] = user
        user.send(self.updatesearch(user))
        user.send(user.updateuser())

    def disconnect(self, user: User) -> None:
        self.cancel_search(user, notify=False)
        for rid in list(user.rooms):
            room = self.rooms.get(rid)
            if room and not room.ended:
                room.error = True                   # a dropped (or stall-killed) client is not a game result
                room.forfeit(user)
        if user.named and self.users.get(user.id) is user:
            del self.users[user.id]
        for other in self.users.values():
            other.challenges.pop(user.id, None)

    # -- matchmaking
    def challenge(self, user: User, target_id: str, fmt: str) -> None:
        target = self.users.get(target_id)
        if target is None or target is user:
            user.send(f"|popup|The user '{target_id}' was not found.")
            return
        if not (self.format_ok(user, fmt) and self.team_ok(user, fmt)):
            return
        target.challenges[user.id] = fmt
        for u in (user, target):
            u.send(f"|pm| {user.name}| {target.name}|/challenge {fmt}|{fmt}|||")
            u.send(f"|pm| {user.name}| {target.name}|/log {user.name} wants to battle!")
            if target.id in self.houses:              # our bot accepts every challenge
                self.accept(target, user.id)

    def accept(self, user: User, from_id: str) -> None:
        fmt = user.challenges.pop(from_id, None)
        challenger = self.users.get(from_id)
        if fmt is None or challenger is None:
            user.send(f"|popup|You have no pending challenge from {from_id}.")
            return
        if not self.team_ok(user, fmt):
            return
        for u in (user, challenger):
            u.send(f"|pm| {user.name}| {challenger.name}|/challenge")
        self.start_battle(fmt, challenger, user, rated=False)

    def drop_challenge(self, user: User, other_id: str, cmd: str) -> None:
        other = self.users.get(other_id)
        if other is None:
            return
        if cmd == "reject":
            user.challenges.pop(other_id, None)
            sender, receiver = other, user
        else:
            other.challenges.pop(user.id, None)
            sender, receiver = user, other
        for u in (user, other):
            u.send(f"|pm| {sender.name}| {receiver.name}|/challenge")

    def search(self, user: User, fmt: str) -> None:
        if not (self.format_ok(user, fmt) and self.team_ok(user, fmt)):
            return
        self.cancel_search(user, notify=False)
        queue = self.queues[fmt]
        if queue:                          # recorded: the later searcher is p1 and never
            other = queue.pop(0)           # sees itself "searching"
            other.searching = None
            self.start_battle(fmt, user, other, rated=True)
        else:
            user.searching = fmt
            queue.append(user)
            user.send(self.updatesearch(user))

    def cancel_search(self, user: User, notify: bool = True) -> None:
        if user.searching:
            queue = self.queues.get(user.searching, [])
            if user in queue:
                queue.remove(user)
            user.searching = None
        if notify:
            user.send(self.updatesearch(user))

    def format_ok(self, user: User, fmt: str) -> bool:
        if fmt in self.formats:
            return True
        user.send(f"|popup|The format '{fmt}' is not available here ({', '.join(self.formats)}).")
        return False

    def team_ok(self, user: User, fmt: str) -> bool:
        if self.assign or getattr(self.factory, "assigns_teams", False) or user.id in self.houses:
            return True                       # teams come from the façade, or it's our bot's own team
        try:
            errors = self.validate(fmt, unpack(user.team))
        except ValueError:
            errors = ["Your team could not be read."]
        if errors:
            user.send("|popup|Your team was rejected for the following reasons:||||"
                      + "||".join(f"- {e}" for e in errors))
            return False
        return True

    def start_battle(self, fmt: str, p1: User, p2: User, rated: bool) -> Optional[Room]:
        index = self.games
        self.games += 1
        rid = f"battle-{fmt}-{index + 1}"
        try:
            if getattr(self.factory, "assigns_teams", False):
                teams = ((), ())                          # the backend draws both teams itself
            else:
                if self.assign:
                    packed = self.assign(fmt, index)
                else:
                    packed = tuple(self.houses[u.id].team(fmt, index) if u.id in self.houses else u.team
                                   for u in (p1, p2))
                teams = (unpack(packed[0]), unpack(packed[1]))
            backend = self.factory(fmt, teams, self.seed + index)
            if hasattr(backend, "set_usernames"):
                backend.set_usernames((p1.name, p2.name))
        except Exception as exc:
            log.exception("could not start %s (%s vs %s)", rid, p1.name, p2.name)
            self.stats["errors"] += 1
            for u in (p1, p2):
                u.send(f"|popup|The battle could not start: {exc}")
            if self.fail_fast:
                self.failed.set()
            return None
        sizes = getattr(backend, "sizes", None) or (len(teams[0]), len(teams[1]))
        room = Room(self, rid, self.formats[fmt], (p1, p2), backend, sizes, rated)
        room.species = getattr(backend, "species", None) or \
            tuple(tuple(to_id(s["species"]) for s in t) for t in teams)
        room.assignment = getattr(backend, "assignment", None) or \
            (getattr(self.assign, "last", None) if self.assign else None)
        self.rooms[rid] = room
        notice = None if rated else (
            f"|pm| {p2.name}| {p1.name}|/nonotify {p2.name} accepted the challenge, "
            f'starting &laquo;<a href="/{rid}">{rid}</a>&raquo;')
        room.start(notice)
        return room

    # -- bookkeeping
    def updatesearch(self, user: User) -> str:
        games = {rid: self.rooms[rid].title for rid in user.rooms if rid in self.rooms}
        return "|updatesearch|" + _json({"searching": [user.searching] if user.searching else [],
                                          "games": games or None})

    def formats_line(self) -> str:
        return ",LL|,4|Past Gens OU|" + "|".join(f"{f.name},e" for f in self.formats.values())

    def record(self, room: Room, winner: Optional[str]) -> None:
        row = {"room": room.id, "format": room.fmt.id, "p1": room.players[0].name,
               "p2": room.players[1].name, "winner": winner, "turns": room.turn,
               "warnings": room.warnings, "error": room.error, "species": room.species,
               "assignment": getattr(room, "assignment", None), "forfeit": getattr(room, "forfeited", None)}
        for u in room.players:
            if u.id in self.houses:
                row.update(self.houses[u.id].room_stats(room.id))
        self.results.append(row)
        self.stats["games"] += 1
        log.info("%s %s vs %s -> %s (turn %d)", room.id, row["p1"], row["p2"], winner or "tie", room.turn)
        if self.results_path:
            with open(self.results_path, "a", encoding="utf-8") as f:
                f.write(_json(row) + "\n")


async def _drain(ws, outbox: asyncio.Queue) -> None:
    while True:
        frame = await outbox.get()
        try:
            await ws.send(frame)
        except Exception:
            return


def make_factory(backend: str, stall: bool = False, flips: str = "1", rules_seed: int = 7_770_000) -> Factory:
    if backend == "toy":
        from bridge.toy_battle import ToyBattle
        return lambda fmt, teams, seed: ToyBattle(fmt, teams, seed, stall=stall)
    from bridge import engine_battle
    if backend == "engine-random":
        return engine_battle.engine_teams_factory
    if backend == "random-rules":
        from bridge.rule_sweep import RuleSweep
        return RuleSweep(flips=flips, seed=rules_seed)
    return engine_battle.client_teams_factory


async def serve(server: Server, host: str = "localhost", port: int = 8000) -> None:
    import websockets
    async with websockets.serve(server.serve_ws, host, port, max_size=None, ping_interval=None):
        log.info("façade on ws://%s:%d/showdown/websocket (%s)", host, port, ", ".join(server.formats))
        await server.failed.wait()
        log.error("a battle could not start, so the façade is stopping (use --keep-going to log and continue)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Showdown-protocol façade whose battles run in our engine.")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", choices=("toy", "engine-random", "engine", "random-rules"), default="engine")
    ap.add_argument("--formats", default="gen1ou,gen2ou,gen3ou")
    ap.add_argument("--seed", type=int, default=7_700_000, help="game i uses seed + i")
    ap.add_argument("--results", help="append one JSON line per finished game to this file")
    ap.add_argument("--decision-log", help="Phase 2 probe: append one JSON line per accepted choice of --decision-user")
    ap.add_argument("--decision-user", help="user name whose choices --decision-log records (e.g. KakunaProbe)")
    ap.add_argument("--decision-value", help="with --decision-log: write each decision's value under this V network "
                                             "(battle_bot.vq_net checkpoint) instead of the engine features")
    ap.add_argument("--state-log", help="append each side's engine observe() view at every request (engine backend "
                    "only): the ground truth for bridge/bot_client.py's fidelity check")
    ap.add_argument("--toy-stall", action="store_true", help="toy backend: games never end (turn-limit tests)")
    ap.add_argument("--keep-going", action="store_true",
                    help="log battles that cannot start and keep serving, instead of stopping")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging, including every incoming message")
    # our bot in the lobby (bridge/house.py)
    ap.add_argument("--house", help="put our bot in the lobby under this name; it accepts every challenge")
    ap.add_argument("--house-spec", default="search:sharp:checkpoints/vq100k.pt",
                    help="battle_bot.h2h bot spec: 'greedy' or 'search:<spec>'")
    ap.add_argument("--house-team", choices=("model", "random"), default="model")
    ap.add_argument("--house-workers", type=int, default=2)
    ap.add_argument("--house-seed", type=int, default=7_750_000, help="our bot's seed block for this run")
    # team assignment
    ap.add_argument("--teams", choices=("own", "mirror"), default="own",
                    help="own: each side brings its team; mirror: assigned pairs, each played twice with sides swapped")
    ap.add_argument("--team-set", default="competitive_rc", help="mirror mode: team set under $METAMON_CACHE_DIR/teams")
    ap.add_argument("--mirror-seed", type=int, default=7_760_000, help="mirror mode: seed of the team pairs")
    # random-rules sweep (bridge/rule_sweep.py)
    ap.add_argument("--flips", default="1", help="random-rules backend: rules changed from Gen 3 OU (0, 1, ... or 'all')")
    ap.add_argument("--rules-seed", type=int, default=7_770_000,
                    help="random-rules backend: seed of the rule and team draws (the same for every matchup)")
    args = ap.parse_args(argv)
    if args.backend == "random-rules" and args.formats != "gen3ou":
        ap.error("the random-rules backend serves --formats gen3ou only")

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    assign = None
    if args.teams == "mirror" and args.backend != "random-rules":
        from bridge.house import MirrorAssigner
        assign = MirrorAssigner.from_set(args.team_set, seed=args.mirror_seed)
        log.info("mirror mode: team pairs from %s (seed %d)", args.team_set, args.mirror_seed)
    if args.backend == "random-rules":
        log.info("random rules: %s rules changed per pair (rules seed %d)", args.flips, args.rules_seed)
    decision_value = None
    if args.decision_value:
        if not args.decision_log:
            ap.error("--decision-value needs --decision-log")
        from battle_bot.vq_net import VQEvaluator
        evaluator = VQEvaluator(args.decision_value, threads=1)
        decision_value = lambda battle, side: float(evaluator.values([(battle, side)])[0])
        log.info("decision log: values from %s", args.decision_value)
    server = Server(make_factory(args.backend, args.toy_stall, args.flips, args.rules_seed),
                    args.formats.split(","), assign=assign, seed=args.seed, results_path=args.results,
                    fail_fast=not args.keep_going, decision_log_path=args.decision_log,
                    decision_user=args.decision_user, decision_value=decision_value,
                    state_log_path=args.state_log)
    if args.house:
        from bridge.house import HousePlayer
        house = HousePlayer(args.house, args.house_spec, args.house_team, args.house_workers, seed=args.house_seed)
        server.add_house(house)
        log.info("house player %s is in the lobby (%s, %s teams, %d workers)",
                 house.user.name, args.house_spec, args.house_team, args.house_workers)
    try:
        asyncio.run(serve(server, args.host, args.port))
    except KeyboardInterrupt:
        log.info("stopped: %s", dict(server.stats))
    if server.failed.is_set():
        raise SystemExit(3)

if __name__ == "__main__":
    main()