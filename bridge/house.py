"""Our bot inside the façade (Metamon wrapper, Step 4).

HousePlayer is a lobby user without a websocket: it accepts every challenge and plays its side straight
from the engine through battle_bot.h2h.make_bot, the same policy our own head-to-head evaluations use, so
it sees exactly what it sees there (its side's view) while the opponent plays through the Showdown
protocol. Decisions run in worker threads, so a slow search never stalls the server.

MirrorAssigner gives paired games: pair k is two teams drawn from a team set, played twice with sides
swapped, so team strength cancels out of the comparison.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bridge.engine_battle import _rules_and_dex
from bridge.team_audit import packed_from_file

log = logging.getLogger("bridge.house")
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def pack_sets(psets) -> str:
    """Engine PokemonSets -> a packed team with every field explicit (nothing left to format defaults)."""
    return "]".join("|".join([
        p.nickname or p.species, p.species, p.item or "", p.ability or "", ",".join(p.moves), p.nature or "",
        ",".join(str(p.evs.get(s, 0)) for s in STATS), p.gender or "",
        ",".join(str(p.ivs.get(s, 31)) for s in STATS), "", str(p.level), f"{p.happiness},,"]) for p in psets)


def attach_context(policy, context: dict) -> None:
    """Tell a bot which game it plays (room, pair, swap, k ...) if it wants to know (AdaptiveBot.set_context: the L7
    decision log records it so a game's result can be joined to its decisions)."""
    setter = getattr(policy, "set_context", None)
    if callable(setter):
        setter(context)


class _Sink:
    """The house player's outbox: it reads its battles from the engine, not from frames."""

    def put_nowait(self, frame) -> None:
        pass


class HousePlayer:
    def __init__(self, name: str = "RareCandy", spec: str = "search:sharp:checkpoints/vq100k.pt",
                 team: str = "model", workers: int = 2, seed: int = 7_750_000):
        from bridge.server import User
        self.user = User(name=name, outbox=_Sink(), named=True)
        self.spec, self.team_mode, self.seed = spec, team, seed
        self.pool = ThreadPoolExecutor(max(1, workers), thread_name_prefix="house")
        self.rooms: dict[str, dict] = {}         # room id -> {"policy", "greedy", "steps"}
        self.games = self.decisions = self.failures = 0
        self.seconds = 0.0
        self._selector = None

    def room_stats(self, room_id: str) -> dict:
        state = self.rooms.get(room_id) or {}
        return {"house_decisions": state.get("decisions", 0), "house_seconds": round(state.get("seconds", 0.0), 3)}

    # ---------------------------------------------------------------- teams (own-team mode)
    def team(self, fmt: str, index: int) -> str:
        rules, dex, _ = _rules_and_dex(fmt)
        rng = random.Random(self.seed + index)
        psets = None
        if self.team_mode == "model":
            from heuristics.select import ModelSelector
            if ModelSelector.available:
                self._selector = self._selector or ModelSelector()
                psets = self._selector.build(dex, rules, rng)
            else:
                log.warning("team model unavailable; %s brings a random team", self.user.name)
        if psets is None:
            from web.bots import random_team
            psets = random_team(dex, rng=rng, rules=rules)
        return pack_sets(psets)

    # ---------------------------------------------------------------- decisions
    def on_request(self, room, side: int, token) -> None:
        """Called by the room right after it sent this side a request (token = that request)."""
        state = self.rooms.get(room.id)
        if state is None:
            from battle_bot.h2h import make_bot
            battle = room.backend.battle
            seed = self.seed + self.games
            self.games += 1
            state = self.rooms[room.id] = {
                "policy": make_bot(self.spec, battle.dex, battle.rules, seed),
                "greedy": make_bot("greedy", battle.dex, battle.rules, seed),
                "steps": 0, "decisions": 0, "seconds": 0.0}
            attach_context(state["policy"], {"room": room.id, **(getattr(room.backend, "assignment", None) or {})})
        step = state["steps"]
        state["steps"] += 1
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(self.pool, self._decide, state, room.backend.battle, side, step)
        fut.add_done_callback(lambda f: self._submit(room, side, token, f))

    @staticmethod
    def _decide(state, battle, side, step):
        start, error = time.perf_counter(), None
        try:
            action = state["policy"](battle, side, step)
        except Exception as exc:                  # a bug in the bot must not freeze the room
            error = exc
            action = state["greedy"](battle, side, step)
        return action, error, time.perf_counter() - start

    def _submit(self, room, side, token, fut) -> None:
        action, error, seconds = fut.result()
        state = self.rooms.get(room.id)
        if state is not None:
            state["decisions"] += 1
            state["seconds"] += seconds
        self.decisions += 1
        self.seconds += seconds
        if error is not None:
            self.failures += 1
            log.error("%s: policy failed in %s (%r); played Greedy's choice", self.user.name, room.id, error)
        if self.decisions % 200 == 0:
            log.info("house %s: %d decisions, %.2f s mean, %d failures, %d games",
                     self.user.name, self.decisions, self.seconds / self.decisions, self.failures, self.games)
        if room.ended or room.requests[side] is not token:
            return                                # the request moved on while we were thinking
        choice = room.backend.views[side].choice_for(action) if action is not None else "default"
        room.choose(self.user, choice)

    def forget(self, room_id: str) -> None:
        self.rooms.pop(room_id, None)


class MirrorAssigner:
    """Paired team assignment: per format, games 2k and 2k+1 use the same two teams with sides swapped."""

    def __init__(self, team_dir_for, seed: int = 7_760_000):
        self.team_dir_for, self.seed = team_dir_for, seed
        self.count = collections.Counter()
        self.files: dict[str, list[Path]] = {}
        self.last = None

    @classmethod
    def from_set(cls, set_name: str, seed: int = 7_760_000) -> "MirrorAssigner":
        import os
        cache = Path(os.environ.get("METAMON_CACHE_DIR", Path.home() / "metamon_cache"))
        return cls(lambda fmt: cache / "teams" / set_name / fmt, seed)

    def __call__(self, fmt: str, index: int) -> tuple[str, str]:
        if fmt not in self.files:
            self.files[fmt] = sorted(Path(self.team_dir_for(fmt)).glob(f"*.{fmt}_team"))
            if len(self.files[fmt]) < 2:
                raise ValueError(f"mirror mode needs at least 2 {fmt} teams in {self.team_dir_for(fmt)}")
        pair, swap = divmod(self.count[fmt], 2)
        self.count[fmt] += 1
        a, b = random.Random(f"{self.seed}-{fmt}-{pair}").sample(self.files[fmt], 2)
        if swap:
            a, b = b, a
        self.last = {"pair": pair, "swap": swap, "p1_team": a.name, "p2_team": b.name}
        return packed_from_file(a), packed_from_file(b)