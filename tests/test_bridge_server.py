"""Step 2 transport tests: real poke_env clients against bridge.server + ToyBattle."""
from __future__ import annotations

import asyncio
import socket
import time

import pytest

from bridge.server import Server, turn_limit_lines
from bridge.teams import unpack
from bridge.toy_battle import ToyBattle

# The gen3 OU team recorded in frames_ladder.txt; its Dugtrio exercises the hidden-trap path.
# Packed form (what /utm carries) for the parser test. poke_env gets the export form:
# its ConstantTeambuilder only builds the .team list it needs at battle start from export text.
TEAM_PACKED = (
    "Zapdos||leftovers|pressure|thunderbolt,hiddenpowergrass,thunderwave,batonpass|Timid|4,,,252,,252||,2,,30,,|||]"
    "Dugtrio||choiceband|arenatrap|earthquake,beatup,hiddenpowerbug,aerialace|Jolly|136,252,,,24,96||,30,30,,30,|||]"
    "Swampert||leftovers|torrent|hydropump,icebeam,earthquake,protect|Relaxed|252,,212,,44,|||||]"
    "Celebi||leftovers|naturalcure|leechseed,batonpass,recover,psychic|Calm|252,,64,,192,||,0,,,,30|||]"
    "Tyranitar||leftovers|sandstream|rockslide,earthquake,hiddenpowerbug,focuspunch|Adamant|248,252,,,8,||,,,,30,30|||]"
    "Starmie||leftovers|naturalcure|hydropump,thunderbolt,icebeam,rapidspin|Timid|4,,,252,,252||,0,,,,|||"
)
TEAM_EXPORT = """
Zapdos @ Leftovers
Ability: Pressure
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
IVs: 2 Atk / 30 SpA
- Thunderbolt
- Hidden Power [Grass]
- Thunder Wave
- Baton Pass

Dugtrio @ Choice Band
Ability: Arena Trap
EVs: 136 HP / 252 Atk / 24 SpD / 96 Spe
Jolly Nature
IVs: 30 Atk / 30 Def / 30 SpD
- Earthquake
- Beat Up
- Hidden Power [Bug]
- Aerial Ace

Swampert @ Leftovers
Ability: Torrent
EVs: 252 HP / 212 Def / 44 SpD
Relaxed Nature
- Hydro Pump
- Ice Beam
- Earthquake
- Protect

Celebi @ Leftovers
Ability: Natural Cure
EVs: 252 HP / 64 Def / 192 SpD
Calm Nature
IVs: 0 Atk / 30 Spe
- Leech Seed
- Baton Pass
- Recover
- Psychic

Tyranitar @ Leftovers
Ability: Sand Stream
EVs: 248 HP / 252 Atk / 8 SpD
Adamant Nature
IVs: 30 SpD / 30 Spe
- Rock Slide
- Earthquake
- Hidden Power [Bug]
- Focus Punch

Starmie @ Leftovers
Ability: Natural Cure
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Hydro Pump
- Thunderbolt
- Ice Beam
- Rapid Spin
"""


# ---------------------------------------------------------------- pure checks
def test_unpack_recorded_team():
    team = unpack(TEAM_PACKED)
    assert [s["species"] for s in team] == ["Zapdos", "Dugtrio", "Swampert", "Celebi", "Tyranitar", "Starmie"]
    zapdos = team[0]
    assert zapdos["evs"] == {"hp": 4, "atk": 0, "def": 0, "spa": 252, "spd": 0, "spe": 252}
    assert zapdos["ivs"] == {"hp": 31, "atk": 2, "def": 31, "spa": 30, "spd": 31, "spe": 31}
    assert zapdos["nature"] == "Timid" and zapdos["level"] == 100
    assert team[2]["ivs"] is None          # Swampert has no IV field: the gen default applies


def test_turn_limit_schedule():
    warned = [t for t in range(1, 1002) if turn_limit_lines(t)[0] and not turn_limit_lines(t)[1]]
    assert len(warned) == 24 and warned[0] == 500 and warned[-1] == 1000   # as in calibration_ref.log
    assert turn_limit_lines(1001)[1] and not turn_limit_lines(1000)[1]     # turn 1000 is still played


# ---------------------------------------------------------------- poke_env clients
def _poke_env():
    try:
        from poke_env import AccountConfiguration as Account
    except ImportError:                                    # older poke_env
        from poke_env.player_configuration import PlayerConfiguration as Account
    try:
        from poke_env import ServerConfiguration
    except ImportError:
        from poke_env.server_configuration import ServerConfiguration
    from poke_env.player import RandomPlayer
    return Account, ServerConfiguration, RandomPlayer


def _players(port, tag):
    Account, ServerConfiguration, RandomPlayer = _poke_env()
    fields = getattr(ServerConfiguration, "_fields", None) or getattr(ServerConfiguration, "__dataclass_fields__", {})
    url = f"ws://localhost:{port}/showdown/websocket" if "websocket_url" in fields else f"localhost:{port}"
    cfg = ServerConfiguration(url, "https://play.pokemonshowdown.com/action.php?")
    players = []
    for i in range(2):
        kw = dict(server_configuration=cfg, battle_format="gen3ou", team=TEAM_EXPORT, max_concurrent_battles=5)
        try:
            players.append(RandomPlayer(account_configuration=Account(f"{tag}{i}", None), **kw))
        except TypeError:                                  # older poke_env
            players.append(RandomPlayer(player_configuration=Account(f"{tag}{i}", None), **kw))
    return players


def _run(play, stall=False, quiet_limit=30, timeout=300, factory=None, setup=None):
    """Start a façade (toy backend unless `factory` is given) on a free port, run play(port), stop it.

    `setup(server)` runs before any client connects (e.g. to add a house player). Fails fast when the
    server hears nothing from any client for `quiet_limit` seconds: a poke_env client that crashes logs
    its traceback and then waits forever, so silence means look at the captured log."""
    pytest.importorskip("poke_env")
    websockets = pytest.importorskip("websockets")
    server = Server(factory or (lambda fmt, teams, seed: ToyBattle(fmt, teams, seed, stall=stall)), ["gen3ou"])
    if setup:
        setup(server)
    last = [time.monotonic()]
    dispatch = server.dispatch

    def counting(user, raw):
        last[0] = time.monotonic()
        dispatch(user, raw)

    server.dispatch = counting
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]

    async def main():
        async with websockets.serve(server.serve_ws, "localhost", port, max_size=None, ping_interval=None):
            task = asyncio.ensure_future(play(port))
            start = time.monotonic()
            while not task.done():
                await asyncio.sleep(1)
                now = time.monotonic()
                if now - last[0] > quiet_limit or now - start > timeout:
                    task.cancel()
                    pytest.fail(f"clients silent for {now - last[0]:.0f}s after {len(server.results)} games "
                                f"(elapsed {now - start:.0f}s); see the captured log for a poke_env traceback")
            return task.result()

    return server, asyncio.run(main())


def test_challenges_100_games():
    async def play(port):
        a, b = _players(port, "chal")
        await a.battle_against(b, n_battles=100)
        return a, b

    server, (a, b) = _run(play)
    assert a.n_finished_battles == b.n_finished_battles == 100
    assert len(server.results) == 100 and server.stats["errors"] == 0
    assert a.n_won_battles + b.n_won_battles == 100                 # toy games never tie
    assert a.n_won_battles == sum(r["winner"] == a.username for r in server.results)
    assert server.stats["reveals"] > 0                               # the hidden-trap path ran


def test_ladder_20_games():
    async def play(port):
        a, b = _players(port, "lad")
        await asyncio.gather(a.ladder(20), b.ladder(20))
        return a, b

    server, (a, b) = _run(play)
    assert a.n_finished_battles == b.n_finished_battles == 20
    assert server.stats["errors"] == 0


def test_turn_limit_tie():
    async def play(port):
        a, b = _players(port, "tie")
        await a.battle_against(b, n_battles=1)
        return a, b

    server, (a, b) = _run(play, stall=True)
    for p in (a, b):                                     # a tie: finished, neither won nor lost
        assert p.n_finished_battles == 1 and p.n_won_battles == p.n_lost_battles == 0
    (row,) = server.results
    assert row["winner"] is None and row["turns"] == 1000 and row["warnings"] == 24

# ================================================================ exact-frame edge cases
import json


def _websockets():
    return pytest.importorskip("websockets")


def _has(text):
    return lambda frame: text in frame


def _req(frame):
    return json.loads(frame.split("|request|", 1)[1])


class Raw:
    """A bare websocket client that speaks the protocol by hand, for exact-frame checks."""

    def __init__(self, ws, name=""):
        self.ws, self.name = ws, name

    @classmethod
    async def connect(cls, port):
        ws = await _websockets().connect(f"ws://localhost:{port}/showdown/websocket", max_size=None)
        client = cls(ws)
        await client.until(_has("|challstr|"))
        return client

    @classmethod
    async def login(cls, port, name, team=TEAM_PACKED):
        client = await cls.connect(port)
        client.name = name
        await client.send(f"|/trn {name},0,")
        await client.until(_has(f"|updateuser| {name}|1|"))
        await client.send(f"|/utm {team}")
        return client

    async def send(self, text):
        await self.ws.send(text)

    async def until(self, pred, timeout=10):
        while True:
            frame = await asyncio.wait_for(self.ws.recv(), timeout)
            if pred(frame):
                return frame


async def _start(a, b):
    await a.send(f"|/challenge {b.name}, gen3ou")
    await b.until(_has(f"|pm| {a.name}| {b.name}|/challenge gen3ou"))
    await b.send(f"|/accept {a.name}")
    fa, fb = await a.until(_has("|request|")), await b.until(_has("|request|"))
    return fa.split("\n", 1)[0][1:], _req(fa), _req(fb)


def _serve(scenario):
    websockets = _websockets()
    server = Server(lambda fmt, teams, seed: ToyBattle(fmt, teams, seed), ["gen3ou"])
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]

    async def main():
        async with websockets.serve(server.serve_ws, "localhost", port, max_size=None, ping_interval=None):
            await asyncio.wait_for(scenario(port, server), timeout=60)

    asyncio.run(main())


def test_raw_choices_and_forfeit():
    async def scenario(port, server):
        a, b = await Raw.login(port, "rawa"), await Raw.login(port, "rawb")
        rid, ra, rb = await _start(a, b)
        assert ra["side"]["name"] == "rawa" and rb["side"]["name"] == "rawb"
        await a.send(f"{rid}|/choose move flamethrower")
        assert "Can't move: Zapdos doesn't have a move matching flamethrower" in await a.until(_has("|error|"))
        await a.send(f"{rid}|/choose switch zapdos")
        assert "can't switch to an active Pokémon" in await a.until(_has("|error|"))
        await a.send(f"{rid}|/choose move thunderbolt|{ra['rqid']}")     # web-client form: |rqid suffix
        await b.send(f"{rid}|/choose move 1")
        update = await a.until(_has("|turn|2"))
        assert update.startswith(f">{rid}\n|\n|t:|")
        assert _req(await a.until(_has("|request|")))["rqid"] > max(ra["rqid"], rb["rqid"])
        await b.send(f"{rid}|/forfeit")
        end = await a.until(_has("|win|rawa"))
        assert "|-message|rawb forfeited." in end
        await a.until(lambda f: f == '|updatesearch|{"searching":[],"games":null}')
        assert server.results[-1]["winner"] == "rawa" and server.results[-1]["forfeit"] == "rawb"
        assert server.results[-1]["error"] is False

    _serve(scenario)


def test_raw_hidden_trap():
    sets = TEAM_PACKED.split("]")
    dugtrio_lead = "]".join([sets[1], sets[0], *sets[2:]])

    async def scenario(port, server):
        a = await Raw.login(port, "trapa")
        b = await Raw.login(port, "trapb", team=dugtrio_lead)
        rid, ra, _ = await _start(a, b)
        assert ra["active"][0].get("maybeTrapped") is True
        await a.send(f"{rid}|/choose switch swampert")
        assert "[Unavailable choice] Can't switch: The active Pokémon is trapped" in await a.until(_has("|error|"))
        again = _req(await a.until(_has("|request|")))
        assert again["active"][0].get("trapped") is True and again.get("update") is True
        assert again["rqid"] > ra["rqid"]
        await a.send(f"{rid}|/choose switch swampert")
        assert "[Invalid choice] Can't switch: The active Pokémon is trapped" in await a.until(_has("|error|"))

    _serve(scenario)


def test_raw_lobby_errors():
    sets = TEAM_PACKED.split("]")

    async def scenario(port, server):
        a = await Raw.login(port, "loba")
        await a.send("|/challenge nobody, gen3ou")
        assert "The user 'nobody' was not found." in await a.until(_has("|popup|"))
        await Raw.login(port, "lobb")
        await a.send("|/challenge lobb, gen9ou")
        assert "not available" in await a.until(_has("|popup|"))
        c = await Raw.login(port, "lobc", team="]".join(sets + [sets[0]]))   # 7 sets, two Zapdos
        await c.send("|/search gen3ou")
        popup = await c.until(_has("|popup|"))
        assert "Your team was rejected" in popup and "Species Clause" in popup and "up to 6" in popup
        dup = await Raw.connect(port)
        await dup.send("|/trn loba,0,")
        assert (await dup.until(_has("|nametaken|"))).startswith("|nametaken|loba|")

    _serve(scenario)


def test_raw_disconnect_forfeits():
    async def scenario(port, server):
        a, b = await Raw.login(port, "disa"), await Raw.login(port, "disb")
        await _start(a, b)
        await b.ws.close()
        assert "|-message|disb forfeited." in await a.until(_has("|win|disa"))
        row = server.results[-1]
        assert row["winner"] == "disa" and row["forfeit"] == "disb"
        assert row["error"] is True              # a dropped client is not a game result: every loader skips it

    _serve(scenario)


def test_concurrent_pairs():
    async def play(port):
        pairs = [_players(port, f"c{k}x") for k in range(4)]
        await asyncio.gather(*(a.battle_against(b, n_battles=25) for a, b in pairs))
        return pairs

    server, pairs = _run(play)
    assert len(server.results) == 100 and server.stats["errors"] == 0
    for a, b in pairs:
        assert a.n_finished_battles == b.n_finished_battles == 25
        assert sum({r["p1"], r["p2"]} == {a.username, b.username} for r in server.results) == 25

MON_KEYS = {"ident", "details", "condition", "active", "stats", "moves", "baseAbility", "item", "pokeball"}
MOVE_KEYS = {"move", "id", "pp", "maxpp", "target", "disabled"}        # as in the recorded requests


def test_engine_requests_match_recorded_shape():
    pytest.importorskip("engine")
    import random
    import re
    from battle_bot.h2h import new_game
    from battle_bot.search import base_action
    from bridge.engine_battle import EngineBattle

    rng, checked = random.Random(3), 0
    for seed in range(7_700_900, 7_700_910):
        b, _, _ = new_game("gen3_ou", 0.0, seed)
        eb = EngineBattle(b)
        assert eb.updates(0)[0] == "|start"
        eb.updates(1)
        for _ in range(300):
            if eb.ended:
                break
            choices = {}
            for s in (0, 1):
                req = eb.request(s)
                if req is None:
                    continue
                assert "rqid" not in req
                assert all(set(mon) == MON_KEYS for mon in req["side"]["pokemon"]), req["side"]["pokemon"][0]
                for mv in req.get("active", [{}])[0].get("moves", []):
                    if mv["id"] not in ("struggle", "recharge"):
                        assert set(mv) == MOVE_KEYS, mv
                    if mv["id"].startswith("hiddenpower"):
                        assert mv["id"] == "hiddenpower" and re.fullmatch(r"Hidden Power [A-Z][a-z]+ \d+", mv["move"]), mv
                a = base_action(b, s, "greedy", rng)
                if a is not None and not req.get("wait"):
                    choices[s] = eb.views[s].choice_for(a)
                    assert eb.check(s, choices[s]) == (None, False)
                checked += 1
            eb.commit(choices)
            for s in (0, 1):
                assert not any(l.startswith(("|win|", "|tie", "|player|")) for l in eb.updates(s))
    assert checked > 200

def test_engine_backend_100_games():
    pytest.importorskip("engine")
    from bridge.engine_battle import engine_teams_factory

    async def play(port):
        a, b = _players(port, "eng")
        await a.battle_against(b, n_battles=100)
        return a, b

    server, (a, b) = _run(play, factory=engine_teams_factory, timeout=900)
    assert a.n_finished_battles == b.n_finished_battles == 100
    assert server.stats["errors"] == 0
    for r in server.results:                 # random play can stall into the turn limit; that's allowed
        assert r["turns"] <= 1000, r         # nothing runs past it
        if r["turns"] == 1000:
            assert r["warnings"] == 24, r    # and it got Showdown's full countdown

def test_engine_stats_match_recorded_requests():
    pytest.importorskip("engine")
    from pathlib import Path
    from bridge.engine_battle import build_battle
    from bridge.frame_diff import read

    checked = 0
    for name in ("frames_challenge.txt", "frames_ladder.txt"):
        path = Path(__file__).parent / "fixtures" / name
        if not path.exists():
            pytest.skip(f"copy {name} into tests/fixtures")
        for client, frames in read(path).items():
            packed = next((t[len("|/utm "):] for d, t in frames if d == ">>>" and t.startswith("|/utm ")), None)
            first = next((t for d, t in frames if d == "<<<" and "|request|" in t), None)
            if not packed or not first:
                continue
            recorded = json.loads(first.split("|request|", 1)[1])
            team = unpack(packed)
            ours = build_battle("gen3ou", (team, team), seed=1).request(0)
            rec = {m["ident"].split(": ", 1)[1]: m for m in recorded["side"]["pokemon"]}
            for mon in ours["side"]["pokemon"]:
                want = rec[mon["ident"].split(": ", 1)[1]]
                assert mon["stats"] == want["stats"], (client, mon["ident"], mon["stats"], want["stats"])
                assert mon["condition"] == want["condition"], (client, mon["ident"])
                checked += 1
            assert [m["move"] for m in ours["active"][0]["moves"]] == \
                   [m["move"] for m in recorded["active"][0]["moves"]], client
    assert checked >= 12


@pytest.mark.parametrize("fmt, packed, mon, stats, hp", [
    ("gen1ou", "Tauros|||none|bodyslam,earthquake,blizzard,hyperbeam|||||||]"
               "Snorlax|||none|bodyslam,earthquake,rest,selfdestruct|||||||",
     "Tauros", {"atk": 298, "def": 288, "spa": 238, "spd": 238, "spe": 318}, 353),
    ("gen2ou", "Snorlax||leftovers||bodyslam,earthquake,rest,sleeptalk|||||||]"
               "Zapdos||leftovers||thunderbolt,thunder,rest,sleeptalk|||||||",
     "Snorlax", {"atk": 318, "def": 228, "spa": 228, "spd": 318, "spe": 158}, 523),
])
def test_engine_blank_evs_ivs_follow_showdown(fmt, packed, mon, stats, hp):
    pytest.importorskip("engine")
    from bridge.engine_battle import build_battle
    team = unpack(packed)
    req = build_battle(fmt, (team, team), seed=1).request(0)
    entry = next(m for m in req["side"]["pokemon"] if m["ident"].endswith(f": {mon}"))
    assert entry["stats"] == stats and entry["condition"] == f"{hp}/{hp}"

def test_house_player_accepts_challenges_and_plays():
    pytest.importorskip("engine")
    from bridge.engine_battle import client_teams_factory
    from bridge.house import HousePlayer

    house = HousePlayer(name="housebot", spec="greedy", team="random", workers=2)

    async def play(port):
        a, _ = _players(port, "hch")
        await a.send_challenges("housebot", n_challenges=6)
        return a

    server, a = _run(play, factory=client_teams_factory, setup=lambda s: s.add_house(house))
    assert a.n_finished_battles == 6 and server.stats["errors"] == 0
    assert house.decisions > 0 and house.failures == 0
    assert all("housebot" in (r["p1"], r["p2"]) for r in server.results)


def test_mirror_assigner_swaps_each_pair(tmp_path):
    pytest.importorskip("poke_env")
    from bridge.house import MirrorAssigner
    (tmp_path / "gen3ou").mkdir()
    for i in range(3):
        (tmp_path / "gen3ou" / f"t{i}.gen3ou_team").write_text(TEAM_EXPORT, encoding="utf-8")
    assign, seen = MirrorAssigner(lambda fmt: tmp_path / fmt, seed=1), []
    for i in range(4):
        assign("gen3ou", i)
        seen.append(dict(assign.last))
    assert [s["pair"] for s in seen] == [0, 0, 1, 1] and [s["swap"] for s in seen] == [0, 1, 0, 1]
    assert (seen[0]["p1_team"], seen[0]["p2_team"]) == (seen[1]["p2_team"], seen[1]["p1_team"])