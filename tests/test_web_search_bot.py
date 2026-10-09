"""The lobby's Search Bot: listed, and plays a whole game through the server (which hands it the battle)."""

import random

import pytest

flask = pytest.importorskip("flask")

from web import server  # noqa: E402
from web.bots import BOTS, bot_catalog  # noqa: E402


@pytest.fixture
def client():
    server.ROOMS.clear()
    server.app.config["TESTING"] = True
    with server.app.test_client() as c:
        yield c


def test_search_bots_are_in_the_catalog():
    ids = {b["id"]: b for b in bot_catalog()}
    assert ids["search"]["available"] and ids["search_deep"]["available"]
    assert BOTS["search"].needs_battle and BOTS["search_deep"].preset_key == "deep_preset"


def test_search_bot_config_file(tmp_path, monkeypatch):
    cfg = tmp_path / "bot.json"
    cfg.write_text('{"preset": "fast", "deep_preset": "long", "value": "", "overrides": {"rollouts": 2}}')
    monkeypatch.setenv("RARECANDY_BOT", str(cfg))
    fast, deep = BOTS["search"](seed=1), BOTS["search_deep"](seed=1)
    assert (fast.cfg.rollouts, fast.cfg.depth) == (2, 2)                 # preset fast, one override
    assert (deep.cfg.rollouts, deep.cfg.depth) == (2, 6)                 # preset long, same override


def test_search_bot_plays_a_full_game(client, monkeypatch):
    monkeypatch.setenv("RARECANDY_BOT", "/nonexistent/bot.json")        # built-in default: fast preset, HP rule or it0 judge
    r = client.post("/api/room", json={"mode": "bot", "bot": "search", "name": "Alice"}).get_json()
    code, token = r["code"], r["token"]
    team = client.post("/api/random_team").get_json()["team"]
    assert client.post(f"/api/room/{code}/team", json={"token": token, "team": team}).status_code == 200
    rng, since = random.Random(1), 0
    for _ in range(3000):
        v = client.get(f"/api/room/{code}/state?token={token}&since={since}").get_json()
        b = v["battle"]
        since = b["logLength"]
        if b["ended"]:
            assert b["winnerName"] in ("Alice", "Search Bot", None)
            return
        assert b["request"]["kind"] not in ("wait", "end") and not b["chosen"], "the bot never answered"
        a = rng.choice(b["request"]["actions"])
        assert client.post(f"/api/room/{code}/action", json={"token": token, "action": a}).status_code == 200
    pytest.fail("battle did not end")
