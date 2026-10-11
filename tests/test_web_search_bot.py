"""The lobby's Search Bot: listed, configured by search specs, and plays whole games through the server."""

import importlib.util
import json
import random
from pathlib import Path

import pytest

flask = pytest.importorskip("flask")

from web import server  # noqa: E402
from web.bots import BOTS, SearchBot, bot_catalog  # noqa: E402

V100 = Path(__file__).resolve().parents[1] / "checkpoints" / "vq100k.pt"
HAS_V = V100.exists() and importlib.util.find_spec("torch") is not None
needs_v = pytest.mark.skipif(not HAS_V, reason="needs checkpoints/vq100k.pt and PyTorch")


@pytest.fixture
def client():
    server.ROOMS.clear()
    server.app.config["TESTING"] = True
    with server.app.test_client() as c:
        yield c


def _config(tmp_path, monkeypatch, **specs):
    path = tmp_path / "bot.json"
    path.write_text(json.dumps(specs))
    monkeypatch.setenv("RARECANDY_BOT", str(path))


def _play_full_game(client):
    """A random human against the Search Bot through the server; returns the winner's name."""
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
            return b["winnerName"]
        assert b["request"]["kind"] not in ("wait", "end") and not b["chosen"], "the bot never answered"
        a = rng.choice(b["request"]["actions"])
        assert client.post(f"/api/room/{code}/action", json={"token": token, "action": a}).status_code == 200
    pytest.fail("battle did not end")


def test_search_bots_are_in_the_catalog():
    ids = {b["id"]: b for b in bot_catalog()}
    assert ids["search"]["available"] and ids["search_deep"]["available"]
    assert BOTS["search"].needs_battle and BOTS["search_deep"].spec_key == "deep_spec"


def test_search_bot_config_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, spec="fast@rollouts=2", deep_spec="long@rollouts=2")
    fast, deep = BOTS["search"](seed=1), BOTS["search_deep"](seed=1)
    assert (fast.cfg.rollouts, fast.cfg.depth) == (2, 2)                 # preset fast, one override
    assert (deep.cfg.rollouts, deep.cfg.depth) == (2, 6)                 # preset long, same override
    assert fast.leaf == deep.leaf == "HP rule"


def test_missing_checkpoint_falls_back_to_the_hp_rule(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, spec="fast:checkpoints/does_not_exist.pt")
    bot = BOTS["search"](seed=1)
    assert bot.leaf.startswith("HP rule") and not getattr(bot.cfg, "vq_path", None)


def test_privileged_spec_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, spec="sharp+priv")
    with pytest.raises(ValueError):
        BOTS["search"](seed=1)


@needs_v
def test_defaults_use_the_adopted_checkpoint(monkeypatch):
    monkeypatch.setenv("RARECANDY_BOT", str(Path("/nonexistent/bot.json")))
    for bot in (BOTS["search"](seed=1), BOTS["search_deep"](seed=1)):
        assert bot.leaf == "vq100k.pt" and str(bot.cfg.vq_path).endswith("vq100k.pt")


@pytest.mark.parametrize("spec", ["fast", pytest.param("fast:checkpoints/vq100k.pt", marks=needs_v)])
def test_search_bot_plays_a_full_game(client, tmp_path, monkeypatch, spec):
    _config(tmp_path, monkeypatch, spec=spec)
    monkeypatch.setattr(SearchBot, "search_failures", 0)
    winner = _play_full_game(client)
    assert winner in ("Alice", "Search Bot", None)
    assert SearchBot.search_failures == 0, "the search raised and the bot fell back to Greedy's choice"