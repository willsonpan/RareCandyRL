"""The lobby's search bots: Search Bot (nothing learned) left of Trained Search Bot (trained judge)."""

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
NO_CONFIG = str(Path("/nonexistent/bot.json"))


@pytest.fixture
def client():
    server.ROOMS.clear()
    server.app.config["TESTING"] = True
    with server.app.test_client() as c:
        yield c


def _config(tmp_path, monkeypatch, specs: dict):
    path = tmp_path / "bot.json"
    path.write_text(json.dumps(specs))
    monkeypatch.setenv("RARECANDY_BOT", str(path))


def _play_full_game(client, bot_id: str):
    """A random human against a search bot through the server; returns the winner's name."""
    r = client.post("/api/room", json={"mode": "bot", "bot": bot_id, "name": "Alice"}).get_json()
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


def test_lobby_lists_search_directly_left_of_trained_search(monkeypatch):
    monkeypatch.setenv("RARECANDY_BOT", NO_CONFIG)
    cards = bot_catalog()
    ids = [c["id"] for c in cards]
    assert ids.index("search_trained") == ids.index("search") + 1
    assert "trained" not in ids and "search_deep" not in ids
    by_id = {c["id"]: c for c in cards}
    assert by_id["search"]["available"] and by_id["search_trained"]["available"] == HAS_V
    assert BOTS["search"].needs_battle and BOTS["search_trained"].needs_battle


def test_config_file_sets_each_bots_spec(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, {"search": "fast@rollouts=2", "search_trained": "long@rollouts=2:checkpoints/vq100k.pt"})
    plain, trained = BOTS["search"](seed=1), BOTS["search_trained"](seed=1)
    assert (plain.cfg.rollouts, plain.cfg.depth, plain.leaf) == (2, 2, "HP rule")      # preset fast, one override
    assert (trained.cfg.rollouts, trained.cfg.depth) == (2, 6)                          # preset long, same override
    assert trained.leaf == ("vq100k.pt" if HAS_V else "HP rule (checkpoint unavailable)")


def test_search_bot_stays_learning_free(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, {"search": "fast:checkpoints/vq100k.pt"})
    bot = BOTS["search"](seed=1)
    assert bot.leaf == "HP rule" and not getattr(bot.cfg, "vq_path", None)


def test_trained_search_bot_is_unavailable_without_its_checkpoint(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, {"search_trained": "sharp:checkpoints/does_not_exist.pt"})
    assert BOTS["search_trained"].available is False
    assert {c["id"]: c for c in bot_catalog()}["search_trained"]["available"] is False


def test_privileged_spec_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, {"search": "sharp+priv"})
    with pytest.raises(ValueError):
        BOTS["search"](seed=1)


@needs_v
def test_defaults(monkeypatch):
    monkeypatch.setenv("RARECANDY_BOT", NO_CONFIG)
    plain, trained = BOTS["search"](seed=1), BOTS["search_trained"](seed=1)
    assert plain.leaf == "HP rule" and not getattr(plain.cfg, "vq_path", None)
    assert trained.leaf == "vq100k.pt" and str(trained.cfg.vq_path).endswith("vq100k.pt")


@pytest.mark.parametrize("bot_id, specs", [
    ("search", {"search": "fast"}),
    pytest.param("search_trained", {"search_trained": "fast:checkpoints/vq100k.pt"}, marks=needs_v),
])
def test_search_bots_play_a_full_game(client, tmp_path, monkeypatch, bot_id, specs):
    _config(tmp_path, monkeypatch, specs)
    monkeypatch.setattr(SearchBot, "search_failures", 0)
    winner = _play_full_game(client, bot_id)
    assert winner in ("Alice", BOTS[bot_id].name, None)
    assert SearchBot.search_failures == 0, "the search raised and the bot fell back to Greedy's choice"