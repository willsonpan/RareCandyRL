"""The lobby's final bots: Frozen Bot (the final research bot) and Kakuna (imitation), a stand-in for Kakuna.
Both are listed after the Trained Search Bot, decide from the live battle, and finish a full game through the server."""

import importlib.util
import random
from pathlib import Path

import pytest

flask = pytest.importorskip("flask")

from engine import Dex, Rules  # noqa: E402
from web import server  # noqa: E402
from web.bots import BOTS, FrozenBot, KakunaLikeBot, bot_catalog  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_FROZEN = HAS_TORCH and all((ROOT / c).exists() for c in FrozenBot.CHECKPOINTS)
HAS_KAKUNA = HAS_TORCH and (ROOT / KakunaLikeBot.MODEL).exists()


@pytest.fixture
def client():
    server.ROOMS.clear()
    server.app.config["TESTING"] = True
    with server.app.test_client() as c:
        yield c


def _play_full_game(client, bot_id: str):
    """A random human against the bot through the server; returns the winner's name."""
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


def test_lobby_lists_the_final_bots_after_the_trained_search_bot():
    ids = [c["id"] for c in bot_catalog()]
    assert ids.index("frozen") == ids.index("search_trained") + 1
    assert ids.index("kakuna_like") == ids.index("frozen") + 1
    by_id = {c["id"]: c for c in bot_catalog()}
    assert by_id["frozen"]["available"] == HAS_FROZEN
    assert by_id["kakuna_like"]["available"] == HAS_KAKUNA
    assert BOTS["frozen"].needs_battle and BOTS["kakuna_like"].needs_battle
    assert "imitation" in by_id["kakuna_like"]["name"].lower()          # labelled as a stand-in, not Kakuna itself


def test_frozen_bot_plays_the_frozen_research_spec():
    assert FrozenBot.DEFAULT_SPEC == "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"


@pytest.mark.skipif(not HAS_KAKUNA, reason="needs checkpoints/opp_v2.pt and PyTorch")
def test_kakuna_imitation_brings_a_legal_team_from_its_team_set_or_a_random_one():
    rules = Rules(preset="gen3_ou")
    dex = Dex.load(rules.gen, rules.chart)
    bot = KakunaLikeBot(seed=3)
    team = bot.team(dex, rules)
    assert team and len(team) <= 6
    assert bot.team_source in ("competitive_rc", "random")


@pytest.mark.skipif(not HAS_KAKUNA, reason="needs checkpoints/opp_v2.pt and PyTorch")
def test_kakuna_imitation_finishes_a_game_through_the_server(client):
    assert _play_full_game(client, "kakuna_like") is not None


@pytest.mark.skipif(not HAS_FROZEN, reason="needs the frozen bot's checkpoints and PyTorch")
def test_frozen_bot_finishes_a_game_through_the_server(client):
    before = BOTS["search"].search_failures
    assert _play_full_game(client, "frozen") is not None
    assert BOTS["search"].search_failures == before                      # no search fell back to Greedy
