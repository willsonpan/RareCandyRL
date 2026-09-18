"""End-to-end tests of the Flask API using the test client (no network)."""

import random

import pytest

flask = pytest.importorskip("flask")

from web import server  # noqa: E402


@pytest.fixture
def client():
    server.ROOMS.clear()
    server.app.config["TESTING"] = True
    with server.app.test_client() as c:
        yield c


def _random_team(client):
    return client.post("/api/random_team").get_json()["team"]


def _play_until_end(client, code, token, rng, max_steps=3000):
    since = 0
    for _ in range(max_steps):
        v = client.get(f"/api/room/{code}/state?token={token}&since={since}").get_json()
        assert "error" not in v, v
        b = v["battle"]
        since = b["logLength"]
        if b["ended"]:
            return v
        if b["request"]["kind"] in ("wait", "end") or b["chosen"]:
            pytest.fail("human is waiting but the bot never answered")
        a = rng.choice(b["request"]["actions"])
        r = client.post(f"/api/room/{code}/action", json={"token": token, "action": a})
        assert r.status_code == 200, r.get_json()
    pytest.fail("battle did not end")


def test_dex_payload_and_info(client):
    d = client.get("/api/dex").get_json()
    assert len(d["species"]) == 73 and len(d["moves"]) == 113
    assert d["species"]["tyranitar"]["abilities"] == ["sandstream"]
    # every pool move has a hand-written gen 3 summary and a full description
    from web.text import MOVE_SUMMARY
    assert set(MOVE_SUMMARY) >= set(d["moves"]), set(d["moves"]) - set(MOVE_SUMMARY)
    assert d["moves"]["thunderbolt"]["summary"] == "10% paralyze" and d["moves"]["thunderbolt"]["desc"]
    assert d["abilities"]["sandstream"]["species"] == ["Tyranitar"]
    assert d["mechanics"] and client.get("/static/rules.html").status_code == 200
    assert any(b["id"] == "trained" and not b["available"] for b in d["bots"])
    assert client.get("/api/info").get_json()["lanUrl"].startswith("http://")
    assert client.get("/").status_code == 200


def test_validate_reports_problems(client):
    team = _random_team(client)
    team[0]["moves"] = ["swagger"] if "swagger" in server.dex.moves else ["hyperbeam", "hyperbeam"]
    r = client.post("/api/validate", json={"team": team}).get_json()
    assert r["ok"] is False and r["problems"]
    team = _random_team(client)
    assert client.post("/api/validate", json={"team": team}).get_json()["ok"] is True


def test_trained_bot_not_available(client):
    r = client.post("/api/room", json={"mode": "bot", "bot": "trained", "name": "A"})
    assert r.status_code == 400 and "not available" in r.get_json()["error"]


def test_bot_battle_full_game(client):
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "Alice"}).get_json()
    code, token = r["code"], r["token"]
    v = client.get(f"/api/room/{code}/state?token={token}").get_json()
    assert v["phase"] == "teambuilder" and v["players"][1]["isBot"]
    team = _random_team(client)
    assert client.post(f"/api/room/{code}/team", json={"token": token, "team": team}).status_code == 200
    v = client.get(f"/api/room/{code}/state?token={token}").get_json()
    assert v["phase"] == "battle" and v["battle"]["turn"] == 0
    # opponent info is hidden except the lead
    opp = v["battle"]["opp"]["team"]
    assert sum(1 for p in opp if p["revealed"]) == 1
    assert all("hp" not in p for p in opp)
    me = v["battle"]["me"]["team"]
    assert all("hp" in p and "moves" in p for p in me)
    final = _play_until_end(client, code, token, random.Random(1))
    assert final["battle"]["ended"] and final["battle"]["winnerName"] in ("Alice", "Random Bot", None)
    # illegal / late actions are rejected
    r = client.post(f"/api/room/{code}/action", json={"token": token, "action": {"kind": "move", "index": 0}})
    assert r.status_code == 400


def test_pvp_room_flow(client):
    r1 = client.post("/api/room", json={"mode": "pvp", "name": "P1"}).get_json()
    code = r1["code"]
    r2 = client.post(f"/api/room/{code}/join", json={"name": "P2"}).get_json()
    assert client.post(f"/api/room/{code}/join", json={"name": "P3"}).status_code == 400   # room is full
    assert client.post("/api/room/ZZZZ/join", json={"name": "P3"}).status_code == 404
    t1, t2 = r1["token"], r2["token"]
    assert client.post(f"/api/room/{code}/team", json={"token": t1, "team": _random_team(client)}).status_code == 200
    v = client.get(f"/api/room/{code}/state?token={t1}").get_json()
    assert v["phase"] == "teambuilder" and v["players"][0]["ready"] and not v["players"][1]["ready"]
    assert client.post(f"/api/room/{code}/team", json={"token": t2, "team": _random_team(client)}).status_code == 200
    v1 = client.get(f"/api/room/{code}/state?token={t1}").get_json()
    v2 = client.get(f"/api/room/{code}/state?token={t2}").get_json()
    assert v1["phase"] == "battle" and v2["you"] == 1
    # one player chooses, the other must still be asked; then the turn resolves
    a1 = v1["battle"]["request"]["actions"][0]
    assert client.post(f"/api/room/{code}/action", json={"token": t1, "action": a1}).status_code == 200
    v1 = client.get(f"/api/room/{code}/state?token={t1}").get_json()
    assert v1["battle"]["chosen"] and v1["battle"]["turn"] == 0 and v1["battle"]["waitingFor"] == ["P2"]
    a2 = v2["battle"]["request"]["actions"][0]
    assert client.post(f"/api/room/{code}/action", json={"token": t2, "action": a2}).status_code == 200
    v1 = client.get(f"/api/room/{code}/state?token={t1}").get_json()
    assert v1["battle"]["turn"] == 1
    # wrong token is rejected
    assert client.get(f"/api/room/{code}/state?token=nope").status_code == 404
