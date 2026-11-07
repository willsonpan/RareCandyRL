"""End-to-end tests of the Flask API using the test client (no network)."""

import json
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
    # every pool move of every generation has a hand-written summary and a full description
    from web.text import MOVE_SUMMARY
    for gen in (1, 2, 3):
        dg = client.get(f"/api/dex?gen={gen}").get_json()
        assert dg["gen"] == gen
        assert set(MOVE_SUMMARY) >= set(dg["moves"]), (gen, set(dg["moves"]) - set(MOVE_SUMMARY))
    assert d["moves"]["thunderbolt"]["summary"] == "10% paralyze" and d["moves"]["thunderbolt"]["desc"]
    assert d["abilities"]["sandstream"]["species"] == ["Tyranitar"]
    g1 = client.get("/api/dex?gen=1").get_json()
    assert len(g1["species"]) == 27 and not g1["items"] and not g1["abilities"] and len(g1["typeNames"]) == 15
    assert g1["chart"] == "gen1" and d["chart"] == "gen2_5" and d["modifications"]["removedSpecies"] == []
    mod = client.get("/api/dex?gen=3&chart=gen1").get_json()
    assert mod["modifications"]["removedSpecies"] == ["Registeel", "Umbreon"]
    assert mod["modifications"]["retypedSpecies"]["Tyranitar"] == {"from": ["Rock", "Dark"], "to": ["Rock"]}
    assert mod["species"]["tyranitar"]["types"] == ["Rock"] and "crunch" not in mod["moves"]
    assert client.get("/api/dex?gen=7").status_code == 404 and client.get("/api/dex?gen=3&chart=gen6_plus").status_code == 404
    # dictionary filter metadata: every ability / item has a category, every mechanic lists its generations
    from web.text import ABILITY_CATEGORY, ITEM_CATEGORY
    for gen in (2, 3):
        dg = client.get(f"/api/dex?gen={gen}").get_json()
        assert all(a in ABILITY_CATEGORY for a in dg["abilities"]), set(dg["abilities"]) - set(ABILITY_CATEGORY)
        assert all(i in ITEM_CATEGORY for i in dg["items"]), set(dg["items"]) - set(ITEM_CATEGORY)
        assert all(sp["gen"] in (1, 2, 3) for sp in dg["species"].values()) and all(m["gen"] in (1, 2, 3) for m in dg["moves"].values())
    assert all(set(m["gens"]) <= {1, 2, 3} and m["gens"] for m in d["mechanics"])
    assert d["abilityCategories"] and d["itemCategories"]
    assert d["mechanics"] and client.get("/static/rules.html").status_code == 200
    # the lobby's bot cards: both search bots listed; the one with nothing learned is always playable
    bots = {b["id"]: b for b in d["bots"]}
    assert {"search", "search_trained"} <= set(bots) and bots["search"]["available"]
    assert client.get("/api/info").get_json()["lanUrl"].startswith("http://")
    assert client.get("/").status_code == 200


def test_random_ruleset_endpoint_is_always_valid(client):
    """The rules page's 'Random rules' button: whatever comes back must be usable."""
    seen = set()
    for _ in range(12):
        r = client.post("/api/rules/random", json={}).get_json()
        assert r["ok"] and r["summary"]
        rules = r["rules"]
        assert rules["preset"] in client.get("/api/rules/schema").get_json()["presets"]
        seen.add(json.dumps(rules["values"], sort_keys=True))
        # it round-trips through the normal validator unchanged, and a team can be built for it
        back = client.post("/api/rules/validate", json={"rules": rules}).get_json()
        assert back["ok"] and back["problems"] == [] and back["rules"]["values"] == rules["values"]
        team = client.post("/api/team/build", json={"selector": "heuristic", "rules": rules}).get_json()["team"]
        assert client.post("/api/validate", json={"team": team, "rules": rules}).get_json()["ok"]
    assert len(seen) > 1                                       # actually random


def test_room_validation_uses_the_rooms_rules(client):
    """The builder's Validate button must judge the team by the rules that were selected."""
    ttar = [{"species": "tyranitar", "moves": ["rockslide", "crunch"], "ability": "sandstream",
             "nature": "adamant", "evs": {"hp": 0, "atk": 252, "def": 0, "spa": 0, "spd": 0, "spe": 0}}]
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "A",
                                       "rules": {"preset": "gen3_ou", "values": {}}}).get_json()
    code, token = r["code"], r["token"]
    ok = client.post(f"/api/room/{code}/validate", json={"token": token, "team": ttar}).get_json()
    assert ok["ok"] and ok["summary"] == "[Gen 3] OU"
    # switch the room to a custom ban of Tyranitar: the same team must now be rejected
    client.post(f"/api/room/{code}/rules", json={"token": token,
                                                 "rules": {"preset": "gen3_ou", "values": {"tier": "custom"},
                                                           "bannedSpecies": ["tyranitar"]}})
    bad = client.post(f"/api/room/{code}/validate", json={"token": token, "team": ttar}).get_json()
    assert bad["ok"] is False and "modified" in bad["summary"]
    assert any("banned" in p for p in bad["problems"])
    # Ready agrees with Validate, because both use the room's rules
    assert client.post(f"/api/room/{code}/team", json={"token": token, "team": ttar}).status_code == 400
    client.post(f"/api/room/{code}/rules", json={"token": token, "rules": {"preset": "gen1_ou", "values": {}}})
    wrong_pool = client.post(f"/api/room/{code}/validate", json={"token": token, "team": ttar}).get_json()
    assert wrong_pool["ok"] is False and wrong_pool["summary"] == "[Gen 1] OU"
    # a bad token is rejected rather than silently validated
    assert client.post(f"/api/room/{code}/validate", json={"token": "nope", "team": ttar}).status_code == 404


def test_model_slot_catalogs_are_listed(client, tmp_path, monkeypatch):
    """Team selectors, opponent analyzers and human predictors are separate catalogs."""
    import importlib.util
    monkeypatch.setenv("RARECANDY_TEAM", str(tmp_path / "missing.pt"))     # the team model starts unavailable
    d = client.get("/api/dex").get_json()
    assert [s["id"] for s in d["selectors"]] == ["random", "heuristic", "model"]
    assert [s["available"] for s in d["selectors"]] == [True, True, False]
    assert [a["id"] for a in d["analyzers"]] == ["heuristic", "model"]
    assert all(a["kind"] == "sets" for a in d["analyzers"])
    # the human predictor is its own slot, not an analyzer
    assert [p["id"] for p in d["predictors"]] == ["heuristic", "model"]
    assert d["predictors"][0]["kind"] == "behaviour" and d["predictors"][0]["available"] is True
    assert d["predictors"][1]["available"] is False
    assert [v["id"] for v in d["verifiers"]] == ["heuristic", "model"]
    assert d["verifiers"][0]["kind"] == "verify" and d["verifiers"][0]["available"] is True
    assert d["verifiers"][1]["available"] is False
    assert [m["id"] for m in d["metas"]] == ["heuristic", "model"]
    assert d["metas"][0]["kind"] == "meta" and d["metas"][0]["available"] is True
    assert d["metas"][1]["available"] is False
    # with a checkpoint the Model selector is listed as available
    if importlib.util.find_spec("torch") is not None:
        monkeypatch.setenv("RARECANDY_TEAM", str(_tiny_team_checkpoint(tmp_path / "team.pt")))
        d = client.get("/api/dex").get_json()
        assert [s["available"] for s in d["selectors"]] == [True, True, True]


def test_team_build_endpoint_uses_the_selected_builder(client, tmp_path, monkeypatch):
    import importlib.util
    monkeypatch.setenv("RARECANDY_TEAM", str(tmp_path / "missing.pt"))     # the team model starts unavailable
    for selector in ("random", "heuristic"):
        r = client.post("/api/team/build", json={"selector": selector, "rules": {"preset": "gen3_ou"}})
        assert r.status_code == 200, r.get_json()
        body = r.get_json()
        assert body["selector"] == selector and len(body["team"]) == 6
        assert client.post("/api/validate", json={"team": body["team"], "rules": {"preset": "gen3_ou"}}).get_json()["ok"]
    # the builder follows the rules it is given
    body = client.post("/api/team/build", json={"selector": "heuristic",
                                                "rules": {"preset": "gen1_ou", "values": {"team_size": 3}}}).get_json()
    assert len(body["team"]) == 3 and all(s["item"] is None for s in body["team"])
    assert client.post("/api/team/build", json={"selector": "model"}).status_code == 400
    assert client.post("/api/team/build", json={"selector": "nope"}).status_code == 400
    # with a checkpoint the Model selector builds a legal team for the rules it is given
    if importlib.util.find_spec("torch") is not None:
        monkeypatch.setenv("RARECANDY_TEAM", str(_tiny_team_checkpoint(tmp_path / "team.pt")))
        r = client.post("/api/team/build", json={"selector": "model", "rules": {"preset": "gen3_ou"}})
        assert r.status_code == 200, r.get_json()
        body = r.get_json()
        assert body["selector"] == "model" and len(body["team"]) == 6
        assert client.post("/api/validate", json={"team": body["team"], "rules": {"preset": "gen3_ou"}}).get_json()["ok"]

def _tiny_team_checkpoint(path):
    """An untrained team network with the real vocabulary and rule-vector size: enough to exercise the selector."""
    from battle_bot.infer_data import natures, rules_vector, sizes
    from battle_bot.team_net import TeamNet
    from engine import Rules
    sz = sizes()
    TeamNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(natures()),
            len(rules_vector(Rules(preset="gen3_ou"))), emb=8, hidden=16).save(str(path))
    return path

def test_opponent_analysis_is_served_on_request(client, tmp_path, monkeypatch):
    import importlib.util
    monkeypatch.setenv("RARECANDY_INFER", str(tmp_path / "missing.pt"))     # the model analyzer starts unavailable
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "Alice"}).get_json()
    code, token = r["code"], r["token"]
    team = client.post("/api/team/build", json={"selector": "heuristic"}).get_json()["team"]
    assert client.post(f"/api/room/{code}/team", json={"token": token, "team": team}).status_code == 200
    plain = client.get(f"/api/room/{code}/state?token={token}").get_json()
    assert "analysis" not in plain["battle"]                       # off by default
    v = client.get(f"/api/room/{code}/state?token={token}&analysis=heuristic").get_json()
    a = v["battle"]["analysis"]
    assert a["analyzer"] == "heuristic" and a["unknownSlots"] == 5
    assert a["advice"] and sum(1 for e in a["team"] if e["revealed"]) == 1
    # it only ever sees this side's observation, so hidden species stay hidden
    assert all(set(e) == {"position", "revealed"} for e in a["team"] if not e["revealed"])
    bad = client.get(f"/api/room/{code}/state?token={token}&analysis=model").get_json()
    assert "not available" in bad["battle"]["analysis"]["error"]
    nope = client.get(f"/api/room/{code}/state?token={token}&analysis=nope").get_json()
    assert "unknown analyzer" in nope["battle"]["analysis"]["error"]
    # with a checkpoint the model analyzer answers in the same shape, and hidden Pokemon stay hidden
    if importlib.util.find_spec("torch") is not None:
        monkeypatch.setenv("RARECANDY_INFER", str(_tiny_infer_checkpoint(tmp_path / "infer.pt")))
        m = client.get(f"/api/room/{code}/state?token={token}&analysis=model").get_json()["battle"]["analysis"]
        assert m["analyzer"] == "model" and m["unknownSlots"] == 5
        assert all(set(e) == {"position", "revealed"} for e in m["team"] if not e["revealed"])


def _tiny_infer_checkpoint(path):
    """An untrained inference network with the real vocabulary and feature size: enough to exercise the analyzer."""
    from battle_bot import infer_data
    from battle_bot.infer_net import InferNet
    from engine import Rules
    from engine.dex import BOOSTABLE
    sz = infer_data.sizes()
    num_dim = 9 + len(infer_data.STATUS) + len(BOOSTABLE) + len(infer_data.rules_vector(Rules(preset="gen3_ou")))
    InferNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(infer_data.natures()), num_dim,
             emb=8, hidden=16).save(str(path))
    return path

def test_predictor_and_verifier_are_served_on_request(client):
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "Alice"}).get_json()
    code, token = r["code"], r["token"]
    team = client.post("/api/team/build", json={"selector": "heuristic"}).get_json()["team"]
    assert client.post(f"/api/room/{code}/team", json={"token": token, "team": team}).status_code == 200
    plain = client.get(f"/api/room/{code}/state?token={token}").get_json()
    assert "prediction" not in plain["battle"] and "verification" not in plain["battle"]
    v = client.get(f"/api/room/{code}/state?token={token}&prediction=heuristic&rating=1800&verify=heuristic").get_json()
    p, ver = v["battle"]["prediction"], v["battle"]["verification"]
    assert p["predictor"] == "heuristic" and p["rating"] == 1800 and p["actions"]
    assert p["actions"][0].get("top") is True
    assert ver["verifier"] == "heuristic" and ver["claims"]
    assert all(c["verdict"] is not False for c in ver["claims"])
    assert any("damageRange" in c and "maximum HP" in c["reason"] for c in ver["claims"])
    assert client.get(f"/api/room/{code}/state?token={token}&prediction=model").get_json()["battle"]["prediction"]["error"]
    assert "unknown verifier" in client.get(f"/api/room/{code}/state?token={token}&verify=nope").get_json()["battle"]["verification"]["error"]


def test_meta_endpoint_returns_usage_for_the_posted_rules(client):
    r = client.post("/api/meta", json={"meta": "heuristic", "rules": {"preset": "gen3_ou"}, "limit": 8})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["meta"] == "heuristic" and len(body["species"]) == 8
    assert body["species"][0]["share"] > 0
    off = client.post("/api/meta", json={"meta": "heuristic",
                                         "rules": {"preset": "gen3_ou", "values": {"held_items": False}}}).get_json()
    assert any("items are off" in n.lower() for n in off["notes"])
    assert client.post("/api/meta", json={"meta": "model"}).status_code == 400
    assert client.post("/api/meta", json={"meta": "nope"}).status_code == 400


def test_validate_reports_problems(client):
    team = _random_team(client)
    team[0]["moves"] = ["swagger"] if "swagger" in server.dex.moves else ["hyperbeam", "hyperbeam"]
    r = client.post("/api/validate", json={"team": team}).get_json()
    assert r["ok"] is False and r["problems"]
    team = _random_team(client)
    assert client.post("/api/validate", json={"team": team}).get_json()["ok"] is True


def test_unavailable_and_removed_bots_are_refused(client, tmp_path, monkeypatch):
    cfg = tmp_path / "bot.json"
    cfg.write_text('{"search_trained": "sharp:checkpoints/does_not_exist.pt"}')
    monkeypatch.setenv("RARECANDY_BOT", str(cfg))
    r = client.post("/api/room", json={"mode": "bot", "bot": "search_trained", "name": "A"})
    assert r.status_code == 400 and "not available" in r.get_json()["error"]
    r = client.post("/api/room", json={"mode": "bot", "bot": "trained", "name": "A"})     # the removed BC + PPO bot
    assert r.status_code == 400 and "unknown bot" in r.get_json()["error"]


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


def test_rules_schema_and_validation(client):
    sc = client.get("/api/rules/schema").get_json()
    assert len(sc["presets"]) == 6 and any(f["key"] == "struggle" for f in sc["fields"])
    # normalisation: turning items off derives the item clauses; contradictions are impossible by construction
    r = client.post("/api/rules/validate", json={"rules": {"preset": "gen3_ou", "values": {"held_items": False, "item_clause": True}}}).get_json()
    assert r["ok"] and r["rules"]["values"]["item_clause"] is False and "item_clause" in r["derived"]
    assert r["summary"] == "[Gen 3] OU (modified)"
    bad = client.post("/api/rules/validate", json={"rules": {"preset": "gen3_ou", "values": {"struggle": "nope"}}}).get_json()
    assert bad["ok"] is False and bad["problems"]
    # random teams and validation respect custom bans (UU / NU ladders were removed)
    team = client.post("/api/random_team", json={"rules": {"preset": "gen3_ou"}}).get_json()["team"]
    assert client.post("/api/validate", json={"team": team, "rules": {"preset": "gen3_ou"}}).get_json()["ok"]
    ttar = [{"species": "tyranitar", "moves": ["rockslide"], "ability": "sandstream"}]
    assert client.post("/api/validate", json={"team": ttar, "rules": {"preset": "gen3_ou"}}).get_json()["ok"]
    banned = {"preset": "gen3_ou", "values": {"tier": "custom"}, "bannedSpecies": ["tyranitar"]}
    assert client.post("/api/validate", json={"team": ttar, "rules": banned}).get_json()["ok"] is False
    # old UU presets still load (redirected to OU)
    assert client.post("/api/rules/validate", json={"rules": {"preset": "gen3_uu"}}).get_json()["ok"]
    assert client.post("/api/rules/validate", json={"rules": {"preset": "gen3_uu"}}).get_json()["summary"] == "[Gen 3] OU"


def test_custom_bans_and_bag_round_trip(client):
    rules = {"preset": "gen3_ou", "values": {"tier": "custom", "bag_items": True, "bag_contents": {"potion": 2}},
             "bannedSpecies": ["tyranitar"], "bannedMoves": ["spikes"], "bannedItems": ["leftovers"], "bannedAbilities": ["intimidate"]}
    v = client.post("/api/rules/validate", json={"rules": rules}).get_json()
    assert v["ok"] and v["rules"]["bannedSpecies"] == ["tyranitar"] and v["summary"] == "[Gen 3] OU (modified) + bag items"
    # banned things are rejected by the validator and never generated by random teams
    bad = [{"species": "tyranitar", "moves": ["earthquake"], "ability": "sandstream", "nature": "adamant",
            "evs": {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}}]
    res = client.post("/api/validate", json={"rules": rules, "team": bad}).get_json()
    assert not res["ok"] and any("tyranitar" in p.lower() or "Tyranitar" in p for p in res["problems"])
    for _ in range(5):
        team = client.post("/api/random_team", json={"rules": rules}).get_json()["team"]
        assert all(p["species"] != "tyranitar" and "spikes" not in p["moves"] and p["item"] != "leftovers" and p["ability"] != "intimidate" for p in team)
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "A", "rules": rules}).get_json()
    assert r["rules"]["bannedSpecies"] == ["tyranitar"] and r["rules"]["bans"]["species"] == ["tyranitar"] and r["rules"]["bans"]["tiers"] == []
    d = client.get("/api/dex").get_json()
    assert len(d["bagItems"]) >= 15 and d["bagKinds"] and all(b["kind"] in d["bagKinds"] for b in d["bagItems"])
    sc = client.get("/api/rules/schema").get_json()
    bag = next(f for f in sc["fields"] if f["key"] == "bag_contents")
    assert bag["type"] == "counts" and all(o["group"] for o in bag["options"])
    info = next(f for f in sc["fields"] if f["key"] == "open_info")
    assert info["type"] == "flags" and {o["value"] for o in info["options"]} == {"pokemon", "moves", "abilities", "items"}
    preview = next(f for f in sc["fields"] if f["key"] == "team_preview")
    assert preview["engine"] is True


def test_room_rules_flow_and_gen1_battle(client):
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "A", "rules": {"preset": "gen1_ou"}}).get_json()
    code, token = r["code"], r["token"]
    assert r["rules"]["summary"] == "[Gen 1] OU" and r["rules"]["canEdit"]
    # creator can change rules before the battle; the bot's team is regenerated for them
    r2 = client.post(f"/api/room/{code}/rules", json={"token": token, "rules": {"preset": "gen2_ou", "values": {"sleep_clause": False}}}).get_json()
    assert r2["rules"]["summary"] == "[Gen 2] OU (modified)"
    team = client.post("/api/random_team", json={"rules": {"preset": "gen2_ou"}}).get_json()["team"]
    assert client.post(f"/api/room/{code}/team", json={"token": token, "team": team}).status_code == 200
    v = client.get(f"/api/room/{code}/state?token={token}").get_json()
    assert v["phase"] == "battle" and v["rules"]["canEdit"] is False and v["rules"]["mechanics"] == "gen2"
    # no abilities / items under gen 2 mechanics
    assert all(p["ability"] == "" for p in v["battle"]["me"]["team"])
    # rules cannot change once the battle started
    assert client.post(f"/api/room/{code}/rules", json={"token": token, "rules": {"preset": "gen3_ou"}}).status_code == 400
    final = _play_until_end(client, code, token, random.Random(3))
    assert final["battle"]["ended"]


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


def test_open_info_and_team_preview_in_room(client):
    rules = {"preset": "gen3_ou", "values": {"team_preview": True, "open_info": ["pokemon", "moves", "abilities", "items"]}}
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "A", "rules": rules}).get_json()
    code, token = r["code"], r["token"]
    team = _random_team(client)
    assert client.post(f"/api/room/{code}/team", json={"token": token, "team": team}).status_code == 200
    v = client.get(f"/api/room/{code}/state?token={token}").get_json()
    assert v["battle"]["request"]["kind"] == "preview" and v["battle"]["phase"] == "preview"
    opp = v["battle"]["opp"]["team"]
    assert all(p["revealed"] and p.get("moves") and "ability" in p for p in opp)
    assert all("hp" not in p and "pp" not in (p.get("moves") or [{}])[0] for p in opp)
    lead = next(a for a in v["battle"]["request"]["actions"] if a["kind"] == "switch")
    assert client.post(f"/api/room/{code}/action", json={"token": token, "action": lead}).status_code == 200
    v = client.get(f"/api/room/{code}/state?token={token}").get_json()
    assert v["battle"]["phase"] == "move" and v["battle"]["request"]["kind"] == "move"
    assert any(p["isActive"] for p in v["battle"]["me"]["team"])
    assert any(p["isActive"] for p in v["battle"]["opp"]["team"])


def test_opponent_bot_can_be_changed_before_the_battle(client, tmp_path, monkeypatch):
    cfg = tmp_path / "bot.json"
    cfg.write_text('{"search_trained": "sharp:checkpoints/does_not_exist.pt"}')
    monkeypatch.setenv("RARECANDY_BOT", str(cfg))
    r = client.post("/api/room", json={"mode": "bot", "bot": "random", "name": "A"}).get_json()
    code, token = r["code"], r["token"]
    for bot in ("maxdamage", "greedy", "search"):
        if bot not in server.BOTS:
            continue
        out = client.post(f"/api/room/{code}/bot", json={"token": token, "bot": bot}).get_json()
        assert out["ok"] and out["bot"] == bot
        v = client.get(f"/api/room/{code}/state?token={token}").get_json()
        assert v["botId"] == bot and v["players"][1]["name"] == server.BOTS[bot].name
    assert "error" in client.post(f"/api/room/{code}/bot", json={"token": token, "bot": "search_trained"}).get_json()
    assert "error" in client.post(f"/api/room/{code}/bot", json={"token": token, "bot": "trained"}).get_json()
    assert "error" in client.post(f"/api/room/{code}/bot", json={"token": "nope", "bot": "random"}).get_json()

def test_random_team_respects_team_size_and_ev_cap(client):
    rules = {"preset": "gen3_ou", "values": {"team_size": 4, "species_pool": "gen2", "stat_formula": "iv_ev_nature"}}
    r = client.post("/api/team/build", json={"rules": rules, "selector": "random"}).get_json()
    assert len(r["team"]) == 4
    assert all(sum(p["evs"].values()) <= 510 for p in r["team"])
