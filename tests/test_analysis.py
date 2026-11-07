"""Heuristic opponent analysis: public information only, and it adapts to the rules."""

import copy
import random

import pytest

from engine import Battle, Dex, Rules, observe
from heuristics.analysis import HeuristicAnalyzer, ModelAnalyzer, analyze

from conftest import make_battle, mk, turn


def _analysis(b, side=0, rules=None):
    return analyze(observe(b, side), b.dex, rules if rules is not None else b.rules)


def _entry(a, species):
    return next(e for e in a["team"] if e.get("species") == species)


# --------------------------------------------------------------------------- no peeking
def test_analysis_depends_only_on_public_information(dex):
    """Changing the opponent's hidden bench must not change a single prediction."""
    mine = [mk(dex, "snorlax", ["bodyslam", "earthquake"])]
    lead = mk(dex, "swampert", ["surf", "earthquake", "icebeam", "protect"], item="leftovers")
    bench_a = mk(dex, "gengar", ["thunderbolt", "icepunch"], item="leftovers")
    bench_b = mk(dex, "gengar", ["explosion", "willowisp"], item="lumberry")
    a1 = _analysis(make_battle(dex, [mk(dex, "snorlax", ["bodyslam", "earthquake"])], [copy.deepcopy(lead), bench_a]))
    a2 = _analysis(make_battle(dex, mine, [copy.deepcopy(lead), bench_b]))
    assert a1 == a2
    # the bench slot is reported as unknown, never named
    assert a1["unknownSlots"] == 1
    assert all(e.get("species") != "gengar" for e in a1["team"])


def test_hidden_slots_are_counted_not_named(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])],
                    [mk(dex, "swampert", ["surf"]), mk(dex, "gengar", ["thunderbolt"]), mk(dex, "celebi", ["gigadrain"])])
    a = _analysis(b)
    assert a["unknownSlots"] == 2
    unknown = [e for e in a["team"] if not e["revealed"]]
    assert len(unknown) == 2 and all(set(e) == {"position", "revealed"} for e in unknown)


# --------------------------------------------------------------------------- learning from the battle
def test_used_moves_become_known_and_predictions_shrink(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "swampert", ["surf", "earthquake", "icebeam", "protect"])])
    before = _entry(_analysis(b), "swampert")
    assert all(not m["known"] for m in before["moves"])
    turn(b, "bodyslam", "surf")
    after = _entry(_analysis(b), "swampert")
    surf = next(m for m in after["moves"] if m["id"] == "surf")
    assert surf["known"] is True and surf["prob"] == 100.0
    # one slot fewer to guess, so the predicted candidates cannot include Surf again
    assert sum(1 for m in after["moves"] if m["id"] == "surf") == 1


def test_open_info_moves_leaves_nothing_to_predict(dex):
    r = Rules(values={"open_info": ["pokemon", "moves"]})
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])],
                    [mk(dex, "swampert", ["surf", "earthquake", "icebeam", "protect"]), mk(dex, "gengar", ["thunderbolt"])], rules=r)
    a = _analysis(b)
    assert a["visibility"]["moves"] is True and a["unknownSlots"] == 0
    sw = _entry(a, "swampert")
    assert len(sw["moves"]) == 4 and all(m["known"] for m in sw["moves"])
    assert {m["id"] for m in sw["moves"]} == {"surf", "earthquake", "icebeam", "protect"}
    # the bench is public too, so it is analyzed rather than counted as unknown
    assert _entry(a, "gengar")["revealed"] is True


def test_revealed_ability_and_item_are_reported_as_known(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")],
                    [mk(dex, "tyranitar", ["rockslide"], item="leftovers")])
    tt = _entry(_analysis(b), "tyranitar")
    assert tt["ability"]["known"] is True
    assert tt["ability"]["candidates"][0]["id"] == "sandstream"       # announced itself on switch-in
    assert tt["item"]["known"] is False                               # Leftovers has not healed yet


def test_single_ability_species_is_certain(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "swampert", ["surf"])])
    sw = _entry(_analysis(b), "swampert")
    assert sw["ability"]["known"] is True and sw["ability"]["candidates"][0]["id"] == "torrent"
    assert "only one legal ability" in sw["ability"]["note"]


def test_status_rules_out_the_ability_that_would_have_blocked_it(dex):
    """Snorlax is Immunity or Thick Fat; a poisoned Snorlax cannot have Immunity."""
    b = make_battle(dex, [mk(dex, "swampert", ["surf"])], [mk(dex, "snorlax", ["bodyslam"], ability="thickfat")])
    obs = observe(b, 0)
    clean = analyze(obs, dex, b.rules)
    assert {c["id"] for c in _entry(clean, "snorlax")["ability"]["candidates"]} == {"immunity", "thickfat"}
    poisoned = copy.deepcopy(obs)
    next(p for p in poisoned["opp"]["team"] if p["species"] == "snorlax")["status"] = "psn"
    out = _entry(analyze(poisoned, dex, b.rules), "snorlax")["ability"]
    assert [c["id"] for c in out["candidates"]] == ["thickfat"]
    assert out["known"] is True and "ruled out" in out["note"]


# --------------------------------------------------------------------------- rule adaptation
def test_abilities_and_items_off_skip_those_sections(dex):
    r = Rules(values={"abilities": False, "held_items": False})
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "swampert", ["surf"])], rules=r)
    sw = _entry(_analysis(b), "swampert")
    assert sw["ability"]["candidates"] == [] and "switched off" in sw["ability"]["note"]
    assert sw["item"]["candidates"] == [] and "switched off" in sw["item"]["note"]


def test_dv_rules_report_a_fixed_speed_instead_of_a_range():
    rules = Rules(preset="gen2_ou")
    dex = Dex.load(rules.gen, rules.chart)
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "starmie", ["surf"])], rules=rules)
    st = _entry(_analysis(b), "starmie")
    sp = st["spread"]["speed"]
    assert sp["min"] == sp["max"] == sp["likely"]
    assert "DV rules" in st["spread"]["note"]
    assert st["ability"]["candidates"] == []            # gen 2 has no abilities


def test_gen1_pool_analysis_still_predicts_moves():
    rules = Rules(preset="gen1_ou")
    dex = Dex.load(rules.gen, rules.chart)
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "starmie", ["surf"])], rules=rules)
    a = _analysis(b)
    st = _entry(a, "starmie")
    assert a["gen"] == 1
    assert st["moves"] and any(not m["known"] for m in st["moves"])
    assert st["item"]["candidates"] == []               # no items in gen 1
    for m in st["moves"]:
        assert m["id"] in dex.moves                     # only moves that exist in this pool


def test_speed_range_accounts_for_paralysis_and_boosts(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "jolteon", ["thunderbolt"])])
    obs = observe(b, 0)
    base = _entry(analyze(obs, dex, b.rules), "jolteon")["spread"]["speed"]
    par = copy.deepcopy(obs)
    next(p for p in par["opp"]["team"] if p["species"] == "jolteon")["status"] = "par"
    slow = _entry(analyze(par, dex, b.rules), "jolteon")["spread"]["speed"]
    assert slow["likely"] < base["likely"] and slow.get("paralysed") is True
    assert base["min"] <= base["likely"] <= base["max"]


# --------------------------------------------------------------------------- derived advice
def test_threat_answers_and_bench_candidates(dex):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"]), mk(dex, "celebi", ["gigadrain"])],
                    [mk(dex, "tyranitar", ["rockslide"]), mk(dex, "swampert", ["surf"])])
    a = _analysis(b)
    tt = _entry(a, "tyranitar")
    assert tt["threat"]["damagePct"] > 0 and tt["speedCheck"]["verdict"]
    assert [x["name"] for x in a["answers"]] and all("margin" in x for x in a["answers"])
    assert a["benchCandidates"] and all(c["species"] != "tyranitar" for c in a["benchCandidates"])
    assert a["advice"]


def test_bench_candidates_exclude_banned_species(dex):
    rules = Rules(values={"tier": "custom"}, banned_species=["swampert", "skarmory"])
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])],
                    [mk(dex, "tyranitar", ["rockslide"]), mk(dex, "gengar", ["thunderbolt"])], rules=rules)
    a = _analysis(b)
    assert all(c["species"] not in ("swampert", "skarmory") for c in a["benchCandidates"])


def _tiny_infer_checkpoint(path):
    """An untrained inference network with the real vocabulary and feature size: enough to exercise the analyzer."""
    from battle_bot import infer_data
    from battle_bot.infer_net import InferNet
    from engine.dex import BOOSTABLE
    sz = infer_data.sizes()
    num_dim = 9 + len(infer_data.STATUS) + len(BOOSTABLE) + len(infer_data.rules_vector(Rules(preset="gen3_ou")))
    InferNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(infer_data.natures()), num_dim,
             emb=8, hidden=16).save(str(path))
    return path


def test_analyzer_classes_expose_the_protocol(dex, tmp_path, monkeypatch):
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "swampert", ["surf"])])
    out = HeuristicAnalyzer().analyze(observe(b, 0), dex, b.rules)
    assert out["analyzer"] == "heuristic" and out["team"]
    assert HeuristicAnalyzer.kind == ModelAnalyzer.kind == "sets"
    # without its checkpoint the model analyzer is listed as unavailable, and still answers with the heuristic beliefs
    monkeypatch.setenv("RARECANDY_INFER", str(tmp_path / "missing.pt"))
    assert ModelAnalyzer.available is False
    fallback = ModelAnalyzer().analyze(observe(b, 0), dex, b.rules)
    assert fallback["analyzer"] == "model" and fallback["team"] and "heuristic beliefs" in fallback["advice"][0]


def test_model_analyzer_with_a_checkpoint(dex, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    b = make_battle(dex, [mk(dex, "snorlax", ["bodyslam"])], [mk(dex, "swampert", ["surf"])])
    monkeypatch.setenv("RARECANDY_INFER", str(_tiny_infer_checkpoint(tmp_path / "infer.pt")))
    assert ModelAnalyzer.available is True
    out = ModelAnalyzer().analyze(observe(b, 0), dex, b.rules)
    ref = HeuristicAnalyzer().analyze(observe(b, 0), dex, b.rules)
    assert out["analyzer"] == "model" and out["unknownSlots"] == ref["unknownSlots"] and out["team"]
    assert not any("heuristic beliefs" in line for line in out["advice"])      # the model itself answered


def test_analysis_survives_a_whole_random_rules_battle():
    """Never raise, whatever the rules or the battle state."""
    from heuristics import GreedyBot

    rng = random.Random(11)
    for seed in range(3):
        rules = Rules.sample(rng)
        dex = Dex.load(rules.gen, rules.chart)
        bots = [GreedyBot(seed=seed), GreedyBot(seed=seed + 40)]
        teams = [bots[0].team(dex, rules), bots[1].team(dex, rules)]
        b = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
        b.start()
        turns = 0
        while not b.ended and turns < 60:
            out = analyze(observe(b, 0), dex, rules)
            assert "error" not in out and isinstance(out["advice"], list)
            choices = {}
            for side in (0, 1):
                req = b.request(side)
                if req.kind not in ("wait", "end"):
                    choices[side] = bots[side].choose(observe(b, side), req)
            b.step(choices)
            turns += 1


def test_open_team_sheet_moves_are_public_not_seen():
    from conftest import make_battle, mk, turn
    from engine import Action, Dex, Rules, observe
    from heuristics.analysis import HeuristicAnalyzer
    d = Dex.load(3)
    r = Rules(preset="gen3_ou", values={"team_preview": True, "open_info": ["pokemon", "moves"]})
    b = make_battle(d, [mk(d, "skarmory", ["drillpeck"])],
                    [mk(d, "snorlax", ["bodyslam", "curse", "rest", "sleeptalk"], ability="thickfat")], rules=r)
    b.step({0: Action.switch(0), 1: Action.switch(0)})
    turn(b, "drillpeck", "bodyslam")
    moves = HeuristicAnalyzer().analyze(observe(b, 0), d, r)["team"][0]["moves"]
    src = {m["id"]: m["source"] for m in moves}
    assert src["bodyslam"] == "used" and src["curse"] == "public" and all(m["known"] for m in moves)


def test_likely_spread_respects_the_ev_cap_with_a_gen12_pool():
    # gen 1-2 usage spreads read 252 in every stat; under the IV/EV formula the analyzer shows a legal spread
    from conftest import make_battle, mk
    from engine import Dex, Rules, observe
    from heuristics.analysis import HeuristicAnalyzer
    d = Dex.load(1)
    r = Rules(preset="gen3_ubers", values={"species_pool": "gen1", "type_chart": "gen1"})
    b = make_battle(d, [mk(d, "dragonite", ["wrap"])], [mk(d, "tauros", ["bodyslam"])], rules=r)
    spread = HeuristicAnalyzer().analyze(observe(b, 0), d, r)["team"][0]["spread"]
    assert spread["evs"] is not None and sum(spread["evs"].values()) <= 510
