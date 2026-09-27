"""Shared random-rules battle traces for scoring C / V / G on the same games.

The battle policy only ever sees ``observe(battle, side)``. After the fact this
module peeks at the real Battle to label verifier claims and at the real sets to
label the analyzer — the same split the learned models will be scored with.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine import Battle, Rules, observe
from engine.team import TeamValidationError
from eval_analysis import Tally
from eval_bots import MAX_TURNS, _dex
from heuristics.analysis import analyze
from heuristics.predict import predict as predict_actions
from heuristics.score import pick
from heuristics.verify import check_claim
from web.bots import BOTS

EFFECTS = ("se", "nve", "immune", "neutral")


def _legal_dicts(req) -> list[dict]:
    return [{"kind": a.kind, "index": a.index, "moveId": a.move_id, "itemId": a.item_id}
            for a in req.actions]


def _gold_effect(dex, move_id: str, types: list[str]) -> str | None:
    mv = dex.moves.get(move_id)
    if mv is None or mv.category == "Status":
        return None
    immune = dex.type_immune(mv.type, types) and not getattr(mv, "ignore_immunity", False)
    if immune:
        return "immune"
    stage = int(dex.effectiveness(mv.type, types))
    if stage > 0:
        return "se"
    if stage < 0:
        return "nve"
    return "neutral"


def collect(n: int, seed: int, bot_a: str = "greedy", bot_b: str = "maxdamage",
            sample_every: int = 3) -> dict[str, Any]:
    """Play ``n`` random-rules games. Return per-game winners plus sampled steps."""
    steps: list[dict] = []
    wins_a = wins_b = ties = 0
    g = attempts = 0
    while g < n and attempts < n * 8:
        attempts += 1
        gs = seed * 100_000 + attempts
        rules = Rules.sample(random.Random(gs))
        try:
            dex = _dex(rules)
            first, second = (bot_a, bot_b) if g % 2 == 0 else (bot_b, bot_a)
            bots = [BOTS[first](seed=gs), BOTS[second](seed=gs + 1)]
            teams = [bots[0].team(dex, rules), bots[1].team(dex, rules)]
            b = Battle(dex, teams[0], teams[1], seed=gs, rules=rules)
            b.start()
        except (TeamValidationError, ValueError, KeyError):
            continue
        g += 1
        t = 0
        while not b.ended and t < MAX_TURNS:
            if t % sample_every == 0:
                req = b.request(0)
                if req.kind not in ("wait", "end") and req.actions:
                    obs = observe(b, 0)
                    me, foe = b.sides[0].active, b.sides[1].active
                    greedy = pick(obs, req, dex, mode="greedy", rng=random.Random(0), rules=rules)
                    opp_obs = (obs.get("opp") or {}).get("team") or []
                    revealed = any(p.get("isActive") and p.get("revealed") for p in opp_obs)
                    steps.append({
                        "obs": obs, "request": req, "rules": rules, "dex": dex,
                        "real_team": teams[1], "greedy": greedy,
                        "foe_types": list(foe.types) if foe is not None else None,
                        "foe_spe": foe.stage_stat("spe") if foe is not None else None,
                        "me_spe": me.stage_stat("spe") if me is not None else None,
                        "foe_revealed": revealed,
                    })
            choices = {}
            for side in (0, 1):
                req = b.request(side)
                if req.kind not in ("wait", "end"):
                    choices[side] = bots[side].choose(observe(b, side), req)
            b.step(choices)
            t += 1
        if b.winner is None:
            ties += 1
        else:
            winner_id = first if b.winner == 0 else second
            if winner_id == bot_a:
                wins_a += 1
            else:
                wins_b += 1
    games = max(1, g)
    return {
        "games": g, "wins_a": wins_a, "wins_b": wins_b, "ties": ties,
        "winrate_a": wins_a / games, "steps": steps, "a": bot_a, "b": bot_b,
    }


def score_analysis(steps: list[dict]) -> dict[str, Any]:
    tally = Tally()
    for st in steps:
        out = analyze(st["obs"], st["dex"], st["rules"])
        by_species = {p.species: p for p in st["real_team"]}
        for entry in out["team"]:
            if entry.get("revealed") and entry.get("species") in by_species:
                tally.add(entry, by_species[entry["species"]], st["dex"], st["rules"])
    rows = tally.report()
    by = {r["movesSeen"]: r for r in rows}
    r0 = by.get(0) or {}
    rec = r0.get("moveRecall") or 0.0
    prec = r0.get("movePrecision") or 0.0
    ab = r0.get("abilityTop1") or 0.0
    it = r0.get("itemTop1") or 0.0
    return {"rows": rows, "score": 0.45 * rec + 0.25 * prec + 0.15 * ab + 0.15 * it,
            "samples": sum(r["samples"] for r in rows)}


def score_verify(steps: list[dict]) -> dict[str, Any]:
    correct = wrong = 0
    hidden_ok = hidden_n = 0
    clear_unk = clear_n = 0
    for st in steps:
        obs, req, dex, rules = st["obs"], st["request"], st["dex"], st["rules"]
        legal = _legal_dicts(req)
        me = (obs.get("me") or {}).get("team")
        me = next((p for p in (me or []) if p.get("isActive")), (me or [None])[0])
        moves = (me or {}).get("moves") or [] if me else []

        if not st["foe_revealed"]:
            hidden_n += 1
            claim = {"kind": "type", "moveId": (moves[0]["id"] if moves else "tackle"), "effect": "se"}
            if check_claim(claim, obs, dex, rules).get("verdict") is None:
                hidden_ok += 1
            continue

        for mv in moves:
            mid = mv.get("id")
            gold = _gold_effect(dex, mid, st["foe_types"] or [])
            if gold is None:
                continue
            got = check_claim({"kind": "type", "moveId": mid, "effect": gold}, obs, dex, rules)
            if got.get("verdict") is True:
                correct += 1
            elif got.get("verdict") is False:
                wrong += 1
            else:
                clear_unk += 1
            clear_n += 1
            other = next(e for e in EFFECTS if e != gold)
            got = check_claim({"kind": "type", "moveId": mid, "effect": other}, obs, dex, rules)
            if got.get("verdict") is False:
                correct += 1
            elif got.get("verdict") is True:
                wrong += 1
            else:
                clear_unk += 1
            clear_n += 1

        if st["me_spe"] is not None and st["foe_spe"] is not None and st["me_spe"] != st["foe_spe"]:
            order = "us" if st["me_spe"] > st["foe_spe"] else "them"
            close = abs(st["me_spe"] - st["foe_spe"]) / max(st["me_spe"], st["foe_spe"], 1) < 0.08
            got = check_claim({"kind": "speed", "order": order, "priority": 0}, obs, dex, rules)
            clear_n += 1
            if got.get("verdict") is True:
                correct += 1
            elif got.get("verdict") is False:
                if close:
                    clear_unk += 1
                else:
                    wrong += 1
            else:
                clear_unk += 1

        if req.actions:
            a = req.actions[0]
            got = check_claim({"kind": "legal", "actionKind": a.kind, "index": a.index,
                               "moveId": a.move_id, "itemId": a.item_id, "legalActions": legal},
                              obs, dex, rules)
            clear_n += 1
            if got.get("verdict") is True:
                correct += 1
            else:
                wrong += 1
            got = check_claim({"kind": "legal", "actionKind": "move", "index": 99, "moveId": "splash",
                               "itemId": None, "legalActions": legal}, obs, dex, rules)
            clear_n += 1
            if got.get("verdict") is False:
                correct += 1
            else:
                wrong += 1

    labelled = correct + wrong
    accuracy = correct / labelled if labelled else 0.0
    hidden_rate = hidden_ok / hidden_n if hidden_n else 1.0
    unk_rate = clear_unk / clear_n if clear_n else 0.0
    score = 0.60 * accuracy + 0.35 * hidden_rate - 0.15 * unk_rate
    return {
        "correct": correct, "wrong": wrong, "accuracy": accuracy,
        "hiddenUnknown": hidden_rate, "hiddenN": hidden_n,
        "unknownWhenClear": unk_rate, "clearN": clear_n, "score": score,
    }


def _entropy(probs: list[float]) -> float:
    ps = [max(1e-12, p / 100.0) for p in probs]
    z = sum(ps) or 1.0
    ps = [p / z for p in ps]
    return -sum(p * math.log(p) for p in ps)


def score_predict(steps: list[dict]) -> dict[str, Any]:
    agree_hi = agree_lo = n = 0
    ent_hi = ent_lo = 0.0
    for st in steps:
        obs, req, dex, rules = st["obs"], st["request"], st["dex"], st["rules"]
        greedy = st["greedy"]
        hi = predict_actions(obs, req, dex, rules, rating=1800)
        lo = predict_actions(obs, req, dex, rules, rating=1000)
        if not hi["actions"] or not lo["actions"]:
            continue
        n += 1
        top_hi, top_lo = hi["actions"][0], lo["actions"][0]
        if (top_hi["kind"], top_hi["index"], top_hi.get("moveId")) == (
                greedy.kind, greedy.index, greedy.move_id):
            agree_hi += 1
        if (top_lo["kind"], top_lo["index"], top_lo.get("moveId")) == (
                greedy.kind, greedy.index, greedy.move_id):
            agree_lo += 1
        ent_hi += _entropy([a["prob"] for a in hi["actions"]])
        ent_lo += _entropy([a["prob"] for a in lo["actions"]])
    if not n:
        return {"agree1800": 0.0, "agree1000": 0.0, "entropy1800": 0.0, "entropy1000": 0.0,
                "samples": 0, "score": 0.0}
    a1800, a1000 = agree_hi / n, agree_lo / n
    e1800, e1000 = ent_hi / n, ent_lo / n
    # High rating should match greedy; low rating must be *measurably* flatter.
    # Use raw entropy gap (not a saturated ratio) so temperature knobs can move.
    gap = max(0.0, e1000 - e1800)
    # Target: ~1.0 nat gap between 1000 and 1800 on typical 4-action turns.
    gap_score = max(0.0, min(1.0, gap / 1.0))
    sharp = max(0.0, min(1.0, 1.0 - e1800 / 1.5))   # 1800 not too flat
    score = 0.55 * a1800 + 0.30 * gap_score + 0.15 * sharp
    return {
        "agree1800": a1800, "agree1000": a1000,
        "entropy1800": e1800, "entropy1000": e1000,
        "entropyGap": gap, "samples": n, "score": score,
    }
