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
from verify_labels import move_labels

EFFECTS = ("se", "nve", "immune", "neutral")
BENCHMARK_KO_LIKELY = .55
BENCHMARK_DAMAGE_SLACK = .08


def collect(n: int, seed: int, bot_a: str = "greedy", bot_b: str = "maxdamage",
            sample_every: int = 3, label_samples: int = 32) -> dict[str, Any]:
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
                        "foe_spe": b.action_speed(foe) if foe is not None else None,
                        "me_spe": b.action_speed(me) if me is not None else None,
                        "foe_revealed": revealed,
                        "move_labels": move_labels(b, req, samples=label_samples, seed=gs * 1000 + t),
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
    """Grade all five claim types; ground truth never uses verifier estimates.

    Engine rollout labels use fixed benchmark thresholds, so changing verifier
    thresholds changes measured performance instead of moving the gold labels.
    Each claim type contributes equally to the aggregate score.
    """
    by_kind = {kind: {"correct": 0, "wrong": 0, "unknown": 0, "ambiguousLabels": 0}
               for kind in ("type", "speed", "damage", "ko", "legal")}
    hidden_ok = hidden_n = label_samples = 0

    def grade(claim, expected, st):
        got = check_claim(claim, st["obs"], st["dex"], st["rules"], request=st["request"])["verdict"]
        bucket = by_kind[claim["kind"]]
        bucket["unknown" if got is None else "correct" if got == expected else "wrong"] += 1

    for st in steps:
        obs, req = st["obs"], st["request"]
        if not st["foe_revealed"]:
            hidden_n += 1
            claim = {"kind": "type", "moveId": "struggle", "effect": "se"}
            if check_claim(claim, obs, st["dex"], st["rules"], request=req)["verdict"] is None:
                hidden_ok += 1
            continue
        for label in st.get("move_labels", []):
            mid, gold = label["moveId"], label["effect"]
            label_samples += label["samples"]
            grade({"kind": "type", "moveId": mid, "effect": gold}, True, st)
            grade({"kind": "type", "moveId": mid, "effect": next(e for e in EFFECTS if e != gold)}, False, st)
            dlo, dhi = label.get("damageInterval", (label["damage"], label["damage"]))
            for pct, expected in ((label["damage"], True),
                                  (label["damage"] + max(.5, label["damage"]), False)):
                alo, ahi = pct - BENCHMARK_DAMAGE_SLACK, pct + BENCHMARK_DAMAGE_SLACK
                clear = alo <= dlo and dhi <= ahi if expected else dhi < alo or dlo > ahi
                if clear:
                    grade({"kind": "damage", "moveId": mid, "pct": pct}, expected, st)
                else:
                    by_kind["damage"]["ambiguousLabels"] += 1
            klo, khi = label.get("koInterval", (label["koChance"], label["koChance"]))
            if klo < BENCHMARK_KO_LIKELY <= khi:
                by_kind["ko"]["ambiguousLabels"] += 2
            else:
                likely = klo >= BENCHMARK_KO_LIKELY
                grade({"kind": "ko", "moveId": mid, "likely": likely}, True, st)
                grade({"kind": "ko", "moveId": mid, "likely": not likely}, False, st)
        if st["me_spe"] is not None and st["foe_spe"] is not None:
            order = "us" if st["me_spe"] > st["foe_spe"] else "them" if st["me_spe"] < st["foe_spe"] else "tie"
            grade({"kind": "speed", "order": order, "priority": 0}, True, st)
        if req.actions:
            action = req.actions[0]
            grade({"kind": "legal", "actionKind": action.kind, "index": action.index,
                   "moveId": action.move_id, "itemId": action.item_id}, True, st)
            grade({"kind": "legal", "actionKind": "move", "index": 99,
                   "moveId": "splash", "itemId": None}, False, st)
    correct = sum(row["correct"] for row in by_kind.values())
    wrong = sum(row["wrong"] for row in by_kind.values())
    unknown = sum(row["unknown"] for row in by_kind.values())
    macro_accuracy, macro_unknown = [], []
    for row in by_kind.values():
        labelled = row["correct"] + row["wrong"]
        total = labelled + row["unknown"]
        row.update(samples=total, accuracy=row["correct"] / labelled if labelled else 0,
                   coverage=labelled / total if total else 0,
                   unknownRate=row["unknown"] / total if total else 0)
        if total:
            macro_accuracy.append(row["accuracy"])
            macro_unknown.append(row["unknownRate"])
    hidden_rate = hidden_ok / hidden_n if hidden_n else 1.0
    score = (0.60 * sum(macro_accuracy) / len(macro_accuracy) + 0.35 * hidden_rate
             - 0.15 * sum(macro_unknown) / len(macro_unknown)) if macro_accuracy else 0
    total = correct + wrong + unknown
    return {"correct": correct, "wrong": wrong,
            "accuracy": correct / (correct + wrong) if correct + wrong else 0,
            "hiddenUnknown": hidden_rate, "hiddenN": hidden_n,
            "unknownWhenClear": unknown / total if total else 0, "clearN": total,
            "byKind": by_kind, "engineLabelSamples": label_samples,
            "ambiguousEngineLabels": sum(row["ambiguousLabels"] for row in by_kind.values()), "score": score}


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
