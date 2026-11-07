"""Heuristic rating-calibrated human predictor (roadmap model G).

Job: rank the legal actions the way a player of rating *R* would, not the way
that wins. Same observation as the battle policy, opposite objective.

Without rated human replays the stand-in is a temperature / blunder mix of the
greedy scores: low ratings flatten toward uniform (random clicks), high ratings
collapse onto greedy. That is the Maia-style n-gram table's role until replay
data exists — an algorithm to beat, not a trained clone.

Never sees the raw ``Battle``.
"""

from __future__ import annotations

import math
from typing import Any

from engine.actions import Action, Request
from engine.dex import Dex

from .score import active, pokemon_at, score_legal_actions

# Tunable skill curve. Rating 1000 ~ random among non-terrible actions;
# 1800 ~ greedy. Mid ratings interpolate.
T_AT_1000 = 7.92
T_AT_1800 = 0.4
P_BLUNDER_1000 = 0.4608
P_BLUNDER_1800 = 0.024
RATING_LO = 1000.0
RATING_HI = 1800.0


def _lerp(lo: float, hi: float, rating: float) -> float:
    t = (float(rating) - RATING_LO) / (RATING_HI - RATING_LO)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return lo + (hi - lo) * t


def temperature(rating: float) -> float:
    return max(0.12, _lerp(T_AT_1000, T_AT_1800, rating))


def blunder_p(rating: float) -> float:
    return max(0.0, _lerp(P_BLUNDER_1000, P_BLUNDER_1800, rating))


def _softmax(scores: list[float], temp: float) -> list[float]:
    if not scores:
        return []
    cap = max(scores)
    scaled = [(s - cap) / temp for s in scores]
    exps = [math.exp(min(40.0, x)) for x in scaled]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


def _action_name(action: Action, obs: dict[str, Any], dex: Dex) -> str:
    if action.kind == "move":
        if action.move_id == "struggle" or action.index < 0:
            return "Struggle"
        me = active(obs.get("me") or {})
        if me:
            moves = me.get("moves") or []
            if 0 <= action.index < len(moves):
                return moves[action.index].get("name") or action.move_id or "Move"
        if action.move_id and action.move_id in dex.moves:
            return dex.moves[action.move_id].name
        return action.move_id or "Move"
    if action.kind == "switch":
        p = pokemon_at(obs.get("me") or {}, action.index)
        return f"Switch to {p.get('name') or p.get('species')}" if p else f"Switch {action.index}"
    if action.kind == "item":
        return f"Use {action.item_id}"
    if action.kind == "recharge":
        return "Recharge"
    return action.kind


def predict(observation: dict[str, Any], request: Request, dex: Dex, rules=None,
            rating: float = 1500) -> dict[str, Any]:
    """Softmax over greedy scores at this rating. Does not pick a winner."""
    if not request.actions:
        return {"predictor": HeuristicPredictor.id, "predictorName": HeuristicPredictor.name,
                "rating": int(rating), "actions": [], "advice": ["No legal actions."]}
    scored = score_legal_actions(observation, request, dex, mode="greedy", rules=rules)
    temp = temperature(rating)
    p_blunder = blunder_p(rating)
    probs = _softmax([s for _, s in scored], temp)
    if p_blunder > 0 and probs:
        n = len(probs)
        probs = [(1.0 - p_blunder) * p + p_blunder / n for p in probs]
        z = sum(probs) or 1.0
        probs = [p / z for p in probs]
    ranked = []
    for (action, score), p in zip(scored, probs):
        ranked.append({
            "kind": action.kind,
            "index": action.index,
            "moveId": action.move_id,
            "itemId": action.item_id,
            "name": _action_name(action, observation, dex),
            "score": round(score, 2),
            "prob": round(100.0 * p, 1),
        })
    ranked.sort(key=lambda d: -d["prob"])
    if ranked:
        ranked[0]["top"] = True
    top = ranked[0] if ranked else None
    advice = []
    if top:
        advice.append(f"A {int(rating)}-rated player is most likely to pick {top['name']} ({top['prob']:.0f}%).")
        if p_blunder > 0.1:
            advice.append("Lower ratings still throw in a fair number of random clicks.")
    return {
        "predictor": HeuristicPredictor.id,
        "predictorName": HeuristicPredictor.name,
        "rating": int(rating),
        "temperature": round(temp, 3),
        "blunder": round(p_blunder, 3),
        "actions": ranked,
        "advice": advice,
    }


def sample_action(observation: dict[str, Any], request: Request, dex: Dex, rng,
                  rules=None, rating: float = 1500) -> Action:
    """Draw one action from the rating-conditioned distribution (for eval stand-ins)."""
    out = predict(observation, request, dex, rules, rating)
    if not request.actions:
        raise ValueError("no legal actions")
    r = rng.random()
    acc = 0.0
    by_key = {(a.kind, a.index, a.move_id, a.item_id): a for a in request.actions}
    for row in out["actions"]:
        acc += row["prob"] / 100.0
        if r <= acc:
            return by_key.get((row["kind"], row["index"], row.get("moveId"), row.get("itemId"))) or request.actions[0]
    return request.actions[0]


class HeuristicPredictor:
    """Temperature / blunder mix of greedy scores, indexed by a rating."""

    id = "heuristic"
    name = "Heuristic predictor"
    kind = "behaviour"
    description = ("Predicts which legal action a player of a given rating would click: low ratings "
                   "look like random, high ratings look like greedy. Not trained to win.")
    available = True

    def predict(self, observation: dict[str, Any], request: Request, dex: Dex, rules=None,
                rating: float = 1500) -> dict[str, Any]:
        return predict(observation, request, dex, rules, rating)


class ModelPredictor:
    """Placeholder for the rating-conditioned behaviour clone (G)."""

    id = "model"
    name = "Human predictor"
    kind = "behaviour"
    description = "Rating-conditioned prediction of a human's next action. Needs human replay data; not trained yet."
    available = False

    def predict(self, observation: dict[str, Any], request, dex, rules=None, rating: float = 1500) -> dict[str, Any]:
        raise NotImplementedError("no human predictor has been trained yet")
