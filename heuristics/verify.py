"""Check claims using public evidence, legal requests and bounded estimates.

Damage is potential damage as a fraction of maximum HP (overkill is allowed).
KO claims concern this move against the current target, assuming it stays in and
public conditions do not change before execution. Hidden spreads/abilities are
bounded; unsupported mechanics or overlapping bounds produce unknown verdicts.
"""

from __future__ import annotations

import math
from typing import Any

from engine.actions import Request
from engine.dex import Dex

from .score import active
from .verify_calc import estimate_move, rules_for, speed_range

SPEED_TOSSUP = 0.18       # safety margin between disjoint public speed ranges
KO_LIKELY = 0.55       # a likely-KO claim requires this probability across the range
DAMAGE_SLACK = 0.08       # tolerance in full health-bar units


def _result(claim, verdict, reason, **details):
    return {**{k: v for k, v in claim.items() if k != "legalActions"},
            "verdict": verdict, "confidence": 0.0 if verdict is None else 1.0,
            "reason": reason, **details}


def _effect(mid, foe, dex, rules):
    move = dex.moves[mid]
    type_ = move.type
    if mid == "struggle" and rules["struggle"] != "gen1_normal":
        type_ = "???"
    elif mid == "hiddenpower":
        type_ = "Dark"
    types = foe.get("types") or dex.species[foe["species"]].types
    immune = dex.type_immune(type_, types) and not move.ignore_immunity
    stage = dex.effectiveness(type_, types)
    return ("immune" if immune else "se" if stage > 0 else "nve" if stage < 0 else "neutral"), type_, types


def _speed_claim(claim, obs, dex, rules):
    if claim.get("order") not in ("us", "them", "tie"):
        return _result(claim, None, "Unknown speed-order claim.")
    if claim.get("priority", 0) != 0:
        return _result(claim, None, "Move order needs both actions' priorities; this helper checks equal-priority speed.")
    ours, theirs = speed_range(obs, dex, rules, False), speed_range(obs, dex, rules, True)
    details = {"speedRanges": {"us": list(ours), "them": list(theirs)}}
    if ours[0] == ours[1] == theirs[0] == theirs[1]:
        return _result(claim, claim["order"] == "tie", "Public speeds are tied at equal priority.", **details)
    if ours[0] > theirs[1]:
        order, gap = "us", (ours[0] - theirs[1]) / max(1, theirs[1])
    elif theirs[0] > ours[1]:
        order, gap = "them", (theirs[0] - ours[1]) / max(1, ours[1])
    else:
        return _result(claim, None, "Hidden stats, abilities or status mechanics can change the speed order.", **details)
    if gap < SPEED_TOSSUP:
        return _result(claim, None, "Public speed ranges are too close to call safely.", **details)
    return _result(claim, claim["order"] == order,
                   "Speed ranges establish this order for equal-priority actions.", **details)


def check_claim(claim: dict[str, Any], obs: dict[str, Any], dex: Dex, rules=None,
                *, request: Request | None = None) -> dict[str, Any]:
    """Grade a claim. Legality evidence must be a separately supplied Request."""
    kind = claim.get("kind")
    if kind == "legal":
        if request is None:
            return _result(claim, None, "A trusted current request is required to check legality.")
        key = (claim.get("actionKind"), claim.get("index"), claim.get("moveId"), claim.get("itemId"))
        legal = any((a.kind, a.index, a.move_id, a.item_id) == key for a in request.actions)
        return _result(claim, legal, "Listed in the current request." if legal else "Not a legal action this turn.")
    me, foe = active(obs.get("me") or {}), active(obs.get("opp") or {})
    if me is None:
        return _result(claim, None, "You have no active Pokemon.")
    if foe is None or not foe.get("revealed"):
        return _result(claim, None, "The opponent is hidden, so this claim cannot be checked.")
    rules = rules_for(obs, rules)
    if kind == "speed":
        return _speed_claim(claim, obs, dex, rules)
    mid = claim.get("moveId")
    if kind not in ("type", "damage", "ko"):
        return _result(claim, None, f"Unknown claim kind {kind!r}.")
    if mid not in dex.moves:
        return _result(claim, None, "Unknown move.")
    if kind == "type":
        want = claim.get("effect")
        if want not in ("se", "nve", "immune", "neutral"):
            return _result(claim, None, "Unknown type-chart effect.")
        effect, type_, types = _effect(mid, foe, dex, rules)
        return _result(claim, effect == want,
                       f"Type chart: {type_} vs {'/'.join(types)} is {effect}; ability effects are checked in damage/KO claims.",
                       scope="type-chart")
    if dex.moves[mid].category == "Status":
        return _result(claim, None, "Not a damaging move.")
    if request is not None and not any(a.kind == "move" and a.move_id == mid for a in request.actions):
        return _result(claim, False, "This move is not available in the current request.")
    if request is None:
        return _result(claim, None, "A trusted current request is required for a turn-specific damage or KO claim.")
    estimate = estimate_move(obs, dex, rules, mid)
    if estimate.damage_range is None:
        return _result(claim, None, estimate.reason)
    details = {"damageEstimate": round(estimate.damage, 4),
               "damageRange": [round(v, 4) for v in estimate.damage_range],
               "koChanceRange": [round(v, 4) for v in estimate.ko_range],
               "hitChanceRange": [round(v, 4) for v in estimate.hit_range],
               "assumption": "Current target stays in; public state is unchanged before your move."}
    if kind == "ko":
        want = claim.get("likely", True)
        if not isinstance(want, bool):
            return _result(claim, None, "The likely field must be true or false.")
        lo, hi = estimate.ko_range
        reason = f"KO chance range {100 * lo:.0f}-{100 * hi:.0f}% (likely threshold {100 * KO_LIKELY:.0f}%). {estimate.reason}"
        if lo < KO_LIKELY <= hi:
            return _result(claim, None, reason, **details)
        return _result(claim, (lo >= KO_LIKELY) == want, reason, **details)
    try:
        claimed = float(claim["pct"])
    except (KeyError, ValueError, TypeError):
        return _result(claim, None, "Damage must be a finite, non-negative fraction of maximum HP.")
    if not math.isfinite(claimed) or claimed < 0:
        return _result(claim, None, "Damage must be a finite, non-negative fraction of maximum HP.")
    lo, hi = estimate.damage_range
    tolerance = max(0.0, DAMAGE_SLACK)
    accepted_lo, accepted_hi = claimed - tolerance, claimed + tolerance
    verdict = True if accepted_lo - 1e-9 <= lo and hi <= accepted_hi + 1e-9 else (
        False if hi < accepted_lo - 1e-9 or lo > accepted_hi + 1e-9 else None)
    reason = f"Expected potential damage {100 * lo:.0f}-{100 * hi:.0f}% of maximum HP. {estimate.reason}"
    return _result(claim, verdict, reason, **details)


def claims_for_position(obs: dict[str, Any], request: Request, dex: Dex, rules=None) -> list[dict[str, Any]]:
    """Generate claims only about attacking actions in the trusted request."""
    me, foe = active(obs.get("me") or {}), active(obs.get("opp") or {})
    if request.kind in ("end", "wait"):
        return []
    if me is None or foe is None or not foe.get("revealed"):
        return [{"kind": "speed", "text": "The opponent is hidden; speed order is unknown.", "order": "us"}]
    rules = rules_for(obs, rules)
    out = []
    foe_name = foe.get("name") or foe.get("species") or "the foe"
    seen = set()
    labels = {"se": "super-effective", "nve": "not very effective", "immune": "immune", "neutral": "neutral"}
    for action in request.actions:
        mid = action.move_id
        if action.kind != "move" or mid not in dex.moves or mid in seen:
            continue
        seen.add(mid)
        move = dex.moves[mid]
        if move.category == "Status":
            continue
        effect, _, _ = _effect(mid, foe, dex, rules)
        out.append({"kind": "type", "moveId": mid, "effect": effect,
                    "text": f"Type chart: {move.name} vs {foe_name} is {labels[effect]}"})
        estimate = estimate_move(obs, dex, rules, mid)
        if estimate.damage is not None:
            out.append({"kind": "damage", "moveId": mid, "pct": round(estimate.damage, 4),
                        "text": f"Estimated {move.name} damage: {100 * estimate.damage:.0f}% of {foe_name}'s maximum HP"})
        else:
            out.append({"kind": "damage", "moveId": mid, "pct": 0,
                        "text": f"{move.name}'s damage cannot be estimated safely yet"})
        # Include negative and uncertain KO claims, rather than hiding them.
        lo, hi = estimate.ko_range or (0, 1)
        likely = lo >= KO_LIKELY if lo >= KO_LIKELY or hi < KO_LIKELY else True
        text = (f"{move.name} is likely to KO {foe_name} with this move" if likely else
                f"{move.name} is unlikely to KO {foe_name} with this move")
        if lo < KO_LIKELY <= hi:
            text = f"Whether {move.name} is likely to KO {foe_name} is uncertain"
        out.append({"kind": "ko", "moveId": mid, "likely": likely, "text": text})
        if len(out) >= 9:
            break
    ours, theirs = speed_range(obs, dex, rules, False), speed_range(obs, dex, rules, True)
    order = "us" if ours[0] > theirs[1] else "them" if theirs[0] > ours[1] else "tie"
    out.append({"kind": "speed", "order": order,
                "text": "Your speed exceeds the foe's" if order == "us" else
                        "The foe's speed exceeds yours" if order == "them" else "Speed order is uncertain"})
    return out


def verify(observation: dict[str, Any], request: Request, dex: Dex, rules=None) -> dict[str, Any]:
    claims = [check_claim(raw, observation, dex, rules, request=request)
              for raw in claims_for_position(observation, request, dex, rules)]
    counts = {"true": sum(c["verdict"] is True for c in claims),
              "false": sum(c["verdict"] is False for c in claims),
              "unknown": sum(c["verdict"] is None for c in claims)}
    return {"verifier": HeuristicVerifier.id, "verifierName": HeuristicVerifier.name,
            "claims": claims, "counts": counts,
            "advice": [f"{counts['true']} verified; {counts['false']} false; {counts['unknown']} unknown.",
                       "Damage uses maximum HP. Estimates assume the target stays in and public conditions remain unchanged."]}


class HeuristicVerifier:
    """Public-evidence checker with bounded speed, damage and KO estimates."""

    id = "heuristic"
    name = "Heuristic verifier"
    kind = "verify"
    description = ("Checks type-chart, speed-order, damage and KO claims against public information. "
                   "Does not play, build teams, or look at hidden sets.")
    available = True

    def verify(self, observation: dict[str, Any], request: Request, dex: Dex, rules=None) -> dict[str, Any]:
        return verify(observation, request, dex, rules)

    def check(self, claim: dict[str, Any], observation: dict[str, Any], dex: Dex, rules=None,
              *, request: Request | None = None) -> dict[str, Any]:
        return check_claim(claim, observation, dex, rules, request=request)


class ModelVerifier:
    """Placeholder for the learned process-reward classifier (V)."""

    id = "model"
    name = "Model verifier"
    kind = "verify"
    description = "Learned claim checker / process reward model. Not trained yet."
    available = False

    def verify(self, observation: dict[str, Any], request: Request, dex: Dex, rules=None) -> dict[str, Any]:
        raise NotImplementedError("no verifier model has been trained yet")
