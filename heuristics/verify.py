"""Heuristic process verifier (roadmap model V).

Job: grade a claim about the *current public state* as true, false, or unknown.
It does not pick actions, build teams, or infer hidden sets. Inputs are
``observe()`` plus Dex; the raw ``Battle`` is never passed in.

Claim kinds the heuristic can check from public information:
    type     super-effective / not-very-effective / immune on the revealed foe
    speed    who moves first (uses the same public speed estimate as greedy)
    damage   expected damage as a fraction of the foe's estimated HP
    ko       chance this move KOs this turn
    legal    whether an action is in the current request (always the request list)

Unknown is the honest answer when the foe is unrevealed or the numbers sit
inside the toss-up band. Eval scripts may peek at the real Battle for labels;
this module never does.
"""

from __future__ import annotations

from typing import Any

from engine.actions import Request
from engine.dex import Dex

from .score import (
    _combat_foe_hp,
    _first_prob,
    _hit,
    _move_info,
    _p_ko,
    _types,
    active,
    our_move_view,
    IMMUNE,
)

# Tunable: speed claims inside this |P(we first) - 0.5| band are "unknown".
SPEED_TOSSUP = 0.18
# KO claim is "likely" at or above this hit chance.
KO_LIKELY = 0.55
# Damage-range slack as a fraction of estimated foe HP (covers the 85-100% roll).
DAMAGE_SLACK = 0.08


def _attach_rules(obs: dict[str, Any], rules) -> dict[str, Any]:
    if rules is None or obs.get("rules"):
        return obs
    values = rules.values if hasattr(rules, "values") else rules
    if isinstance(values, dict):
        return {**obs, "rules": values}
    return obs


def _foe_name(foe: dict[str, Any]) -> str:
    return foe.get("name") or foe.get("species") or "the foe"


def _move_label(info: dict[str, Any] | None, mid: str | None) -> str:
    if info and info.get("id"):
        return str(info["id"])
    return mid or "the move"


def check_claim(claim: dict[str, Any], obs: dict[str, Any], dex: Dex, rules=None) -> dict[str, Any]:
    """Grade one claim. Returns verdict True / False / None (unknown)."""
    obs = _attach_rules(obs, rules)
    kind = claim.get("kind")
    me, foe = active(obs.get("me") or {}), active(obs.get("opp") or {})
    if kind == "legal":
        req_actions = claim.get("legalActions") or []
        key = (claim.get("actionKind"), claim.get("index"), claim.get("moveId"), claim.get("itemId"))
        hit = any((a.get("kind"), a.get("index"), a.get("moveId"), a.get("itemId")) == key for a in req_actions)
        return {**claim, "verdict": bool(hit), "confidence": 1.0,
                "reason": "Listed among this turn's legal actions." if hit else "Not a legal action this turn."}

    if me is None:
        return {**claim, "verdict": None, "confidence": 0.0, "reason": "You have no active Pokemon."}
    if foe is None or not foe.get("revealed"):
        return {**claim, "verdict": None, "confidence": 0.0,
                "reason": "The opponent is not public, so this claim cannot be checked."}

    if kind == "type":
        mid = claim.get("moveId")
        info = _move_info(dex, None, mid)
        if info is None:
            return {**claim, "verdict": None, "confidence": 0.0, "reason": "Unknown move."}
        types = _types(foe, dex)
        immune = dex.type_immune(info["type"], types) and not info.get("ignore_immunity")
        stage = -2 if immune else int(dex.effectiveness(info["type"], types))
        want = claim.get("effect")  # "se" | "nve" | "immune" | "neutral"
        if want == "immune":
            verdict = immune
        elif want == "se":
            verdict = (not immune) and stage > 0
        elif want == "nve":
            verdict = (not immune) and stage < 0
        else:
            verdict = (not immune) and stage == 0
        label = "immune" if immune else ("super-effective" if stage > 0 else "not-very-effective" if stage < 0 else "neutral")
        return {**claim, "verdict": bool(verdict), "confidence": 1.0,
                "reason": f"{info['type']} vs {'/'.join(types) or '?'} is {label}."}

    if kind == "speed":
        p = _first_prob(me, foe, dex, int(claim.get("priority") or 0), obs)
        want = claim.get("order")  # "us" | "them" | "tie"
        if abs(p - 0.5) < SPEED_TOSSUP:
            return {**claim, "verdict": None, "confidence": round(1.0 - abs(p - 0.5) * 2, 2),
                    "reason": "Public speed estimates are too close to call."}
        actual = "us" if p > 0.5 else "them"
        return {**claim, "verdict": actual == want, "confidence": round(min(1.0, abs(p - 0.5) * 2), 2),
                "reason": f"Estimated P(you move first) = {p:.2f}."}

    if kind in ("damage", "ko"):
        mid = claim.get("moveId")
        view = None
        if mid:
            me_moves = me.get("moves") or []
            view = next((m for m in me_moves if m.get("id") == mid), None)
        info = _move_info(dex, view, mid)
        if info is None or info["category"] == "Status":
            return {**claim, "verdict": None, "confidence": 0.0, "reason": "Not a damaging move."}
        exp, base, acc = _hit(obs, me, foe, info, dex, attacker_is_foe=False)
        foe_hp = _combat_foe_hp(foe, dex, obs) or 1
        if exp == IMMUNE:
            if kind == "ko":
                return {**claim, "verdict": False, "confidence": 1.0, "reason": "The move does not hit."}
            return {**claim, "verdict": False, "confidence": 1.0, "reason": "The move does no damage."}
        hp_now = foe.get("hpPct")
        live_hp = int(round((hp_now / 100.0) * foe_hp)) if hp_now is not None else foe_hp
        live_hp = max(1, live_hp)
        if kind == "ko":
            p_ko = _p_ko(info, base, acc, live_hp)
            likely = p_ko >= KO_LIKELY
            want = bool(claim.get("likely", True))
            return {**claim, "verdict": likely == want, "confidence": round(max(p_ko, 1.0 - p_ko), 2),
                    "reason": f"KO chance this turn ~{100 * p_ko:.0f}% (threshold {100 * KO_LIKELY:.0f}%)."}
        pct = exp / foe_hp
        lo = max(0.0, pct - DAMAGE_SLACK)
        hi = min(1.5, pct + DAMAGE_SLACK)
        claimed = float(claim.get("pct") or 0.0)
        inside = lo - 1e-9 <= claimed <= hi + 1e-9
        return {**claim, "verdict": inside, "confidence": 0.7,
                "reason": f"Expected ~{100 * pct:.0f}% of their bar (range {100 * lo:.0f}-{100 * hi:.0f}%)."}

    return {**claim, "verdict": None, "confidence": 0.0, "reason": f"Unknown claim kind {kind!r}."}


def claims_for_position(obs: dict[str, Any], request: Request, dex: Dex, rules=None) -> list[dict[str, Any]]:
    """A short list of checkable claims about the current public position."""
    obs = _attach_rules(obs, rules)
    me, foe = active(obs.get("me") or {}), active(obs.get("opp") or {})
    out: list[dict[str, Any]] = []
    if me is None or foe is None or not foe.get("revealed"):
        return [{"kind": "speed", "text": "The opponent is hidden; no public claims to check.",
                 "order": "us", "priority": 0}]
    foe_name = _foe_name(foe)
    types = _types(foe, dex)
    for mv in me.get("moves") or []:
        mid = mv.get("id")
        info = _move_info(dex, mv, mid)
        if info is None or info["category"] == "Status" or not (info.get("basePower") or info.get("damage")):
            continue
        immune = dex.type_immune(info["type"], types) and not info.get("ignore_immunity")
        stage = -2 if immune else int(dex.effectiveness(info["type"], types))
        if immune:
            effect, text = "immune", f"{mv.get('name') or mid} does not affect {foe_name}"
        elif stage > 0:
            effect, text = "se", f"{mv.get('name') or mid} is super-effective on {foe_name}"
        elif stage < 0:
            effect, text = "nve", f"{mv.get('name') or mid} is not very effective on {foe_name}"
        else:
            effect, text = "neutral", f"{mv.get('name') or mid} is neutral on {foe_name}"
        out.append({"kind": "type", "moveId": mid, "effect": effect, "text": text})
        exp, base, acc = _hit(obs, me, foe, info, dex, attacker_is_foe=False)
        if exp != IMMUNE:
            foe_hp = _combat_foe_hp(foe, dex, obs) or 1
            pct = min(1.5, exp / foe_hp)
            out.append({"kind": "damage", "moveId": mid, "pct": round(pct, 3),
                        "text": f"{mv.get('name') or mid} deals about {100 * pct:.0f}% of {foe_name}'s HP"})
            live_hp = int(round(((foe.get("hpPct") or 100) / 100.0) * foe_hp))
            p_ko = _p_ko(info, base, acc, max(1, live_hp))
            if p_ko >= KO_LIKELY:
                out.append({"kind": "ko", "moveId": mid, "likely": True,
                            "text": f"{mv.get('name') or mid} is likely to KO {foe_name} this turn"})
        if len(out) >= 8:
            break
    p = _first_prob(me, foe, dex, 0, obs)
    order = "us" if p >= 0.5 else "them"
    text = f"You outspeed {foe_name}" if order == "us" else f"{foe_name} outspeeds you"
    out.append({"kind": "speed", "order": order, "priority": 0, "text": text})
    return out[:10]


def verify(observation: dict[str, Any], request: Request, dex: Dex, rules=None) -> dict[str, Any]:
    """Run the heuristic verifier on auto-generated claims for this request."""
    obs = _attach_rules(observation, rules)
    claims = []
    for raw in claims_for_position(obs, request, dex, rules):
        graded = check_claim(raw, obs, dex, rules)
        claims.append(graded)
    true_n = sum(1 for c in claims if c.get("verdict") is True)
    false_n = sum(1 for c in claims if c.get("verdict") is False)
    unk_n = sum(1 for c in claims if c.get("verdict") is None)
    advice = []
    if true_n:
        advice.append(f"{true_n} public claim{'s' if true_n != 1 else ''} check out.")
    if false_n:
        advice.append(f"{false_n} claim{'s' if false_n != 1 else ''} look false given what is public.")
    if unk_n:
        advice.append(f"{unk_n} claim{'s' if unk_n != 1 else ''} cannot be checked yet.")
    return {
        "verifier": HeuristicVerifier.id,
        "verifierName": HeuristicVerifier.name,
        "claims": claims,
        "counts": {"true": true_n, "false": false_n, "unknown": unk_n},
        "advice": advice,
    }


class HeuristicVerifier:
    """Pocket calculator over the type chart, public speed, and expected damage."""

    id = "heuristic"
    name = "Heuristic verifier"
    kind = "verify"
    description = ("Checks type-chart, speed-order, damage and KO claims against public information. "
                   "Does not play, build teams, or look at hidden sets.")
    available = True

    def verify(self, observation: dict[str, Any], request: Request, dex: Dex, rules=None) -> dict[str, Any]:
        return verify(observation, request, dex, rules)

    def check(self, claim: dict[str, Any], observation: dict[str, Any], dex: Dex, rules=None) -> dict[str, Any]:
        return check_claim(claim, observation, dex, rules)


class ModelVerifier:
    """Placeholder for the learned process-reward classifier (V)."""

    id = "model"
    name = "Model verifier"
    kind = "verify"
    description = "Learned claim checker / process reward model. Not trained yet."
    available = False

    def verify(self, observation: dict[str, Any], request: Request, dex: Dex, rules=None) -> dict[str, Any]:
        raise NotImplementedError("no verifier model has been trained yet")
