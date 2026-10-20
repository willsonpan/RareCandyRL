"""Heuristic opponent analysis: the algorithmic baseline for the set-inference model (C).

What this answers: *what does the opponent have?* -- which moves, ability, item
and spread each of their Pokemon is likely carrying, which of their bench slots
are still unknown, and how hard their known/likely attacks hit us.

What this deliberately does **not** answer: *what will the opponent do next?*
Predicting a human's next action (and how their rating changes it) is a separate
job with a separate baseline and a separate model slot -- see ``PREDICTORS`` in
``web/models.py``. Keeping them apart matters because they are evaluated
differently: set inference is scored against the revealed team at the end of a
battle, action prediction against the move a human actually chose.

Inputs are public only. The analyzer reads ``engine.observe.observe(battle, side)``
plus the Dex; it never sees the raw ``Battle``, so it cannot know a hidden set.
Its beliefs come from the Smogon usage statistics of the pool in force, updated
with what the battle has already made public.

Rule adaptation:
    * pool / type chart -- the Dex reflects ``species_pool`` and ``type_chart``,
      so candidate moves and damage use the right data
    * ``open_info``     -- species / moves / abilities / items that start public
      are reported as *known* instead of predicted, and unknown-slot counting
      accounts for them
    * ``abilities`` / ``held_items`` off -- those sections are skipped entirely
    * ``stat_formula``  -- under DV rules there are no EVs/natures to guess, so
      the spread section reports the fixed DV stats instead
    * status / paralysis / weather rules feed the speed estimate and the
      ability-elimination step
"""

from __future__ import annotations

from typing import Any

from engine.dex import Dex
from engine.stats import apply_stage, calc_stat, calc_stat_dv
from engine.team import legal_spread

import importlib.util
import os
from pathlib import Path

from .score import (
    _accuracy_mult,
    _combat_foe_hp,
    _combat_foe_stat,
    _hit,
    _known_foe_move_ids,
    _move_info,
    _roll_ko_frac,
    _rule,
    _types,
    IMMUNE,
    active,
    our_staged_stat,
)

MAX_MOVE_CANDIDATES = 6
MAX_ITEM_CANDIDATES = 4
MAX_BENCH_CANDIDATES = 6
LIKELY = 0.25       # a candidate at or above this is called "likely"
STAB_BLEND = 0.0       # extra prior mixed into usage for STAB / high-power moves

# A status on the field rules out the abilities that would have prevented it.
STATUS_RULES_OUT = {
    "slp": ("insomnia", "vitalspirit"),
    "par": ("limber",),
    "brn": ("waterveil",),
    "frz": ("magmaarmor",),
    "psn": ("immunity",),
    "tox": ("immunity",),
}


def _pct(x: float) -> float:
    return round(100.0 * x, 1)


def _visibility(obs: dict[str, Any]) -> dict[str, bool]:
    open_info = set(_rule(obs, "open_info") or [])
    return {
        "pokemon": "pokemon" in open_info,
        "moves": "moves" in open_info,
        "abilities": bool(_rule(obs, "abilities", True)) and "abilities" in open_info,
        "items": bool(_rule(obs, "held_items", True)) and "items" in open_info,
        "abilitiesExist": bool(_rule(obs, "abilities", True)),
        "itemsExist": bool(_rule(obs, "held_items", True)),
        "teamPreview": bool(_rule(obs, "team_preview")),
    }


# --------------------------------------------------------------------------- moves
def _move_allowed(obs: dict[str, Any], dex: Dex, mid: str, banned_moves: set[str]) -> bool:
    if mid in banned_moves:
        return False
    mv = dex.moves.get(mid)
    if mv is None:
        return False
    if _rule(obs, "sleep_moves_clause") and mv.status == "slp":
        return False
    if _rule(obs, "ohko_clause") and getattr(mv, "ohko", False):
        return False
    if _rule(obs, "evasion_moves_clause") and mv.target == "self" and (mv.boosts or {}).get("evasion", 0) > 0:
        return False
    return True


def _move_beliefs(obs: dict[str, Any], foe: dict[str, Any], dex: Dex,
                  banned_moves: set[str] | None = None) -> tuple[list[dict], list[str]]:
    """Known moves at probability 1, then usage (or STAB) candidates for empty slots."""
    banned_moves = banned_moves or set()
    sp = dex.species.get(foe.get("species"))
    known_ids = _known_foe_move_ids(foe, dex)
    all_known = bool(foe.get("moves")) or len(known_ids) >= 4
    out: list[dict] = []
    used = {str(n).lower().replace(" ", "").replace("-", "") for n in foe.get("usedMoves") or []}
    for mid in known_ids:
        mv = dex.moves[mid]
        # "used": seen in this battle; "public": known only from the open team sheet (rules)
        source = "used" if ("usedMoves" not in foe or mid in used or mv.name.lower().replace(" ", "").replace("-", "") in used) \
            else "public"
        out.append({"id": mid, "name": mv.name, "type": mv.type, "category": mv.category,
                    "basePower": mv.base_power, "prob": 100.0, "known": True, "source": source})
    if all_known or sp is None:
        return out, [m["id"] for m in out]

    slots_left = max(0, 4 - len(known_ids))
    usage = (sp.usage or {}).get("moves") or {}
    legal = set(dex.moves) if sp.can_sketch else sp.learnset_pool
    cands = {m: float(w) for m, w in usage.items()
             if m in dex.moves and m in legal and m not in known_ids and w > 0
             and _move_allowed(obs, dex, m, banned_moves)}
    if STAB_BLEND and cands:
        for mid in cands:
            mv = dex.moves[mid]
            extra = 0.0
            if mv.category != "Status" and (mv.base_power or mv.damage):
                extra = 0.35 if mv.type in (sp.types or []) else 0.0
                extra += min(0.2, (mv.base_power or 40) / 500.0)
            cands[mid] += STAB_BLEND * extra
    if not cands:
        # Usage stats are for standard ladders; on a random ruleset they can
        # be empty after clause bans. Fall back to STAB / high-power learnset.
        for mid in legal:
            if mid in known_ids or not _move_allowed(obs, dex, mid, banned_moves):
                continue
            mv = dex.moves.get(mid)
            if mv is None:
                continue
            score = 0.04
            if mv.category != "Status" and (mv.base_power or mv.damage):
                score = 0.12 + (0.35 if mv.type in (sp.types or []) else 0.0)
                score += min(0.2, (mv.base_power or 40) / 500.0)
            cands[mid] = score
    if cands and slots_left:
        # Usage share = fraction of sets carrying the move. Rescale so the
        # candidates add up to the number of slots we still have to fill.
        total = sum(cands.values())
        scale = min(3.0, slots_left / total) if total > 0 else 0.0
        ranked = sorted(cands.items(), key=lambda kv: -kv[1])[:MAX_MOVE_CANDIDATES]
        for mid, w in ranked:
            mv = dex.moves[mid]
            out.append({"id": mid, "name": mv.name, "type": mv.type, "category": mv.category,
                        "basePower": mv.base_power, "prob": _pct(min(0.97, w * scale)), "known": False})
    return out, [m["id"] for m in out]


# --------------------------------------------------------------------------- ability / item
def _ability_beliefs(obs: dict[str, Any], foe: dict[str, Any], dex: Dex, rules_banned: set[str]) -> dict[str, Any]:
    if not _rule(obs, "abilities", True):
        return {"known": False, "candidates": [], "note": "Abilities are switched off by the rules."}
    sp = dex.species.get(foe.get("species"))
    if sp is None or not sp.abilities:
        return {"known": False, "candidates": [], "note": "This generation's Pokemon have no abilities."}
    if foe.get("ability"):
        ab = foe["ability"]
        return {"known": True, "candidates": [{"id": ab, "name": foe.get("abilityName") or ab, "prob": 100.0, "known": True}],
                "note": "Revealed."}
    options = [a for a in sp.abilities if a not in rules_banned]
    if len(options) == 1:
        ab = options[0]
        return {"known": True, "candidates": [{"id": ab, "name": dex.abilities[ab].name if ab in dex.abilities else ab,
                                               "prob": 100.0, "known": True}],
                "note": "Certain: this species has only one legal ability."}
    ruled_out = [a for a in STATUS_RULES_OUT.get(foe.get("status") or "", ()) if a in options]
    options = [a for a in options if a not in ruled_out]
    usage = (sp.usage or {}).get("abilities") or {}
    weights = {a: float(usage.get(a, 0.0)) for a in options}
    if sum(weights.values()) <= 0:
        weights = {a: 1.0 for a in options}
    total = sum(weights.values()) or 1.0
    cands = [{"id": a, "name": dex.abilities[a].name if a in dex.abilities else a,
              "prob": _pct(w / total), "known": False}
             for a, w in sorted(weights.items(), key=lambda kv: -kv[1])]
    note = ""
    if ruled_out:
        names = ", ".join(dex.abilities[a].name if a in dex.abilities else a for a in ruled_out)
        note = f"{names} ruled out: it is {foe.get('status')}."
    return {"known": len(cands) == 1, "candidates": cands, "note": note}


def _item_beliefs(obs: dict[str, Any], foe: dict[str, Any], dex: Dex, rules_banned: set[str]) -> dict[str, Any]:
    if not _rule(obs, "held_items", True) or not dex.items:
        return {"known": False, "candidates": [], "note": "Held items are switched off by the rules."}
    if foe.get("item"):
        return {"known": True, "candidates": [{"id": foe["item"], "name": foe.get("itemName") or foe["item"],
                                               "prob": 100.0, "known": True}], "note": "Revealed."}
    if foe.get("lostItem"):
        return {"known": True, "candidates": [], "note": f"Already used its {foe['lostItem']}."}
    sp = dex.species.get(foe.get("species"))
    usage = (sp.usage or {}).get("items") or {} if sp else {}
    weights = {i: float(w) for i, w in usage.items() if i in dex.items and i not in rules_banned and w > 0}
    if not weights:
        return {"known": False, "candidates": [], "note": "No usage data for this species' items."}
    total = sum(weights.values()) or 1.0
    cands = [{"id": i, "name": dex.items[i].name, "prob": _pct(w / total), "known": False}
             for i, w in sorted(weights.items(), key=lambda kv: -kv[1])[:MAX_ITEM_CANDIDATES]]
    return {"known": False, "candidates": cands, "note": ""}


# --------------------------------------------------------------------------- spread / speed
def _spread_beliefs(obs: dict[str, Any], foe: dict[str, Any], dex: Dex) -> dict[str, Any]:
    sp = dex.species.get(foe.get("species"))
    if sp is None:
        return {}
    level = int(foe.get("level") or _rule(obs, "level", 100) or 100)
    base = sp.base_stats["spe"]
    stage = int((foe.get("boosts") or {}).get("spe", 0))
    dv = _rule(obs, "stat_formula", "iv_ev_nature") == "dv_statexp"
    if dv:
        fixed = calc_stat_dv(base, 15, level)
        lo = hi = likely = fixed
        note = "DV rules: stat experience is maxed, so there is nothing to guess."
        nature, evs = None, None
    else:
        lo = calc_stat(base, 31, 0, level, 0.9)
        hi = calc_stat(base, 31, 252, level, 1.1)
        spreads = (sp.usage or {}).get("spreads") or []
        if spreads:
            top = max(spreads, key=lambda s: s.get("share", 0))
            # gen 1-2 usage spreads (252 everywhere) are not legal under the IV/EV formula: use a legal one
            nature, evs = legal_spread(sp, {"stat_formula": "iv_ev_nature"}, str(top.get("nature", "")).lower(),
                                       dict(top.get("evs") or {}))
            nat = dex.natures.get(nature)
            likely = calc_stat(base, 31, int(evs.get("spe", 0)), level, nat.multiplier("spe") if nat else 1.0)
            note = f"Most common spread ({_pct(float(top.get('share', 0)))}% of sets)."
        else:
            likely = calc_stat(base, 31, 0, level, 1.0)
            nature, evs = None, None
            note = "No spread data for this species."
    out = {"nature": nature, "evs": evs, "note": note,
           "speed": {"min": apply_stage(lo, stage), "likely": apply_stage(likely, stage), "max": apply_stage(hi, stage)}}
    if foe.get("status") == "par":
        div = 2 if _rule(obs, "paralysis_speed", "quarter") == "half" else 4
        out["speed"] = {k: max(1, v // div) for k, v in out["speed"].items()}
        out["speed"]["paralysed"] = True
    return out


def _mark_no_effect(moves: list[dict[str, Any]], me: dict[str, Any], dex: Dex) -> None:
    """Flag predicted damaging moves that cannot affect our active Pokemon (type immunity, a known Levitate).
    The list is the opponent's likely *moveset*, not a prediction of the move it will choose."""
    types = list(me.get("types") or [])
    for m in moves:
        mv = dex.moves.get(m.get("id"))
        if mv is None or mv.category == "Status" or not types:
            continue
        if dex.type_immune(mv.type, types) or (mv.type == "Ground" and me.get("ability") == "levitate"):
            m["noEffect"] = True


def _speed_verdict(obs: dict[str, Any], dex: Dex, speed: dict[str, int]) -> dict[str, Any]:
    me = active(obs.get("me") or {})
    if me is None or not me.get("stats") or not speed:
        return {}
    ours = our_staged_stat(me, "spe")
    if me.get("status") == "par":
        ours = max(1, ours // (2 if _rule(obs, "paralysis_speed", "quarter") == "half" else 4))
    lo, hi = speed.get("min", 0), speed.get("max", 0)
    if ours > hi:
        verdict = "you outspeed it"
    elif ours < lo:
        verdict = "it outspeeds you"
    elif lo == hi == ours:
        # e.g. gen 1-2 DV rules (no investment to guess) with equal base Speed: a coin flip decides every turn
        verdict = "speed tie: a coin flip decides who moves first each turn"
    else:
        verdict = "depends on their investment (a speed tie is possible)" if lo <= ours <= hi else \
            "depends on their investment"
    return {"ours": ours, "theirsMin": lo, "theirsMax": hi, "verdict": verdict}


# --------------------------------------------------------------------------- threat
def _threat(obs: dict[str, Any], attacker: dict[str, Any], target: dict[str, Any], dex: Dex,
            moves: list[dict]) -> dict[str, Any]:
    """Hardest hit ``attacker`` can land on ``target`` among its known/likely moves."""
    if target is None or not target.get("maxhp"):
        return {}
    maxhp = int(target["maxhp"])
    hp = int(target.get("hp") or maxhp)
    best = None
    for m in moves:
        if m["prob"] < 100.0 and m["prob"] / 100.0 < LIKELY:
            continue
        info = _move_info(dex, None, m["id"])
        if info is None or info["category"] == "Status":
            continue
        exp, base, acc = _hit(obs, attacker, target, info, dex, attacker_is_foe=True)
        if exp == IMMUNE:
            continue
        ko = acc * _roll_ko_frac(base, hp)
        cand = {"move": m["name"], "prob": m["prob"], "known": m["known"],
                "damagePct": _pct(min(1.0, exp / maxhp)), "ohkoChance": _pct(min(1.0, ko))}
        if best is None or cand["damagePct"] > best["damagePct"]:
            best = cand
    return best or {}


def _our_best_answer(obs: dict[str, Any], foe: dict[str, Any], dex: Dex, foe_moves: list[dict]) -> list[dict]:
    """Rank our unfainted Pokemon by (damage we deal) - (damage we take)."""
    from .score import _best_hit

    out = []
    for p in (obs.get("me") or {}).get("team") or []:
        if p.get("fainted") or not p.get("maxhp"):
            continue
        deal, _, _ = _best_hit(obs, p, foe, dex, attacker_is_foe=False)
        foe_max = _combat_foe_stat(foe, "hp", dex, obs) or 1
        take = _threat(obs, foe, p, dex, foe_moves)
        take_pct = take.get("damagePct", 0.0)
        deal_pct = _pct(min(1.0, deal / foe_max))
        out.append({"name": p.get("name"), "species": p.get("species"), "isActive": bool(p.get("isActive")),
                    "dealPct": deal_pct, "takePct": take_pct, "margin": round(deal_pct - take_pct, 1)})
    out.sort(key=lambda d: -d["margin"])
    return out


# --------------------------------------------------------------------------- bench
def _bench_candidates(obs: dict[str, Any], dex: Dex, rules_banned_species: set[str], banned_tiers: set[str],
                      revealed: set[str], unknown_slots: int) -> list[dict]:
    """Who is probably on the bench, from usage teammate correlations."""
    if unknown_slots <= 0:
        return []
    scores: dict[str, float] = {}
    for sid in revealed:
        sp = dex.species.get(sid)
        mates = (sp.usage or {}).get("teammates") or {} if sp else {}
        for mate, w in mates.items():
            if mate in revealed or mate in rules_banned_species or mate not in dex.species:
                continue
            if dex.species[mate].tier in banned_tiers:
                continue
            scores[mate] = scores.get(mate, 0.0) + float(w)
    if not scores:
        return []
    n = len(revealed) or 1
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:MAX_BENCH_CANDIDATES]
    return [{"species": s, "name": dex.species[s].name,
             "prob": _pct(min(0.95, w / n)), "types": list(dex.species[s].types)} for s, w in ranked]

def _model_moves(obs: dict[str, Any], foe: dict[str, Any], dex: Dex, moves: list[dict], probs: dict[str, float],
                 banned_moves: set[str]) -> list[dict]:
    """Known moves as the heuristic reports them; the unknown slots' candidates from the model (legal moves only)."""
    known = [m for m in moves if m.get("known")]
    sp = dex.species.get(foe.get("species"))
    if sp is None or len(known) >= 4 or foe.get("moves"):
        return moves
    legal = set(dex.moves) if sp.can_sketch else sp.learnset_pool
    known_ids = {m["id"] for m in known}
    cands = sorted(((mid, p) for mid, p in probs.items()
                    if mid in legal and mid not in known_ids and _move_allowed(obs, dex, mid, banned_moves)),
                   key=lambda kv: -kv[1])[:MAX_MOVE_CANDIDATES]
    if not cands:
        return moves
    out = list(known)
    for mid, p in cands:
        mv = dex.moves[mid]
        out.append({"id": mid, "name": mv.name, "type": mv.type, "category": mv.category, "basePower": mv.base_power,
                    "prob": _pct(min(0.97, p)), "known": False, "source": "model"})
    return out


def _model_item(obs: dict[str, Any], foe: dict[str, Any], dex: Dex, item: dict[str, Any], probs: dict[str, float],
                banned_items: set[str]) -> dict[str, Any]:
    """The model's item candidates, unless the item is known, already used, or switched off by the rules."""
    if not _rule(obs, "held_items", True) or not dex.items or foe.get("item") or foe.get("lostItem"):
        return item
    weights = {i: p for i, p in probs.items() if i in dex.items and i not in banned_items and p > 0}
    total = sum(weights.values())
    if total <= 0:
        return item
    cands = [{"id": i, "name": dex.items[i].name, "prob": _pct(w / total), "known": False}
             for i, w in sorted(weights.items(), key=lambda kv: -kv[1])[:MAX_ITEM_CANDIDATES]]
    return {"known": False, "candidates": cands, "note": "Learned model."}

# --------------------------------------------------------------------------- entry point
def analyze(observation: dict[str, Any], dex: Dex, rules=None, beliefs: dict | None = None) -> dict[str, Any]:
    """Public-information beliefs about the opponent's team. JSON-friendly. ``beliefs`` (the Model analyzer): per
    team position, model probabilities for its moves and item that replace the usage-based candidates."""
    obs = observation
    if rules is not None and not obs.get("rules"):
        values = rules.values if hasattr(rules, "values") else rules
        if isinstance(values, dict):
            obs = {**obs, "rules": values}
    banlist = rules.banlist() if hasattr(rules, "banlist") else {}
    banned_abilities = set(banlist.get("abilities") or ())
    banned_items = set(banlist.get("items") or ())
    banned_moves = set(banlist.get("moves") or ())
    banned_species = set(banlist.get("species") or ())
    banned_tiers = set(banlist.get("tiers") or ())

    vis = _visibility(obs)
    foe_team = (obs.get("opp") or {}).get("team") or []
    me_active = active(obs.get("me") or {})
    foe_active = active(obs.get("opp") or {})

    entries: list[dict[str, Any]] = []
    revealed_species: set[str] = set()
    unknown_slots = 0
    for foe in foe_team:
        if not foe.get("revealed"):
            unknown_slots += 1
            entries.append({"position": foe.get("position"), "revealed": False})
            continue
        revealed_species.add(foe.get("species"))
        moves, _ = _move_beliefs(obs, foe, dex, banned_moves)
        item = _item_beliefs(obs, foe, dex, banned_items)
        b = (beliefs or {}).get(foe.get("position"))
        if b:
            moves = _model_moves(obs, foe, dex, moves, b.get("moves") or {}, banned_moves)
            item = _model_item(obs, foe, dex, item, b.get("items") or {}, banned_items)
        spread = _spread_beliefs(obs, foe, dex)
        entry = {
            "position": foe.get("position"),
            "revealed": True,
            "species": foe.get("species"),
            "name": foe.get("name"),
            "types": list(foe.get("types") or []),
            "isActive": bool(foe.get("isActive")),
            "fainted": bool(foe.get("fainted")),
            "hpPct": foe.get("hpPct"),
            "status": foe.get("status"),
            "estimatedHp": _combat_foe_hp(foe, dex, obs),
            "moves": moves,
            "ability": _ability_beliefs(obs, foe, dex, banned_abilities),
            "item": item,
            "spread": spread,
        }
        if me_active is not None and not foe.get("fainted"):
            _mark_no_effect(moves, me_active, dex)
            entry["threat"] = _threat(obs, foe, me_active, dex, moves)
            if spread.get("speed"):
                entry["speedCheck"] = _speed_verdict(obs, dex, spread["speed"])
        entries.append(entry)

    active_moves = next((e["moves"] for e in entries if e.get("revealed") and e.get("isActive")), [])
    answers = _our_best_answer(obs, foe_active, dex, active_moves) if foe_active is not None else []
    bench = _bench_candidates(obs, dex, banned_species, banned_tiers, revealed_species, unknown_slots)

    advice: list[str] = []
    act = next((e for e in entries if e.get("revealed") and e.get("isActive")), None)
    if act:
        t = act.get("threat") or {}
        if t:
            tag = "" if t.get("known") else f" (predicted, {t['prob']:.0f}%)"
            advice.append(f"{act['name']}'s best hit on you: {t['move']}{tag} for about {t['damagePct']:.0f}%"
                          + (f", {t['ohkoChance']:.0f}% to KO" if t.get("ohkoChance") else ""))
        sc = act.get("speedCheck") or {}
        if sc.get("verdict"):
            rng = str(sc["theirsMin"]) if sc["theirsMin"] == sc["theirsMax"] else f"{sc['theirsMin']}-{sc['theirsMax']}"
            advice.append(f"Speed: {sc['verdict']} ({sc['ours']} vs {rng}).")
        unknown_moves = [m for m in act["moves"] if not m["known"]]
        if unknown_moves:
            top = ", ".join(f"{m['name']} {m['prob']:.0f}%" for m in unknown_moves[:3])
            advice.append(f"Unseen moves it probably has: {top}.")
    if answers:
        best = answers[0]
        advice.append(f"Best matchup on your side: {best['name']} (deals ~{best['dealPct']:.0f}%, takes ~{best['takePct']:.0f}%).")
    if unknown_slots and bench:
        advice.append(f"{unknown_slots} of their Pokemon are still unseen; most likely "
                      + ", ".join(f"{b['name']} {b['prob']:.0f}%" for b in bench[:3]) + ".")
    elif unknown_slots:
        advice.append(f"{unknown_slots} of their Pokemon are still unseen.")

    return {
        "analyzer": HeuristicAnalyzer.id,
        "analyzerName": HeuristicAnalyzer.name,
        "gen": dex.gen,
        "visibility": vis,
        "unknownSlots": unknown_slots,
        "team": entries,
        "benchCandidates": bench,
        "answers": answers,
        "advice": advice,
    }


class HeuristicAnalyzer:
    """Usage-prior set inference, updated with what the battle has revealed."""

    id = "heuristic"
    name = "Heuristic analyzer"
    kind = "sets"
    description = ("Predicts the opponent's moves, ability, item and spread from the usage statistics of the "
                   "selected pool, then narrows them with everything the battle has made public.")
    available = True

    def analyze(self, observation: dict[str, Any], dex: Dex, rules=None) -> dict[str, Any]:
        return analyze(observation, dex, rules)

class _Available:
    """Class-level ``available`` that is re-checked on every access (a checkpoint may appear while running)."""

    def __get__(self, obj, owner):
        return owner.is_available()


class ModelAnalyzer:
    """The learned set-inference model (C): battle_bot/infer_net.py, trained on simulated games (train_infer.py).
    Shows the model's item and unseen-move probabilities; everything else as the heuristic analyzer."""

    id = "model"
    name = "Model analyzer"
    kind = "sets"
    description = ("A neural network trained on 1.6 million positions of simulated games. It predicts the opponent's "
                   "item much better than usage statistics (85% vs 70% on held-out games) and its unseen moves "
                   "slightly better; spread, ability and bench as the heuristic analyzer. Simulated teams are "
                   "usage-based, so real players' teams may differ.")
    available = _Available()

    @staticmethod
    def checkpoint_path() -> Path:
        env = os.environ.get("RARECANDY_INFER")
        return Path(env) if env else Path(__file__).resolve().parents[1] / "checkpoints" / "infer_v1.pt"

    @classmethod
    def is_available(cls) -> bool:
        return importlib.util.find_spec("torch") is not None and cls.checkpoint_path().exists()

    def analyze(self, observation: dict[str, Any], dex: Dex, rules=None) -> dict[str, Any]:
        b, note = None, ""
        try:
            from battle_bot.infer_analyzer import beliefs
            b = beliefs(observation, dex, rules, str(self.checkpoint_path()))
            if b is None:
                note = "The model does not cover these rules: showing the heuristic beliefs."
        except Exception as e:                       # a model problem must not break the battle screen
            note = f"The model failed ({type(e).__name__}): showing the heuristic beliefs."
        out = analyze(observation, dex, rules, beliefs=b)
        out["analyzer"], out["analyzerName"] = self.id, self.name
        if note:
            out["advice"].insert(0, note)
        return out