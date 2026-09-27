"""Heuristic counterfactual metagame (roadmap model J).

Job: a usage distribution over species (and a note on sets) for *this* ruleset,
including rulesets with no human ladder. Starts from Smogon usage of the pool
in force, then reweights by what the rules actually allow (banned species/moves,
items off, type-chart drops) and, when battle fitness has been recorded, by
who has been winning.

Never looks at a hidden opponent team; this runs before the battle.
"""

from __future__ import annotations

import math
from typing import Any

from engine.dex import Dex
from engine.state import PokemonSet
from engine.team import TeamValidationError, random_team, validate_set, validate_team

from .select import _legal_moves, heuristic_set, meta_profile

# Tunable mix: how much legality / chart / fitness move the Smogon prior.
W_PRIOR = 1.0
W_LEGAL_MOVES = 0.45       # fraction of the species' used moves still legal
W_CHART = 0.35             # penalty when the species lost a type on this chart
W_ITEMS_OFF = 0.30         # leftover-dependent species when held items are off
W_FITNESS = 0.40           # win-rate vs the field, once battles have been recorded
FITNESS_PRIOR = 8.0        # Laplace smoothing on recorded wins/games

# (gen, chart, tier, items, sleep_clause) -> species -> (wins, games)
_FITNESS: dict[tuple, dict[str, list[float]]] = {}


def _fit_key(rules) -> tuple:
    values = rules.values if hasattr(rules, "values") else rules
    return (getattr(rules, "gen", 3), getattr(rules, "chart", "gen2_5"),
            values.get("tier", "ou") if isinstance(values, dict) else "ou",
            bool(values.get("held_items", True)) if isinstance(values, dict) else True,
            bool(values.get("sleep_moves_clause", False)) if isinstance(values, dict) else False)


def record_fitness(rules, species_id: str, won: bool) -> None:
    """Call from eval after a battle: one count per species that was on a side."""
    bucket = _FITNESS.setdefault(_fit_key(rules), {})
    rec = bucket.setdefault(species_id, [0.0, 0.0])
    rec[1] += 1.0
    rec[0] += 1.0 if won else 0.0


def clear_fitness() -> None:
    _FITNESS.clear()


def _fitness(rules, sid: str) -> float:
    bucket = _FITNESS.get(_fit_key(rules)) or {}
    wins, games = bucket.get(sid, [0.0, 0.0])
    return (wins + 0.5 * FITNESS_PRIOR) / (games + FITNESS_PRIOR)


def _legal_move_frac(dex: Dex, sid: str, rules, bl: dict) -> float:
    sp = dex.species.get(sid)
    if sp is None:
        return 0.0
    usage = (sp.usage or {}).get("moves") or {}
    if not usage:
        return 1.0
    legal = set(_legal_moves(dex, sp, rules, bl))
    used = [(m, float(w)) for m, w in usage.items() if w > 0]
    if not used:
        return 1.0
    keep = sum(w for m, w in used if m in legal)
    tot = sum(w for _, w in used)
    return keep / tot if tot else 1.0


def _chart_factor(dex: Dex, sid: str) -> float:
    mods = getattr(dex, "modifications", None) or {}
    retyped = (mods.get("retypedSpecies") or {}) if isinstance(mods, dict) else {}
    removed = set(mods.get("removedSpecies") or []) if isinstance(mods, dict) else set()
    if sid in removed:
        return 0.0
    if sid in retyped:
        return 0.65
    return 1.0


def _item_factor(dex: Dex, sid: str, rules) -> float:
    if rules["held_items"]:
        return 1.0
    sp = dex.species.get(sid)
    items = ((sp.usage or {}).get("items") or {}) if sp else {}
    leftovers = float(items.get("leftovers") or 0.0)
    return max(0.35, 1.0 - W_ITEMS_OFF * leftovers)


def predicted_weights(dex: Dex, rules) -> dict[str, float]:
    """Species -> unnormalised weight under this ruleset."""
    bl = rules.banlist()
    banned_tiers, banned_species = set(bl["tiers"]), set(bl["species"])
    out: dict[str, float] = {}
    for sid, share in (dex.pools.get("speciesUsage") or {}).items():
        sp = dex.species.get(sid)
        if sp is None or sp.tier in banned_tiers or sid in banned_species:
            continue
        w = W_PRIOR * math.log1p(100.0 * float(share))
        w *= (0.25 + W_LEGAL_MOVES * _legal_move_frac(dex, sid, rules, bl))
        w *= (0.4 + W_CHART * _chart_factor(dex, sid))
        w *= _item_factor(dex, sid, rules)
        w *= (0.5 + W_FITNESS * _fitness(rules, sid))
        if w > 0:
            out[sid] = w
    return out


def predict_meta(dex: Dex, rules, limit: int = 12) -> dict[str, Any]:
    weights = predicted_weights(dex, rules)
    total = sum(weights.values()) or 1.0
    usage = dex.pools.get("speciesUsage") or {}
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])
    species = []
    for sid, w in ranked[:limit]:
        sp = dex.species[sid]
        species.append({
            "id": sid,
            "name": sp.name,
            "types": list(sp.types),
            "share": round(100.0 * w / total, 1),
            "usageShare": round(100.0 * float(usage.get(sid, 0.0)), 1),
        })
    notes = []
    if not rules["held_items"]:
        notes.append("Held items are off, so Leftovers-dependent walls are down-weighted.")
    if rules["sleep_moves_clause"]:
        notes.append("Sleep-inducing moves are banned; species that leaned on Spore / Sleep Powder lose share.")
    if getattr(dex, "chart", None) == "gen1":
        notes.append("Gen 1 chart: Dark/Steel-typed attackers are retyped or gone.")
    if rules["tier"] not in ("ou", "ubers"):
        notes.append(f"Tier {rules['tier']}: the Smogon OU usage table is only a prior.")
    fit = _FITNESS.get(_fit_key(rules)) or {}
    if fit:
        notes.append(f"Fitness from {int(sum(v[1] for v in fit.values()))} recorded species-games is mixed in.")
    return {
        "meta": HeuristicMeta.id,
        "metaName": HeuristicMeta.name,
        "summary": rules.summary() if hasattr(rules, "summary") else "",
        "species": species,
        "notes": notes,
        "poolSize": len(weights),
    }


def sample_team(dex: Dex, rules, rng) -> list[PokemonSet]:
    """Build a legal team by sampling the predicted metagame, then heuristic sets."""
    weights = predicted_weights(dex, rules)
    if not weights:
        return random_team(dex, rng=rng, rules=rules)
    size = int(rules["team_size"])
    # Weighted sample without replacement.
    pool = dict(weights)
    picked: list[str] = []
    while pool and len(picked) < size:
        tot = sum(pool.values())
        r = rng.random() * tot
        acc = 0.0
        chosen = next(iter(pool))
        for s, w in pool.items():
            acc += w
            if acc >= r:
                chosen = s
                break
        picked.append(chosen)
        del pool[chosen]
    team = []
    used_items: tuple[str, ...] = ()
    profile = meta_profile(dex, rules)
    for sid in picked:
        try:
            pset = heuristic_set(dex, sid, rules, rng, used_items, profile)
        except (KeyError, IndexError):
            continue
        if validate_set(dex, pset, rules):
            continue
        team.append(pset)
        if pset.item:
            used_items = used_items + (pset.item,)
    if len(team) < size:
        try:
            filler = random_team(dex, rng=rng, rules=rules)
        except (TeamValidationError, ValueError):
            filler = []
        seen = {p.species for p in team}
        for p in filler:
            if p.species in seen:
                continue
            team.append(p)
            seen.add(p.species)
            if len(team) >= size:
                break
    team = team[:size]
    if not team:
        return random_team(dex, rng=rng, rules=rules)
    try:
        validate_team(dex, team, rules)
    except TeamValidationError:
        return random_team(dex, rng=rng, rules=rules)
    return team


class HeuristicMeta:
    """Smogon prior reweighted by the rules in force (and optional battle fitness)."""

    id = "heuristic"
    name = "Heuristic metagame"
    kind = "meta"
    description = ("Predicts which species will be common under the selected rules, starting from "
                   "Smogon usage and reweighting for bans, items, the type chart, and recent results.")
    available = True

    def predict(self, dex: Dex, rules, limit: int = 12) -> dict[str, Any]:
        return predict_meta(dex, rules, limit)

    def sample(self, dex: Dex, rules, rng) -> list[PokemonSet]:
        return sample_team(dex, rules, rng)


class ModelMeta:
    """Placeholder for the fitted counterfactual usage model (J)."""

    id = "model"
    name = "Model metagame"
    kind = "meta"
    description = "Learned usage / replicator model for house rules. Not trained yet."
    available = False

    def predict(self, dex: Dex, rules, limit: int = 12) -> dict[str, Any]:
        raise NotImplementedError("no metagame model has been trained yet")
