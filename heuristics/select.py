"""Heuristic team selection: the algorithmic baseline for the team / set model (B).

Protocol (mirrors the bot protocol in ``bots.py``): a selector exposes
``build(dex, rules, rng) -> list[PokemonSet]`` and is registered in
``web/models.py`` so the team builder can offer it.

Everything is read from public data only: the pool that ``rules`` selects
(``Dex.load(rules.gen, rules.chart)``), the Smogon usage statistics shipped with
that pool, and the type chart in force. Nothing here looks at the opponent.

Rule adaptation, all driven by the ``Rules`` object:
    * pool and type chart      -- the Dex passed in already reflects them, so
                                  coverage is computed on the chart in force
                                  (no Dark/Steel under the gen 1 chart)
    * tier / custom ban lists  -- banned species, moves, abilities and items are
                                  never proposed
    * ``team_size``            -- how many Pokemon to build
    * ``held_items``           -- off: every set is item-less
    * ``abilities``            -- off: a legal ability is still recorded (the
                                  engine ignores it) but ability bans do not apply
    * ``item_clause``          -- no two members share a held item
    * clause bans              -- Sleep / OHKO / Evasion Moves clauses and the
                                  Baton Pass clauses filter the move pool
    * ``stat_formula``         -- EVs and natures are ignored under DV rules, so
                                  spreads are only optimised for the gen 3 formula
"""

from __future__ import annotations

import math
import random

import importlib.util
import os
from pathlib import Path

from engine.dex import STATS, Dex
from engine.state import PokemonSet
from engine.team import (TeamValidationError, _completes_combo, illegal_learnset_combos, legal_spread, random_team,
                         validate_set, validate_team)

# Team-level weights. Usage is down-weighted automatically on tiny / custom
# pools where Smogon stats are a poor match for the rules in force.
W_USAGE = 26.0       # how strong the metagame thinks this species is
W_COVERAGE = 24.0       # share of the metagame we can hit super effectively
W_RESIST = 22.0       # share of the metagame's attacks something on the team resists
W_WEAK = 16.0       # penalty for stacking weaknesses to one common attacking type
W_ROLE = 9.0       # physical / special / wall / speed diversity
W_SPEED = 5.0       # having something fast and something bulky
W_JITTER = 2.0          # random tiebreak so two clicks do not give the same team
CANDIDATES_PER_SLOT = 22
BULK_THRESHOLD = 280    # base hp+def+spd that counts as "bulky"
FAST_THRESHOLD = 95     # base Speed that counts as "fast"

_META_CACHE: dict[tuple, "MetaProfile"] = {}


class MetaProfile:
    """What the metagame attacks with and what it looks like defensively.

    Both are usage-weighted over the pool that is legal under the current rules,
    so the same code produces a gen 1 profile and a gen 3 OU profile.
    """

    def __init__(self, dex: Dex, threats: dict[str, float], targets: list[tuple[str, float, tuple[str, ...]]]):
        self.dex = dex
        self.threats = threats                  # attacking type -> share of the metagame using it
        self.targets = targets                  # (species, weight, types) of likely opponents
        self.total_target = sum(w for _, w, _ in targets) or 1.0
        self.total_threat = sum(threats.values()) or 1.0
        self.coverage: dict[str, float] = {}    # attacking type -> share of targets it hits for extra damage
        for t in dex.type_names:
            hit = 0.0
            for _, w, types in targets:
                if dex.type_immune(t, types):
                    continue
                if dex.effectiveness(t, types) > 0:
                    hit += w
            self.coverage[t] = hit / self.total_target


def meta_profile(dex: Dex, rules) -> MetaProfile:
    bl = rules.banlist()
    key = (dex.gen, dex.chart, tuple(sorted(bl["tiers"])), tuple(bl["species"]), tuple(bl["moves"]))
    cached = _META_CACHE.get(key)
    if cached is not None:
        return cached
    banned_moves = set(bl["moves"])
    threats: dict[str, float] = {t: 0.0 for t in dex.type_names}
    targets: list[tuple[str, float, tuple[str, ...]]] = []
    for sid, weight in dex.pools["speciesUsage"].items():
        sp = dex.species.get(sid)
        if sp is None or sp.tier in bl["tiers"] or sid in bl["species"]:
            continue
        targets.append((sid, float(weight), tuple(sp.types)))
        for mid, share in ((sp.usage or {}).get("moves") or {}).items():
            mv = dex.moves.get(mid)
            if mv is None or mid in banned_moves or not _is_damaging(mv):
                continue
            if mv.type in threats:
                threats[mv.type] += float(weight) * float(share)
    profile = MetaProfile(dex, threats, targets)
    _META_CACHE[key] = profile
    return profile


# --------------------------------------------------------------------------- sets
def _is_damaging(mv) -> bool:
    return mv.category != "Status" and (mv.base_power > 0 or bool(mv.damage))


def _legal_moves(dex: Dex, sp, rules, bl: dict) -> list[str]:
    """Every move this species may legally carry under the rules in force."""
    pool = set(dex.moves) if sp.can_sketch else sp.learnset_pool
    banned = set(bl["moves"])
    out = []
    for mid in pool:
        mv = dex.moves.get(mid)
        if mv is None or mid in banned:
            continue
        if rules["sleep_moves_clause"] and mv.status == "slp":
            continue
        if rules["ohko_clause"] and mv.ohko:
            continue
        if rules["evasion_moves_clause"] and mv.target == "self" and (mv.boosts or {}).get("evasion", 0) > 0:
            continue
        out.append(mid)
    return sorted(out)


def _move_value(dex: Dex, mid: str, sp, usage: dict, profile: MetaProfile, chosen: list[str]) -> float:
    """Usage prior plus the coverage this move adds to the set."""
    mv = dex.moves[mid]
    share = float(usage.get(mid, 0.0))
    value = 100.0 * share
    if not _is_damaging(mv):
        return value
    have = {dex.moves[m].type for m in chosen if _is_damaging(dex.moves[m])}
    new_cover = profile.coverage.get(mv.type, 0.0)
    for t in have:                                    # only credit what we cannot already hit
        new_cover -= min(new_cover, profile.coverage.get(t, 0.0) * 0.75)
    stab = 1.25 if mv.type in sp.types else 1.0
    power = min(1.0, (mv.base_power or 60) / 110.0)
    return value + 70.0 * new_cover * stab + 14.0 * power * stab


def heuristic_set(dex: Dex, species_id: str, rules=None, rng: random.Random | None = None,
                  used_items: tuple[str, ...] = (), profile: MetaProfile | None = None) -> PokemonSet:
    """Build one set: most-used ability / item / spread, moves chosen for coverage."""
    from engine.rules import Rules
    rules = rules if rules is not None else Rules()
    rng = rng or random.Random()
    profile = profile if profile is not None else meta_profile(dex, rules)
    sp = dex.species[species_id]
    usage = sp.usage or {}
    bl = rules.banlist()
    banned_abilities = set(bl["abilities"]) if rules["abilities"] else set()

    ability = ""
    if sp.abilities:
        ranked = sorted(((a, w) for a, w in (usage.get("abilities") or {}).items()
                         if a in sp.abilities and a not in banned_abilities),
                        key=lambda kv: -kv[1])
        ability = ranked[0][0] if ranked else next((a for a in sp.abilities if a not in banned_abilities), sp.abilities[0])

    item = None
    if rules["held_items"] and dex.items:
        # Item Clause: strictly unique. Otherwise allow an item twice before
        # looking further down the usage list, but only swap to an alternative
        # this species actually runs -- a third Leftovers beats a silly item.
        limit = 1 if rules["item_clause"] else 2
        counts: dict[str, int] = {}
        for i in used_items:
            counts[i] = counts.get(i, 0) + 1
        ranked_i = sorted(((i, float(w)) for i, w in (usage.get("items") or {}).items()
                           if i in dex.items and i not in set(bl["items"])), key=lambda kv: -kv[1])
        free = [(i, w) for i, w in ranked_i if counts.get(i, 0) < limit]
        if ranked_i and free and (counts.get(ranked_i[0][0], 0) < limit or free[0][1] >= 0.25 * ranked_i[0][1]):
            item = free[0][0]
        elif ranked_i and not rules["item_clause"]:
            item = ranked_i[0][0]
        elif free:
            item = free[0][0]
        else:
            excluded = set(bl["items"]) | {i for i, n in counts.items() if n >= limit}
            item = next((i for i in ("leftovers", *sorted(dex.items)) if i in dex.items and i not in excluded), None)

    legal = _legal_moves(dex, sp, rules, bl)
    move_usage = {m: w for m, w in (usage.get("moves") or {}).items() if m in legal}
    combos = [tuple(c) for c in bl["combos"]]
    learn_combos = illegal_learnset_combos(dex, species_id)
    chosen: list[str] = []

    def acceptable(mid: str) -> bool:
        mv = dex.moves[mid]
        if mid in chosen:
            return False
        if mv.base_id == "hiddenpower" and any(dex.moves[m].base_id == "hiddenpower" for m in chosen):
            return False
        if any(all(c in chosen + [mid, species_id] for c in combo) for combo in combos):
            return False
        if _completes_combo(chosen + [mid], learn_combos):
            return False
        if "batonpass" in chosen + [mid] and (rules["speed_pass_clause"] or rules["baton_pass_stat_clause"]):
            from engine.team import _boosting_moves, _speed_boosting
            trial = PokemonSet(species=species_id, moves=chosen + [mid], ability=ability, item=item)
            if rules["baton_pass_stat_clause"] and _boosting_moves(dex, trial):
                return False
            if rules["speed_pass_clause"] and _speed_boosting(dex, trial):
                return False
        return True

    # Lead with the best STAB attack so every set can threaten damage.
    stabs = [m for m in legal if _is_damaging(dex.moves[m]) and dex.moves[m].type in sp.types and acceptable(m)]
    attacks = [m for m in legal if _is_damaging(dex.moves[m]) and acceptable(m)]
    first_pool = stabs or attacks
    if first_pool:
        chosen.append(max(first_pool, key=lambda m: (move_usage.get(m, 0.0) * 2.0 + (dex.moves[m].base_power or 0) / 150.0)))
    while len(chosen) < 4:
        cands = [m for m in legal if acceptable(m)]
        if not cands:
            break
        chosen.append(max(cands, key=lambda m: _move_value(dex, m, sp, move_usage, profile, chosen)))
    if not chosen:
        chosen = legal[:4] or sorted(sp.learnset_pool)[:4]

    spreads = usage.get("spreads") or []
    if spreads:
        best = max(spreads, key=lambda s: s.get("share", 0))
        nature, evs = legal_spread(sp, rules, str(best["nature"]).lower(), dict(best["evs"]))
    else:
        atk_stat = "atk" if sp.base_stats["atk"] >= sp.base_stats["spa"] else "spa"
        nature = "hardy"
        evs = {s: 0 for s in STATS}
        evs.update({"hp": 252, atk_stat: 252, "spe": 4})
    if nature not in dex.natures:
        nature = "hardy"
    gender = None
    if sp.gender_ratio:
        gender = "M" if rng.random() < sp.gender_ratio.get("M", 0.5) else "F"
    return PokemonSet(species=species_id, moves=chosen, ability=ability, item=item,
                      nature=nature, evs=evs, gender=gender)


# --------------------------------------------------------------------------- teams
def _usage_weight(rules, profile: MetaProfile) -> float:
    """Smogon usage is calibrated to standard tiers; shrink it on odd pools."""
    n = len(profile.targets)
    w = W_USAGE
    if n < 10:
        w *= 0.35
    elif n < 25:
        w *= 0.65
    mech = getattr(rules, "generation_mechanics", None) if rules is not None else None
    if mech == "custom":
        w *= 0.7
    return w


def team_score(dex: Dex, team: list[PokemonSet], profile: MetaProfile, rules=None) -> float:
    """Coverage + resistances + role spread + usage, all usage-weighted."""
    if not team:
        return 0.0
    covered = 0.0
    for sid, w, types in profile.targets:
        for pset in team:
            if any(_is_damaging(dex.moves[m]) and not dex.type_immune(dex.moves[m].type, types)
                   and dex.effectiveness(dex.moves[m].type, types) > 0 for m in pset.moves if m in dex.moves):
                covered += w
                break
    coverage = covered / profile.total_target

    resisted = 0.0
    weak_pen = 0.0
    for t, w in profile.threats.items():
        if w <= 0:
            continue
        resists = weaks = 0
        for pset in team:
            types = dex.species[pset.species].types
            if dex.type_immune(t, types) or dex.effectiveness(t, types) < 0:
                resists += 1
            elif dex.effectiveness(t, types) > 0:
                weaks += 1
        if resists:
            resisted += w
        if weaks > 1:
            weak_pen += w * (weaks - 1)
    resist = resisted / profile.total_threat
    weakness = weak_pen / profile.total_threat

    usage = sum(math.log1p(100.0 * float(dex.pools["speciesUsage"].get(p.species, 0.001))) for p in team) / (6.0 * math.log1p(100.0))
    roles = {_role(dex, p) for p in team}
    fast = any(dex.species[p.species].base_stats["spe"] >= FAST_THRESHOLD for p in team)
    bulky = any(sum(dex.species[p.species].base_stats[s] for s in ("hp", "def", "spd")) >= BULK_THRESHOLD for p in team)
    return (W_COVERAGE * coverage + W_RESIST * resist - W_WEAK * weakness
            + _usage_weight(rules, profile) * usage + W_ROLE * (len(roles) / 4.0)
            + W_SPEED * (0.5 * fast + 0.5 * bulky))


def _role(dex: Dex, pset: PokemonSet) -> str:
    b = dex.species[pset.species].base_stats
    bulk = b["hp"] + b["def"] + b["spd"]
    if bulk >= BULK_THRESHOLD and max(b["atk"], b["spa"]) < 100:
        return "wall"
    if b["spe"] >= 110:
        return "fast"
    return "physical" if b["atk"] >= b["spa"] else "special"


def build_team(dex: Dex, rules=None, rng: random.Random | None = None, seed: int | None = None) -> list[PokemonSet]:
    """Greedy forward selection: add the species that improves the team most.

    Candidates are usage-weighted samples of the legal pool, so two calls give
    different (but sensible) teams. Falls back to ``random_team`` if the greedy
    team cannot be made legal, so this never returns an invalid team.
    """
    from engine.rules import Rules
    rules = rules if rules is not None else Rules()
    rng = rng or random.Random(seed)
    profile = meta_profile(dex, rules)
    size = int(rules["team_size"])
    weights = {sid: w for sid, w, _ in profile.targets}
    team: list[PokemonSet] = []
    chosen_species: set[str] = set()
    for _ in range(size):
        pool = [s for s in weights if s not in chosen_species]
        if not pool:
            break
        cands = _weighted_sample(rng, {s: weights[s] for s in pool}, CANDIDATES_PER_SLOT)
        best, best_score, best_set = None, None, None
        for sid in cands:
            used_items = tuple(p.item for p in team if p.item)
            try:
                pset = heuristic_set(dex, sid, rules, rng, used_items, profile)
            except (KeyError, IndexError):
                continue
            if validate_set(dex, pset, rules):
                continue
            score = team_score(dex, team + [pset], profile, rules) + rng.random() * W_JITTER
            if best_score is None or score > best_score:
                best, best_score, best_set = sid, score, pset
        if best is None:
            break
        chosen_species.add(best)
        team.append(best_set)
    if not team:
        return random_team(dex, rng=rng, rules=rules)
    try:
        validate_team(dex, team, rules)
    except TeamValidationError:
        for p in team:                                 # last resort: the team clauses only ever trip on Baton Pass
            p.moves = [m for m in p.moves if m != "batonpass"] or p.moves
        try:
            validate_team(dex, team, rules)
        except TeamValidationError:
            return random_team(dex, rng=rng, rules=rules)
    return team


def _weighted_sample(rng: random.Random, weights: dict[str, float], k: int) -> list[str]:
    pool = {s: w for s, w in weights.items() if w > 0}
    out: list[str] = []
    while pool and len(out) < k:
        total = sum(pool.values())
        r = rng.random() * total
        acc = 0.0
        for s, w in pool.items():
            acc += w
            if acc >= r:
                out.append(s)
                del pool[s]
                break
    return out


# --------------------------------------------------------------------------- selectors
class RandomSelector:
    """Usage-weighted random sampling: the simplest baseline."""

    id = "random"
    name = "Random"
    description = "Samples species and sets straight from the usage statistics of the selected pool."
    available = True

    def build(self, dex: Dex, rules=None, rng: random.Random | None = None) -> list[PokemonSet]:
        return random_team(dex, rng=rng or random.Random(), rules=rules)


class HeuristicSelector:
    """Greedy coverage / resistance / role builder."""

    id = "heuristic"
    name = "Heuristic"
    description = "Greedy builder: type coverage, shared weaknesses, roles and usage, all under the selected rules."
    available = True

    def build(self, dex: Dex, rules=None, rng: random.Random | None = None) -> list[PokemonSet]:
        return build_team(dex, rules=rules, rng=rng or random.Random())


class _Available:
    """Class-level ``available`` that is re-checked on every access (a checkpoint may appear while running)."""

    def __get__(self, obj, owner):
        return owner.is_available()


class ModelSelector:
    """The learned team model (B): battle_bot/team_net.py predicts how often a team beats random teams under the
    selected rules; battle_bot/team_select.py scores 128 legal candidates from the usage generator, refines the best
    swap by swap, and picks the lead."""

    id = "model"
    name = "Model"
    description = ("A neural network trained on 200,000 games predicts how often a team beats random teams under the "
                   "selected rules; the best of 128 legal candidates is refined one swap at a time. With Greedy piloting "
                   "both sides its teams won 78.9% against random teams, 11 points more than the Heuristic builder's, "
                   "and 60% of games against Heuristic teams directly.")
    available = _Available()

    @staticmethod
    def checkpoint_path() -> Path:
        env = os.environ.get("RARECANDY_TEAM")
        return Path(env) if env else Path(__file__).resolve().parents[1] / "checkpoints" / "team_v1.pt"

    @classmethod
    def is_available(cls) -> bool:
        return importlib.util.find_spec("torch") is not None and cls.checkpoint_path().exists()

    def build(self, dex: Dex, rules=None, rng: random.Random | None = None) -> list[PokemonSet]:
        if not self.is_available():
            raise ValueError("the team model needs PyTorch and checkpoints/team_v1.pt")
        from battle_bot.team_select import load_net, select_team
        from engine.rules import Rules
        rules = rules if rules is not None else Rules()
        try:
            team, _ = select_team(dex, rules, load_net(str(self.checkpoint_path())), rng or random.Random())
        except Exception as e:                                # surfaced by the server as an error, never a silent swap
            raise ValueError(f"the team model failed ({type(e).__name__}: {e})") from e
        return team