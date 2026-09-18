"""Team legality (Smogon [Gen 3] OU, pool-restricted) and usage-based random teams."""

from __future__ import annotations

import random
import re

from .dex import STATS, Dex
from .state import PokemonSet


class TeamValidationError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def _to_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _banned_ids(dex: Dex) -> tuple[set[str], set[tuple[str, ...]]]:
    singles, combos = set(), set()
    for entry in dex.format_rules.get("banlist", []):
        if "+" in entry:
            combos.add(tuple(sorted(_to_id(x) for x in entry.split("+"))))
        else:
            singles.add(_to_id(entry))
    return singles, combos


def validate_set(dex: Dex, pset: PokemonSet) -> list[str]:
    problems: list[str] = []
    banned, combos = _banned_ids(dex)
    sp = dex.species.get(pset.species)
    if sp is None:
        return [f"{pset.species}: not in the species pool"]
    name = sp.name
    if sp.tier == "Uber":
        problems.append(f"{name}: Uber is banned in OU")
    if pset.ability not in sp.abilities:
        problems.append(f"{name}: illegal ability {pset.ability} (allowed: {', '.join(sp.abilities)})")
    if pset.ability in banned:
        problems.append(f"{name}: ability {pset.ability} is banned")
    if pset.item is not None:
        if pset.item not in dex.items:
            problems.append(f"{name}: item {pset.item} not in the item pool")
        if pset.item in banned:
            problems.append(f"{name}: item {pset.item} is banned")
    if not 1 <= len(pset.moves) <= 4:
        problems.append(f"{name}: must have 1-4 moves")
    if len(set(pset.moves)) != len(pset.moves):
        problems.append(f"{name}: duplicate moves")
    hp_variants = 0
    for m in pset.moves:
        if m not in dex.moves:
            problems.append(f"{name}: move {m} not in the move pool")
            continue
        if m in banned:
            problems.append(f"{name}: move {m} is banned")
        if not sp.can_sketch and m not in sp.learnset_pool:
            problems.append(f"{name}: cannot learn {m}")
        if dex.moves[m].base_id == "hiddenpower":
            hp_variants += 1
    if hp_variants > 1:
        problems.append(f"{name}: only one Hidden Power type per set")
    move_ids = set(pset.moves)
    for combo in combos:
        if all(c in move_ids for c in combo):
            problems.append(f"{name}: banned combination {' + '.join(combo)}")
    if pset.nature not in dex.natures:
        problems.append(f"{name}: unknown nature {pset.nature}")
    if not 1 <= pset.level <= 100:
        problems.append(f"{name}: level must be 1-100")
    total_ev = 0
    for s in STATS:
        ev, iv = pset.evs.get(s, 0), pset.ivs.get(s, 31)
        if not 0 <= ev <= 255:
            problems.append(f"{name}: {s} EV out of range")
        if not 0 <= iv <= 31:
            problems.append(f"{name}: {s} IV out of range")
        total_ev += ev
    if total_ev > 510:
        problems.append(f"{name}: EV total {total_ev} > 510")
    return problems


def validate_team(dex: Dex, team: list[PokemonSet]) -> None:
    """Raise :class:`TeamValidationError` if the team is not legal for the pool / format."""
    problems: list[str] = []
    if not 1 <= len(team) <= 6:
        problems.append("team must have 1-6 Pokemon")
    species = [p.species for p in team]
    if len(set(species)) != len(species):
        problems.append("Species Clause: duplicate species")
    for pset in team:
        problems += validate_set(dex, pset)
    if problems:
        raise TeamValidationError(problems)


# --------------------------------------------------------------------------- random teams
def _weighted_sample(rng: random.Random, weights: dict[str, float], k: int, exclude=()) -> list[str]:
    pool = {key: w for key, w in weights.items() if key not in exclude and w > 0}
    picked: list[str] = []
    while pool and len(picked) < k:
        keys = list(pool)
        total = sum(pool.values())
        r = rng.random() * total
        acc = 0.0
        for key in keys:
            acc += pool[key]
            if acc >= r:
                picked.append(key)
                del pool[key]
                break
    return picked


def random_set(dex: Dex, species_id: str, rng: random.Random | None = None) -> PokemonSet:
    """Sample a legal set for *species_id* from its gen3ou usage statistics."""
    rng = rng or random.Random()
    sp = dex.species[species_id]
    usage = sp.usage or {}
    banned, combos = _banned_ids(dex)

    abilities = {a: w for a, w in usage.get("abilities", {}).items() if a in sp.abilities and a not in banned}
    ability = _weighted_sample(rng, abilities, 1)[0] if abilities else next(a for a in sp.abilities if a not in banned)

    items = {i: w for i, w in usage.get("items", {}).items() if i in dex.items and i not in banned}
    item = _weighted_sample(rng, items, 1)[0] if items else ("leftovers" if "leftovers" in dex.items else None)

    legal_moves = set(dex.moves) if sp.can_sketch else sp.learnset_pool
    move_weights = {m: w for m, w in usage.get("moves", {}).items() if m in legal_moves and m not in banned}
    moves: list[str] = []
    exclude: set[str] = set()
    while len(moves) < 4:
        pick = _weighted_sample(rng, move_weights, 1, exclude=exclude | set(moves))
        if not pick:
            break
        m = pick[0]
        if dex.moves[m].base_id == "hiddenpower" and any(dex.moves[x].base_id == "hiddenpower" for x in moves):
            exclude.add(m)
            continue
        if any(all(c in moves + [m] for c in combo) for combo in combos):
            exclude.add(m)
            continue
        moves.append(m)
    if not moves:  # no usage data: fall back to the first legal moves
        moves = sorted(legal_moves)[:4]

    spreads = usage.get("spreads") or []
    if spreads:
        weights = {str(i): s["share"] for i, s in enumerate(spreads)}
        spread = spreads[int(_weighted_sample(rng, weights, 1)[0])]
        nature, evs = spread["nature"].lower(), dict(spread["evs"])
    else:
        nature = "hardy"
        atk_stat = "atk" if sp.base_stats["atk"] >= sp.base_stats["spa"] else "spa"
        evs = {s: 0 for s in STATS}
        evs.update({"hp": 252, atk_stat: 252, "spe": 4})

    gender = None
    if sp.gender_ratio:
        gender = "M" if rng.random() < sp.gender_ratio.get("M", 0.5) else "F"
    return PokemonSet(species=species_id, moves=moves, ability=ability, item=item, nature=nature, evs=evs, gender=gender)


def random_team(dex: Dex, n: int = 6, rng: random.Random | None = None, seed: int | None = None) -> list[PokemonSet]:
    """Sample *n* distinct species by usage and build a set for each."""
    rng = rng or random.Random(seed)
    weights = {s: w for s, w in dex.pools["speciesUsage"].items() if s in dex.species and dex.species[s].tier != "Uber"}
    species = _weighted_sample(rng, weights, n)
    team = [random_set(dex, s, rng) for s in species]
    validate_team(dex, team)
    return team
