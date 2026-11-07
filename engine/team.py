"""Team legality (Smogon [Gen 3] OU, pool-restricted) and usage-based random teams."""

from __future__ import annotations

import functools
import json
import os
import random

from .dex import DATA_DIR, STATS, Dex
from .state import PokemonSet

SHOWDOWN_LEARNSETS_ENV = "RARECANDY_SHOWDOWN_LEARNSETS"


def showdown_learnsets() -> bool:
    """Whether sets must also pass Showdown's learnset check (egg-move chains, event-only moves, incompatible pairs).

    On by default, so every set this engine validates or draws is one Showdown accepts. RARECANDY_SHOWDOWN_LEARNSETS=0
    restores the legacy draw; only the engine golden test uses it (it pins engine behaviour, not team draws)."""
    return os.environ.get(SHOWDOWN_LEARNSETS_ENV, "1") != "0"


@functools.lru_cache(maxsize=None)
def _learnset_combos(gen: int) -> dict[str, tuple[tuple[str, ...], ...]]:
    path = DATA_DIR / f"gen{gen}" / "illegal_move_combos.json"          # scripts/build_learnset_combos.py
    if not path.exists():
        return {}
    combos = json.loads(path.read_text(encoding="utf-8"))["combos"]
    return {sid: tuple(tuple(c) for c in cs) for sid, cs in combos.items()}


def illegal_learnset_combos(dex: Dex, species_id: str) -> tuple[tuple[str, ...], ...]:
    """Move combinations Showdown rejects for *species_id* (empty unless :func:`showdown_learnsets`)."""
    if not showdown_learnsets():
        return ()
    return _learnset_combos(dex.gen).get(species_id, ())


def _completes_combo(moves, combos) -> bool:
    return any(all(m in moves for m in combo) for combo in combos)


class TeamValidationError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


SPEED_BOOST_ITEMS = {"salacberry"}
BOOST_ITEMS = {"salacberry", "liechiberry", "petayaberry"}
SLEEP_MOVES_STATUS = "slp"


def _boosting_moves(dex: Dex, pset: PokemonSet) -> list[str]:
    """Moves on the set that can raise the user's own stats (for the Baton Pass clauses)."""
    out = []
    for m in pset.moves:
        mv = dex.moves.get(m)
        if mv is None:
            continue
        self_boost = mv.target == "self" and mv.boosts and any(v > 0 for v in mv.boosts.values())
        self_eff = mv.self_effect and mv.self_effect.get("boosts") and any(v > 0 for v in mv.self_effect["boosts"].values())
        sec = any("self" in s and s["self"].get("boosts") and any(v > 0 for v in s["self"]["boosts"].values())
                  for s in (mv.secondaries or ([mv.secondary] if mv.secondary else [])))
        if self_boost or self_eff or sec or m == "curse":
            out.append(m)
    return out


def _speed_boosting(dex: Dex, pset: PokemonSet) -> bool:
    for m in _boosting_moves(dex, pset):
        mv = dex.moves[m]
        if (mv.boosts or {}).get("spe", 0) > 0:
            return True
        for s in (mv.secondaries or ([mv.secondary] if mv.secondary else [])):
            if "self" in s and s["self"].get("boosts", {}).get("spe", 0) > 0:
                return True
    return pset.item in SPEED_BOOST_ITEMS


def lowers_accuracy_surely(mv) -> bool:
    """Showdown accuracytrapclause: a move whose own effect, or a 100% secondary, lowers accuracy."""
    if (mv.boosts or {}).get("accuracy", 0) < 0:
        return True
    return any(s.get("chance") == 100 and (s.get("boosts") or {}).get("accuracy", 0) < 0
               for s in (mv.secondaries or ([mv.secondary] if mv.secondary else [])))


def accuracy_trap_violation(dex: Dex, moves, ability: str | None) -> bool:
    from .rules import ACCURACY_TRAP_TRAPPERS
    if not any(m in dex.moves and lowers_accuracy_surely(dex.moves[m]) for m in moves):
        return False
    return (ability or "") in ACCURACY_TRAP_TRAPPERS or any(m in ACCURACY_TRAP_TRAPPERS for m in moves)


def _combo_ids(pset: PokemonSet, moves=None) -> set[str]:
    """Everything a banned combination may name: moves, species, item and ability (e.g. Wobbuffet + Leftovers)."""
    ids = set(pset.moves if moves is None else moves) | {pset.species}
    if pset.item:
        ids.add(pset.item)
    if pset.ability:
        ids.add(pset.ability)
    return ids


def validate_set(dex: Dex, pset: PokemonSet, rules=None) -> list[str]:
    from .rules import Rules
    rules = rules if rules is not None else Rules()
    problems: list[str] = []
    bl = rules.banlist()
    sp = dex.species.get(pset.species)
    if sp is None:
        return [f"{pset.species}: not in the species pool"]
    name = sp.name
    if sp.tier in bl["tiers"]:
        problems.append(f"{name}: {sp.tier} is banned in this tier")
    if pset.species in bl["species"]:
        problems.append(f"{name}: species is banned")
    if sp.abilities:
        if pset.ability not in sp.abilities:
            problems.append(f"{name}: illegal ability {pset.ability or '(none)'} (allowed: {', '.join(sp.abilities)})")
    elif pset.ability:
        problems.append(f"{name}: abilities do not exist in this generation")
    if rules["abilities"] and pset.ability in bl["abilities"]:
        problems.append(f"{name}: ability {pset.ability} is banned")
    if pset.item is not None and rules["held_items"]:
        if pset.item not in dex.items:
            problems.append(f"{name}: item {pset.item} not in the item pool")
        if pset.item in bl["items"]:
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
        mv = dex.moves[m]
        if m in bl["moves"]:
            problems.append(f"{name}: move {m} is banned")
        if not sp.can_sketch and m not in sp.learnset_pool:
            problems.append(f"{name}: cannot learn {m}")
        if mv.base_id == "hiddenpower":
            hp_variants += 1
        if rules["sleep_moves_clause"] and mv.status == SLEEP_MOVES_STATUS:
            problems.append(f"{name}: Sleep Moves Clause bans {mv.name}")
        if rules["ohko_clause"] and mv.ohko:
            problems.append(f"{name}: OHKO Clause bans {mv.name}")
        if rules["evasion_moves_clause"] and mv.target == "self" and (mv.boosts or {}).get("evasion", 0) > 0:
            problems.append(f"{name}: Evasion Moves Clause bans {mv.name}")
    if hp_variants > 1:
        problems.append(f"{name}: only one Hidden Power type per set")
    ids = _combo_ids(pset)
    for combo in bl["combos"]:
        if all(c in ids for c in combo):
            problems.append(f"{name}: banned combination {' + '.join(combo)}")
    for combo in illegal_learnset_combos(dex, pset.species):
        if all(m in pset.moves for m in combo):
            problems.append(f"{name}: cannot learn {' + '.join(combo)} together (Showdown learnset check)")
    if rules["accuracy_trap_clause"] and accuracy_trap_violation(dex, pset.moves, pset.ability if rules["abilities"] else ""):
        problems.append(f"{name}: Accuracy Trap Clause bans a trapping move/ability together with a move that always lowers accuracy")
    if "batonpass" in pset.moves and rules["baton_pass_stat_clause"] and (_boosting_moves(dex, pset) or pset.item in BOOST_ITEMS):
        problems.append(f"{name}: Baton Pass Stat Clause: a Baton Passer may not boost its stats")
    if "batonpass" in pset.moves and rules["speed_pass_clause"] and _speed_boosting(dex, pset):
        problems.append(f"{name}: Speed Pass Clause: a Baton Passer may not boost its Speed")
    if pset.nature not in dex.natures:
        problems.append(f"{name}: unknown nature {pset.nature}")
    if rules["stat_formula"] == "iv_ev_nature":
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


def validate_team(dex: Dex, team: list[PokemonSet], rules=None) -> None:
    """Raise :class:`TeamValidationError` if the team is not legal for the pool / rules."""
    from .rules import Rules
    rules = rules if rules is not None else Rules()
    problems: list[str] = []
    if not 1 <= len(team) <= rules["team_size"]:
        problems.append(f"team must have 1-{rules['team_size']} Pokemon")
    species = [p.species for p in team]
    if rules["species_clause"] and len(set(species)) != len(species):
        problems.append("Species Clause: duplicate species")
    if rules["item_clause"] and rules["held_items"]:
        items = [p.item for p in team if p.item]
        if len(set(items)) != len(items):
            problems.append("Item Clause: duplicate held items")
    passers = [p for p in team if "batonpass" in p.moves]
    if rules["one_baton_pass_clause"] and len(passers) > 1:
        problems.append("One Baton Pass Clause: only one Pokemon may have Baton Pass")
    if rules["one_boost_passer_clause"]:
        boosting_passers = [p for p in passers if _boosting_moves(dex, p) or p.item in BOOST_ITEMS]
        if len(boosting_passers) > 1:
            problems.append("One Boost Passer Clause: only one Baton Passer may be able to boost its stats")
        for p in boosting_passers:
            ways = len(_boosting_moves(dex, p)) + (1 if p.item in BOOST_ITEMS else 0)
            if ways > 1:
                problems.append(f"One Boost Passer Clause: {dex.species[p.species].name} has more than one way to boost stats")
    for pset in team:
        problems += validate_set(dex, pset, rules)
        if pset.species in dex.species:
            # Showdown normalisation (on a copy): a typed Hidden Power whose custom IVs give another type is illegal
            from .hidden_power import normalize_set
            from .state import PokemonSet as _PS
            name = dex.species[pset.species].name
            problems += [f"{name}: {msg}" for msg in normalize_set(_PS.from_dict(pset.to_dict()), dex, rules)]
    if problems:
        raise TeamValidationError(problems)


def legal_spread(sp, rules, nature: str, evs: dict[str, int]) -> tuple[str, dict[str, int]]:
    """Fit a usage spread to the stat formula in force.

    Gen 1-2 usage data reports "stat experience maxed" as 252 in every stat
    (1512 total). That is meaningful under the DV formula, which ignores EVs, but
    it breaks the gen 3 cap of 510 -- which happens as soon as a gen 1-2 pool is
    combined with the IV/EV/nature formula. Fall back to a standard spread there.
    """
    if rules["stat_formula"] != "iv_ev_nature" or sum(evs.values()) <= 510:
        return nature, evs
    atk_stat = "atk" if sp.base_stats["atk"] >= sp.base_stats["spa"] else "spa"
    out = {s: 0 for s in STATS}
    out.update({"hp": 252, atk_stat: 252, "spe": 4})
    return nature, out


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


def random_set(dex: Dex, species_id: str, rng: random.Random | None = None, rules=None,
               avoid_items=()) -> PokemonSet:
    """Sample a legal set for *species_id* from its usage statistics.

    *avoid_items* are items already taken by teammates (Item Clause)."""
    from .rules import Rules
    rules = rules if rules is not None else Rules()
    rng = rng or random.Random()
    sp = dex.species[species_id]
    usage = sp.usage or {}
    bl = rules.banlist()
    banned = set(bl["abilities"]) | set(bl["items"]) | set(bl["moves"])
    combos = [tuple(c) for c in bl["combos"]]

    abilities = {a: w for a, w in usage.get("abilities", {}).items() if a in sp.abilities and a not in banned}
    if not sp.abilities:
        ability = ""
    else:
        ability = _weighted_sample(rng, abilities, 1)[0] if abilities else next((a for a in sp.abilities if a not in banned), sp.abilities[0])

    taken = set(avoid_items)
    items = {i: w for i, w in usage.get("items", {}).items() if i in dex.items and i not in banned and i not in taken}
    if not dex.items or not rules["held_items"]:
        item = None
    else:
        fallback = next((i for i in ("leftovers", *sorted(dex.items)) if i in dex.items and i not in banned and i not in taken), None)
        item = _weighted_sample(rng, items, 1)[0] if items else fallback

    legal_moves = set(dex.moves) if sp.can_sketch else sp.learnset_pool
    move_weights = {m: w for m, w in usage.get("moves", {}).items() if m in legal_moves and m not in banned
                    and not (rules["sleep_moves_clause"] and dex.moves[m].status == SLEEP_MOVES_STATUS)}
    learn_combos = illegal_learnset_combos(dex, species_id)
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
        trial_ids = set(moves + [m, species_id]) | ({item} if item else set()) | ({ability} if ability else set())
        if any(all(c in trial_ids for c in combo) for combo in combos) or _completes_combo(moves + [m], learn_combos):
            exclude.add(m)
            continue
        if rules["accuracy_trap_clause"] and accuracy_trap_violation(dex, moves + [m], ability if rules["abilities"] else ""):
            exclude.add(m)
            continue
        if "batonpass" in moves + [m] and (rules["speed_pass_clause"] or rules["baton_pass_stat_clause"]):
            trial = PokemonSet(species=species_id, moves=moves + [m], ability=ability, item=item)
            if (rules["baton_pass_stat_clause"] and _boosting_moves(dex, trial)) or (rules["speed_pass_clause"] and _speed_boosting(dex, trial)):
                exclude.add(m)
                continue
        moves.append(m)
    if not moves:  # no usage data: fall back to the first legal moves
        moves = sorted(legal_moves)[:4]

    # Real sets carry at least one attack. Independent usage sampling can
    # produce e.g. Toxic / Substitute / Roar / Protect; swap the least-used
    # move for the species' most-used damaging move when that happens.
    def _damaging(mid: str) -> bool:
        mv = dex.moves[mid]
        return mv.category != "Status" and (mv.base_power > 0 or bool(mv.damage))

    if moves and not any(_damaging(m) for m in moves):
        cands = [m for m in sorted(move_weights, key=move_weights.get, reverse=True) if _damaging(m) and m not in moves]
        if not cands:
            cands = sorted(m for m in legal_moves if m not in banned and _damaging(m))
        if cands:
            drop = min(moves, key=lambda m: move_weights.get(m, 0.0))
            rest = [m for m in moves if m != drop]
            cands = [c for c in cands if not _completes_combo(rest + [c], learn_combos)] or cands
            moves[moves.index(drop)] = cands[0]

    spreads = usage.get("spreads") or []
    if spreads:
        weights = {str(i): s["share"] for i, s in enumerate(spreads)}
        spread = spreads[int(_weighted_sample(rng, weights, 1)[0])]
        nature, evs = legal_spread(sp, rules, spread["nature"].lower(), dict(spread["evs"]))
    else:
        nature = "hardy"
        atk_stat = "atk" if sp.base_stats["atk"] >= sp.base_stats["spa"] else "spa"
        evs = {s: 0 for s in STATS}
        evs.update({"hp": 252, atk_stat: 252, "spe": 4})

    gender = None
    if sp.gender_ratio:
        gender = "M" if rng.random() < sp.gender_ratio.get("M", 0.5) else "F"
    return PokemonSet(species=species_id, moves=moves, ability=ability, item=item, nature=nature, evs=evs, gender=gender)


def random_team(dex: Dex, n: int | None = None, rng: random.Random | None = None, seed: int | None = None,
                rules=None) -> list[PokemonSet]:
    """Sample *n* distinct species by usage and build a set for each, legal under *rules*."""
    from .rules import Rules
    rules = rules if rules is not None else Rules()
    n = min(n if n is not None else 6, rules["team_size"])
    rng = rng or random.Random(seed)
    bl = rules.banlist()
    weights = {s: w for s, w in dex.pools["speciesUsage"].items()
               if s in dex.species and dex.species[s].tier not in bl["tiers"] and s not in bl["species"]}
    for _ in range(20):   # retry: the Baton Pass team clauses can reject a sampled team
        species = _weighted_sample(rng, weights, n)
        team: list[PokemonSet] = []
        used_items: set[str] = set()
        for s in species:
            pset = random_set(dex, s, rng, rules, avoid_items=used_items if rules["item_clause"] else ())
            if pset.item:
                used_items.add(pset.item)
            team.append(pset)
        try:
            validate_team(dex, team, rules)
            return team
        except TeamValidationError:
            continue
    # last resort: strip Baton Pass from every set and validate again
    for p in team:
        p.moves = [m for m in p.moves if m != "batonpass"] or p.moves
    validate_team(dex, team, rules)
    return team
