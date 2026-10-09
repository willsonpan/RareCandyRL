"""Determinization: a copy of the battle in which everything ``me`` has not seen about the opponent is re-drawn.

Search on copies of the real battle "knows" the opponent's hidden team and therefore its next move, which a bot that
only sees ``engine.observe`` can never learn. Before each rollout the fair search re-draws the hidden parts instead,
from the same usage-based set generator that builds random teams:

* an opposing Pokemon that has never been seen (and is not shown by an open team sheet) is replaced by a new random
  Pokemon of a species not already on that team;
* a seen Pokemon keeps its species, HP, status, boosts and everything revealed (used moves, an announced ability or
  item, a consumed item); its other move slots, its item and its ability are re-drawn from its species' usage sets.

* the stat spread (EVs / IVs / nature, hence the stats and Hidden Power) of every seen Pokemon is re-drawn too, and
  its HP is set from the observed percentage, not the exact number.

Still taken from the real battle (minor, not in the observation): hidden counters such as sleep / confusion turns
left and the opponent's remaining PP. No PyTorch needed.

``belief="teammates"`` (opt-in; ``SearchConfig.belief``) guesses an unseen Pokemon from the teammate statistics of
the revealed ones instead of the plain usage prior - the heuristic version of a learned opponent model. Perfect
information is worth +14.2% +- 4.8% to the search (``search_eval --privileged``), the ceiling for any guess.
"""

from __future__ import annotations

import random
from dataclasses import replace

from engine import Battle, observe
from engine.state import MoveSlot, Pokemon
from engine.stats import apply_stage
from engine.team import legal_spread, random_set, random_team

OLD_STAGE_NEG = (100, 66, 50, 40, 33, 28, 25)        # gen 1-2 negative Speed stages (x/100), as in the engine
WEATHER_SPEED = {"raindance": "swiftswim", "sunnyday": "chlorophyll"}
SPREAD_TRIES = 12                                    # usage spreads tried per guess before giving up on the evidence


def _slot(battle: Battle, move_id: str) -> MoveSlot:
    """A full-PP move slot, as ``Pokemon.__init__`` builds it."""
    mv = battle.dex.move(move_id)
    pp = mv.pp if mv.id == "struggle" else (mv.pp * 8) // 5
    if mv.pp == 40 and mv.id != "struggle" and battle.rules["stat_formula"] == "dv_statexp":
        pp -= 3
    return MoveSlot(id=move_id, pp=pp, maxpp=pp)


def determinize(battle: Battle, me: int, rng: random.Random, belief: str = "usage", keep: str = "none",
                evidence: str = "none") -> Battle:
    """A copy of ``battle`` with the opponent's hidden information re-drawn from ``me``'s point of view.

    ``belief`` decides how an unseen Pokemon is guessed: "usage" draws it from the usage prior of the pool, as a
    random team would; "teammates" weights every candidate by how often it is seen next to the revealed ones.
    ``keep`` (a diagnostic that cheats, to measure where hidden information matters) leaves part of the real battle
    un-guessed: "seen" keeps the true moves, item, ability and stats of the Pokemon already revealed - or only one part
    of that: "seen_moves", "seen_item" (item and ability), "seen_stats" (stats and exact HP); "bench" keeps the true
    unseen Pokemon. "none" guesses everything, as a fair search must.
    ``evidence="speed"``: a revealed Pokemon's guessed spread must agree with every turn order seen so far (who
    acted first when both used a move at the same priority, ``Battle.speed_log``) - public information only."""
    c = battle.clone()
    dex, rules = c.dex, c.rules
    side = c.sides[1 - me]
    seen_pct = {e.get("position", i): e.get("hpPct") for i, e in enumerate(observe(battle, me)["opp"]["team"])}
    show_species, show_moves = rules.reveals("pokemon"), rules.reveals("moves")
    show_items, show_abilities = rules.reveals("items"), rules.reveals("abilities")
    used = {p.set.species for p in side.team if p.revealed or show_species}
    weights = teammate_weights(dex, rules, used) if belief == "teammates" and used else None
    speeds = speed_evidence(battle, me) if evidence == "speed" else {}
    fresh: list = []
    fresh_items: set[str] = set()
    for i, p in enumerate(list(side.team)):
        if not (p.revealed or show_species):
            if keep == "bench":
                continue                                   # diagnostic: the real unseen Pokemon stays
            if weights is not None:
                pick = _weighted_pick(rng, {s: w for s, w in weights.items() if s not in used})
                if pick is None:
                    continue                               # nothing new to draw: keep the real one
                pset = random_set(dex, pick, rng, rules, avoid_items=fresh_items if rules["item_clause"] else ())
                if pset.item:
                    fresh_items.add(pset.item)
                used.add(pset.species)
                new = Pokemon(pset, dex, side, p.position, rules)
                side.team[i] = new
                side.slot_order = [new if q is p else q for q in side.slot_order]
                continue
            for _ in range(10):
                if fresh:
                    break
                fresh = [s for s in random_team(dex, rng=rng, rules=rules) if s.species not in used]
            if not fresh:
                continue                                   # nothing new to draw: keep the real one
            pset = fresh.pop()
            used.add(pset.species)
            new = Pokemon(pset, dex, side, p.position, rules)
            side.team[i] = new
            side.slot_order = [new if q is p else q for q in side.slot_order]
            continue
        if keep == "seen":
            continue                                       # diagnostic: its true set and stats stay
        sample = random_set(dex, p.set.species, rng, rules)   # drawn whatever is kept, so the guesses stay paired
        if not show_moves and keep != "seen_moves":
            known = set(p.revealed_moves)
            kept = {m.id for m in p.moves if m.id in known}
            pool = [m for m in sample.moves if m not in kept]
            for j, ms in enumerate(p.moves):
                if ms.id not in known and pool:
                    p.moves[j] = _slot(c, pool.pop(0))
        if keep != "seen_item":
            if rules["held_items"] and not (show_items or p.revealed_item or p.item_consumed):
                p.item = sample.item
            if rules["abilities"] and p.species.abilities and not (show_abilities or p.revealed_ability):
                p.base_ability = p.ability = sample.ability or p.ability
        if keep != "seen_stats":
            if speeds.get(p.position):
                sample = _speed_consistent(dex, rules, p, sample, speeds[p.position], rng)
            _redraw_spread(p, sample, seen_pct.get(p.position))
    return c


def speed_evidence(battle: Battle, me: int) -> dict[int, list[tuple]]:
    """What the turn order has shown about each opposing Pokemon's speed, by team position: (our effective speed
    then, whether it acted first, its visible Speed stage, paralysed, weather, species). Only our own speed is read
    from ``Battle.speed_log``: the opponent's is hidden information."""
    foe = 1 - me
    out: dict[int, list[tuple]] = {}
    for e in getattr(battle, "speed_log", ()):
        if me in e and foe in e:
            f = e[foe]
            out.setdefault(f["position"], []).append(
                (e[me]["speed"], e["first"] == foe, f["spe_boost"], f["par"], e["weather"], f["species"]))
    return out


def _speed_consistent(dex, rules, p: Pokemon, sample, evidence: list[tuple], rng: random.Random):
    """``sample`` with a spread under which every observed turn order of ``p`` could have happened: up to
    ``SPREAD_TRIES`` fresh usage spreads, else the last one tried."""
    if rules["stat_formula"] == "dv_statexp":
        return sample                                    # gen 1-2 stat experience is maxed: nothing to choose
    usable = [e for e in evidence if e[5] == p.species.id and not _speed_unknowable(p, e, rules)]
    if not usable:
        return sample
    for _ in range(SPREAD_TRIES):
        raw = Pokemon(sample, p.dex, p.side, p.position, p.rules).stats["spe"]
        if all(_fits(raw, e, rules) for e in usable):
            return sample
        spread = _draw_spread(dex, p.set.species, rng, rules)
        if spread is None:
            return sample                                # no spread data: nothing else to try
        sample = replace(sample, nature=spread[0], evs=spread[1])
    return sample


def _speed_unknowable(p: Pokemon, e: tuple, rules) -> bool:
    """A turn order that proves nothing: weather that would double a possible Swift Swim / Chlorophyll user, or gen 1
    paralysis (its Speed penalty vanishes after another stat change)."""
    ability = WEATHER_SPEED.get(e[4])
    return bool(ability and ability in (p.species.abilities or ())) or bool(e[3] and rules["status_stat_glitch"])


def _fits(raw: int, e: tuple, rules) -> bool:
    ours, foe_first, boost, par = e[0], e[1], e[2], e[3]
    v = _effective_speed(raw, boost, par, rules)
    return v >= ours - 1 if foe_first else v <= ours + 1     # +-1: rounding of the engine's modifier chain


def _effective_speed(raw: int, boost: int, par: bool, rules) -> int:
    """Speed after a visible stage and paralysis, as ``Battle.action_speed`` computes it."""
    if rules["damage_formula"] != "gen3":
        b = max(-6, min(6, boost))
        v = raw * (2 + b) // 2 if b >= 0 else raw * OLD_STAGE_NEG[-b] // 100
        return max(1, min(999, v // 4 if par else v))
    v = apply_stage(raw, boost)
    if par:
        v = v // 4 if rules["paralysis_speed"] == "quarter" else v * 50 // 100
    return v


def _draw_spread(dex, species: str, rng: random.Random, rules) -> tuple[str, dict] | None:
    """(nature, EVs) from the species' usage spreads, made legal as ``random_set`` does; None without spread data."""
    sp = dex.species[species]
    spreads = (sp.usage or {}).get("spreads") or []
    pick = _weighted_pick(rng, {str(k): float(s.get("share", 0)) for k, s in enumerate(spreads)})
    if pick is None:
        return None
    s = spreads[int(pick)]
    return legal_spread(sp, rules, str(s["nature"]).lower(), dict(s["evs"]))


def teammate_weights(dex, rules, revealed: set[str]) -> dict[str, float]:
    """How likely each legal species is to be on a team that holds the ``revealed`` ones.

    Usage data lists, per species, its 15 most common teammates as P(mate on the team | species on the team). The
    weight of a candidate is that probability averaged over the revealed species; a pair not on the list gets the
    candidate's own usage, capped below the smallest listed value (it was not common enough to make the list). Only
    the species a random team could hold are candidates (same pool and ban list as ``random_team``)."""
    bl = rules.banlist()
    pool = {s: float(w) for s, w in dex.pools["speciesUsage"].items()
            if s in dex.species and dex.species[s].tier not in bl["tiers"] and s not in bl["species"] and w > 0}
    if not revealed:
        return pool
    mates = []
    for r in revealed:
        sp = dex.species.get(r)
        listed = {m: float(w) for m, w in ((sp.usage or {}).get("teammates") or {}).items()} if sp else {}
        mates.append((listed, min(listed.values()) if listed else 1.0))
    return {s: sum(listed.get(s, min(u, floor)) for listed, floor in mates) / len(mates) for s, u in pool.items()}


def _weighted_pick(rng: random.Random, weights: dict[str, float]) -> str | None:
    total = sum(weights.values())
    if total <= 0:
        return None
    r, acc = rng.random() * total, 0.0
    for key in sorted(weights):                            # sorted: the same pick on every run / hash seed
        acc += weights[key]
        if acc >= r:
            return key
    return max(weights, key=weights.get)


def _redraw_spread(p: Pokemon, sample, hp_pct: float | None) -> None:
    """Stats from a re-drawn EV / IV / nature spread; HP from the observed percentage; live state kept."""
    tmp = Pokemon(sample, p.dex, p.side, p.position, p.rules)
    old = dict(p.stats)
    p.stats = dict(tmp.stats)
    p.maxhp = tmp.maxhp
    for k in list(getattr(p, "mod_stats", {}) or {}):                # gen 1: keep any modification, rescaled
        p.mod_stats[k] = max(1, round(p.mod_stats[k] * p.stats[k] / max(1, old.get(k, 1))))
    if not any(m.startswith("hiddenpower") for m in p.revealed_moves):   # a used Hidden Power showed its type
        p.hp_type, p.hp_power = tmp.hp_type, tmp.hp_power
    if p.fainted or p.hp <= 0:
        return
    frac = (hp_pct / 100.0) if hp_pct is not None else 1.0
    p.hp = min(p.maxhp, max(1, round(frac * p.maxhp)))
