"""Determinization: a copy of the battle in which everything ``me`` has not seen about the opponent is re-drawn.

The search plays its look-ahead on such copies ("guessed worlds"), so it only uses what our side has seen. Hidden
information is re-drawn from the same usage-based generator that builds random teams (``engine.team``):

* an opposing Pokemon that has never been seen (and is not shown by an open team sheet) becomes a new random Pokemon
  of a species not already on that team;
* a seen Pokemon keeps its species, status, boosts and everything revealed (used moves, an announced ability or item,
  a consumed item); its other moves, its item and its ability are re-drawn from its species' usage sets, and so is its
  stat spread (EVs / IVs / nature, hence stats and Hidden Power), with its HP set from the observed percentage.

A guess is drawn (``draw_hidden``) and written into a copy (``apply_hidden``) separately, so one guess can also be written into earlier positions of the same game. ``determinize`` = draw + apply, with exactly
the random draws of the former single function (same rng, same world).

Still taken from the real battle (minor, not in the observation): hidden counters such as sleep / confusion turns left
and the opponent's remaining PP. No PyTorch needed.

``keep`` is a diagnostic that cheats (it measures where hidden information matters) by leaving part of the real battle
un-guessed. Measured with ``sharp`` on gen 3 OU (400 paired games): perfect information +10.5% +- 4.3%, the revealed
Pokemon's true sets (``seen``) +9.9% +- 4.3%, the true bench (``bench``) +4.2% +- 4.8%.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from engine import Battle, observe
from engine.state import MoveSlot, Pokemon, PokemonSet
from engine.team import random_set, random_team


@dataclass
class Guess:
    """The guessed hidden part of one opposing Pokemon (one team position)."""

    kind: str                     # "new": never seen, ``pset`` is the whole guess; "seen": fills for a revealed one
    pset: PokemonSet              # "new": the guess; "seen": the sampled set the fills come from (the real species)
    moves: list | None = None     # "seen": per real move slot, the guessed move (None = keep the real slot)
    item_set: bool = False        # "seen": replace the held item with ``item``
    item: str | None = None
    ability: str | None = None    # "seen": the guessed ability (None = keep)
    spread: bool = True           # "seen": re-draw the stat spread (and exact HP) from ``pset``


def _slot(battle: Battle, move_id: str) -> MoveSlot:
    """A full-PP move slot, as ``Pokemon.__init__`` builds it."""
    mv = battle.dex.move(move_id)
    pp = mv.pp if mv.id == "struggle" else (mv.pp * 8) // 5
    if mv.pp == 40 and mv.id != "struggle" and battle.rules["stat_formula"] == "dv_statexp":
        pp -= 3
    return MoveSlot(id=move_id, pp=pp, maxpp=pp)

def _weighted_picks(rng: random.Random, weights: dict, k: int) -> list:
    """Up to k distinct keys, drawn without replacement with probability proportional to their weights."""
    pool = {m: w for m, w in weights.items() if w > 0}
    out: list = []
    while pool and len(out) < k:
        r, acc = rng.random() * sum(pool.values()), 0.0
        for m, w in pool.items():
            acc += w
            if acc >= r:
                out.append(m)
                del pool[m]
                break
    return out


def _belief_moves(dex, p: Pokemon, probs: dict, kept: set, rules, rng: random.Random, k: int) -> list[str]:
    """k unknown moves for a revealed Pokemon, drawn from the inference model's P(move in its set): legal for its
    species, not banned, not already known, no Hidden Power (its type follows the drawn spread)."""
    sp = p.species
    banned = set(rules.banlist()["moves"])
    cand = {m: w for m, w in probs.items()
            if m in dex.moves and m not in kept and m not in banned and dex.moves[m].base_id != "hiddenpower"
            and (getattr(sp, "can_sketch", False) or m in getattr(sp, "learnset_pool", ()))}
    return _weighted_picks(rng, cand, k)


def _belief_item(dex, probs: dict, rules, rng: random.Random):
    banned = set(rules.banlist()["items"])
    cand = {i: w for i, w in probs.items() if i in dex.items and i not in banned}
    picks = _weighted_picks(rng, cand, 1)
    return picks[0] if picks else None

def draw_hidden(battle: Battle, me: int, rng: random.Random, keep: str = "none", beliefs: dict | None = None) -> list:
    """One guess of everything ``me`` has not seen about the opponent: one ``Guess`` (or None = keep the real Pokemon)
    per opposing team position. ``beliefs`` (search.infer_beliefs: {position: {"moves": {id: p}, "items": {id: p}}}):
    a revealed Pokemon's unknown moves and item are drawn from the inference model instead of its species' usage
    sets. Without beliefs, consumes ``rng`` exactly as ``determinize`` always has."""
    side = battle.sides[1 - me]
    dex, rules = battle.dex, battle.rules
    show_species, show_moves = rules.reveals("pokemon"), rules.reveals("moves")
    show_items, show_abilities = rules.reveals("items"), rules.reveals("abilities")
    used = {p.set.species for p in side.team if p.revealed or show_species}
    fresh: list = []
    out: list = []
    for p in side.team:
        if not (p.revealed or show_species):
            if keep == "bench":
                out.append(None)                             # diagnostic: the real unseen Pokemon stays
                continue
            for _ in range(10):
                if fresh:
                    break
                fresh = [s for s in random_team(dex, rng=rng, rules=rules) if s.species not in used]
            if not fresh:
                out.append(None)                             # nothing new to draw: keep the real one
                continue
            pset = fresh.pop()
            used.add(pset.species)
            out.append(Guess("new", pset))
            continue
        if keep == "seen":
            out.append(None)                                 # diagnostic: its true set and stats stay
            continue
        sample = random_set(dex, p.set.species, rng, rules)  # drawn whatever is kept, so the guesses stay paired
        g = Guess("seen", sample, spread=keep != "seen_stats")
        b = beliefs.get(p.position) if beliefs else None
        if not show_moves and keep != "seen_moves":
            known = set(p.revealed_moves)
            kept = {m.id for m in p.moves if m.id in known}
            pool = [m for m in sample.moves if m not in kept]
            if b and b.get("moves"):
                n_unknown = sum(1 for ms in p.moves if ms.id not in known)
                picks = _belief_moves(dex, p, b["moves"], kept, rules, rng, n_unknown)
                pool = picks + [m for m in pool if m not in picks]
            g.moves = [None if (ms.id in known or not pool) else pool.pop(0) for ms in p.moves]
        if keep != "seen_item":
            if rules["held_items"] and not (show_items or p.revealed_item or p.item_consumed):
                item = sample.item
                if b and b.get("items"):
                    item = _belief_item(dex, b["items"], rules, rng) or item
                g.item_set, g.item = True, item
            if rules["abilities"] and p.species.abilities and not (show_abilities or p.revealed_ability):
                g.ability = sample.ability or None
        out.append(g)
    return out

def apply_hidden(c: Battle, me: int, hidden: list) -> Battle:
    """Write a guess into ``c`` (a copy: changed in place and returned). Also valid for an earlier position of the same
    game: a Pokemon revealed only later was never on the field then, so it is replaced whole by the completed guess."""
    dex, rules = c.dex, c.rules
    side = c.sides[1 - me]
    show_species = rules.reveals("pokemon")
    seen_pct = {e.get("position", i): e.get("hpPct") for i, e in enumerate(observe(c, me)["opp"]["team"])}
    for i, p in enumerate(list(side.team)):
        g = hidden[i] if i < len(hidden) else None
        if g is None:
            continue
        if g.kind == "new" or not (p.revealed or show_species):
            new = Pokemon(g.pset if g.kind == "new" else _complete(p, g), dex, side, p.position, rules)
            side.team[i] = new
            side.slot_order = [new if q is p else q for q in side.slot_order]
            continue
        if g.moves is not None:
            for j in range(len(p.moves)):
                if j < len(g.moves) and g.moves[j] is not None:
                    p.moves[j] = _slot(c, g.moves[j])
        if g.item_set:
            p.item = g.item
        if g.ability is not None:
            p.base_ability = p.ability = g.ability
        if g.spread:
            _redraw_spread(p, g.pset, seen_pct.get(p.position))
    return c


def _complete(p: Pokemon, g: Guess) -> PokemonSet:
    """The whole set a "seen" guess stands for (for a position where that Pokemon had not been seen yet)."""
    spread = g.pset if g.spread else p.set
    moves = [g.moves[j] if g.moves is not None and j < len(g.moves) and g.moves[j] is not None else ms.id
             for j, ms in enumerate(p.moves)]
    return PokemonSet(species=p.set.species, moves=moves, ability=g.ability or p.set.ability or "",
                      item=g.item if g.item_set else p.item, nature=spread.nature, evs=dict(spread.evs),
                      ivs=dict(spread.ivs), level=p.set.level, gender=p.set.gender, nickname=p.set.nickname)


def determinize(battle: Battle, me: int, rng: random.Random, keep: str = "none", beliefs: dict | None = None) -> Battle:
    """A copy of ``battle`` with the opponent's hidden information re-drawn from ``me``'s point of view.

    ``keep`` (diagnostic, cheats) leaves part of the real battle un-guessed: "seen" keeps the true moves, item,
    ability and stats of the Pokemon already revealed - or only one part of that: "seen_moves", "seen_item" (item and
    ability), "seen_stats" (stats and exact HP); "bench" keeps the true unseen Pokemon. "none" guesses everything.
    ``beliefs``: draw revealed Pokemon's unknown moves and item from the inference model (draw_hidden)."""
    return apply_hidden(battle.clone(), me, draw_hidden(battle, me, rng, keep, beliefs))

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