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

Hidden timers (sleep and confusion turns left, on both sides: Showdown tells neither player) are re-drawn given the
turns already elapsed, a used Hidden Power's type is drawn from its species' usage (Showdown never names it), and a
Choice lock follows the guessed item. Still taken from the real battle: the opponent's remaining PP. No PyTorch needed.

``keep`` is a diagnostic that cheats (it measures where hidden information matters) by leaving part of the real battle
un-guessed. Measured with ``sharp`` on gen 3 OU (400 paired games): perfect information +10.5% +- 4.3%, the revealed
Pokemon's true sets (``seen``) +9.9% +- 4.3%, the true bench (``bench``) +4.2% +- 4.8%.
"""

from __future__ import annotations

import copy
import os
import random
from dataclasses import dataclass
from pathlib import Path

from engine import Battle, observe
from engine.battle import CONFUSION_TURNS, SLEEP_TURNS
from engine.hidden_power import hidden_power, hp_ivs_for
from engine.state import MoveSlot, Pokemon, PokemonSet
from engine.team import _completes_combo, illegal_learnset_combos, random_set, random_team

from .hit_log import consistent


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
    hp_type: str | None = None    # "seen", Hidden Power used: its guessed type (None = the type of ``pset``'s spread)
    keep_moves: bool = False      # "seen" under keep="seen_moves" (diagnostic): the real move slots stay as they are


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

_LIBRARY: dict[str, list[list[PokemonSet]]] = {}     # name -> teams, loaded once per process


def library_dir(name: str) -> Path:
    """Folder of a real-team library: Metamon's valid team sets, gen 3 (e.g. ``paper_replays_rc``). Kakuna's own set
    (``competitive_rc``) is not a library: the benchmark would then test the library on the team it was fitted to."""
    cache = Path(os.environ.get("METAMON_CACHE_DIR", Path.home() / "metamon_cache"))
    return cache / "teams_valid" / name / "gen3ou"


def library_team(name: str, dex, rules, rng: random.Random) -> list[PokemonSet]:
    """One team drawn from the library ``name``, as engine sets. Only teams that are legal under ``rules`` as loaded
    are kept (the cache is built with the first battle's rules, so the library is for one rule set per process)."""
    teams = _LIBRARY.get(name)
    if teams is None:
        from bridge.rule_sweep import _set_psets
        folder = library_dir(name)
        files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
        if not files:
            raise ValueError(f"team library {name!r}: no teams in {folder}")
        load_rng = random.Random(0)                    # fixed: every process builds the same sets
        teams = []
        for f in files:
            psets, problems = _set_psets(f, dex, 3, rules, load_rng)
            if not problems and psets:
                teams.append(psets)
        if not teams:
            raise ValueError(f"team library {name!r}: no team is legal under these rules")
        _LIBRARY[name] = teams
    return copy.deepcopy(teams[rng.randrange(len(teams))])


def draw_hidden(battle: Battle, me: int, rng: random.Random, keep: str = "none", beliefs: dict | None = None,
                hits: dict | None = None, hit_tries: int = 30, library: str = "") -> list:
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
            if library:
                if not fresh:
                    fresh = [s for s in library_team(library, dex, rules, rng) if s.species not in used]
            else:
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
        known = set(p.revealed_moves)
        kept = {m.id for m in p.moves if m.id in known}
        kept_hp = any(dex.moves[m].base_id == "hiddenpower" for m in kept)
        n_unknown = sum(1 for ms in p.moves if ms.id not in known)
        learn = illegal_learnset_combos(dex, p.set.species) if not show_moves and keep != "seen_moves" else ()

        def new_moves(s: PokemonSet) -> list[str]:
            return [m for m in s.moves if m not in kept
                    and not (kept_hp and dex.moves[m].base_id == "hiddenpower")]    # one Hidden Power per set

        sample = random_set(dex, p.set.species, rng, rules)  # drawn whatever is kept, so the guesses stay paired
        recs = hits.get(p.position, ()) if hits else ()
        for _ in range(hit_tries - 1):
            # N4 slice 2: a guess must explain the damage it dealt; and with the moves already seen it must still be
            # a set Showdown accepts (the sample alone always is)
            if all(consistent(dex, sample, r) for r in recs) and \
                    not _completes_combo(list(kept) + new_moves(sample)[:n_unknown], learn):
                break
            sample = random_set(dex, p.set.species, rng, rules)
        g = Guess("seen", sample, spread=keep != "seen_stats", keep_moves=keep == "seen_moves")
        b = beliefs.get(p.position) if beliefs else None
        if not show_moves and keep != "seen_moves":
            pool = new_moves(sample)
            if b and b.get("moves"):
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
        if g.spread and any(dex.moves[m].base_id == "hiddenpower" for m in p.revealed_moves if m in dex.moves):
            g.hp_type = _hp_type_guess(dex, p.species, sample, rng)
        out.append(g)
    if rules["held_items"] and rules["item_clause"]:
        _item_clause(dex, rules, side, out, rng)
    return out


def _item_clause(dex, rules, side, guesses: list, rng: random.Random) -> None:
    """Item Clause across the guessed team: the items already known (held or consumed) are taken, and a guessed item
    that repeats one is re-drawn from its species' usage among the free ones. Draws only on a clash."""
    taken = {p.item_consumed or p.item for p, g in zip(side.team, guesses)
             if (g is None or g.kind == "seen" and not g.item_set) and (p.item_consumed or p.item)}
    for p, g in zip(side.team, guesses):
        if g is None or (g.kind == "seen" and not g.item_set):
            continue
        species = g.pset.species
        item = g.item if g.kind == "seen" else g.pset.item
        if item and item in taken:
            item = random_set(dex, species, rng, rules, avoid_items=taken).item
            if g.kind == "seen":
                g.item = item
            else:
                g.pset.item = item
        if item:
            taken.add(item)


def _hp_type_guess(dex, species, sample: PokemonSet, rng: random.Random) -> str | None:
    """The type of a used Hidden Power: the sample's own typed Hidden Power if it has one, else drawn from the species'
    usage of typed Hidden Powers (None: no usage data, the sample's spread decides)."""
    for m in sample.moves:
        mv = dex.moves.get(m)
        if mv is not None and mv.base_id == "hiddenpower" and m != "hiddenpower":
            return mv.type
    weights: dict = {}
    for m, w in ((species.usage or {}).get("moves") or {}).items():
        mv = dex.moves.get(m)
        if mv is not None and mv.base_id == "hiddenpower" and m != "hiddenpower":
            weights[mv.type] = weights.get(mv.type, 0.0) + w
    picks = _weighted_picks(rng, weights, 1)
    return picks[0] if picks else None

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
            _sync_choice_lock(p)
        if g.ability is not None:
            p.base_ability = p.ability = g.ability
        if g.spread:
            quarter = max(1, p.maxhp // 4)
            _redraw_spread(p, g.pset, seen_pct.get(p.position), g.hp_type)
            sub = p.volatiles.get("substitute")
            if sub and sub.get("hp"):                # its HP is a share of the (now guessed) max HP, as the foe sees it
                sub["hp"] = max(1, round(sub["hp"] * max(1, p.maxhp // 4) / quarter))
        _fix_hidden_power_slot(c, p, g)
    return c


def _fix_hidden_power_slot(c: Battle, p: Pokemon, g: Guess) -> None:
    """A Hidden Power slot is named for the world's type (a typed id must not carry the real one), and so is every
    reference to it on this Pokemon (revealed moves, Choice lock, Encore, Disable, last move)."""
    if g.kind != "seen" or not g.spread or g.keep_moves:
        return
    dex = c.dex
    typed = f"hiddenpower{p.hp_type.lower()}"
    new_id = typed if typed in dex.moves else "hiddenpower"
    old = {ms.id for ms in p.moves if dex.moves[ms.id].base_id == "hiddenpower" and ms.id != new_id}
    if not old:
        return
    p.moves = [MoveSlot(id=new_id, pp=ms.pp, maxpp=ms.maxpp) if ms.id in old else ms for ms in p.moves]
    p.revealed_moves = {new_id if m in old else m for m in p.revealed_moves}
    for vid in ("choicelock", "encore", "disable"):
        st = p.volatiles.get(vid)
        if st and st.get("move") in old:
            st["move"] = new_id
    if p.last_move in old:
        p.last_move = new_id


def _sync_choice_lock(p: Pokemon) -> None:
    """Showdown never names a Choice item, so a lock must follow the guessed item: none without a Choice item, and with
    one, a lock on the move it used since coming in."""
    item = p.dex.items.get(p.item) if p.item else None
    if item is None or not item.is_choice:
        p.volatiles.pop("choicelock", None)
    elif ("choicelock" not in p.volatiles and p.is_active and p.active_move_actions > 0 and p.last_move
          and p.last_move != "struggle" and p.last_move in p.revealed_moves and p.has_move(p.last_move)):
        p.volatiles["choicelock"] = {"move": p.last_move}


def _redraw_timer(st: dict, lo: int, hi: int, rng: random.Random, key: str = "time") -> None:
    """A hidden countdown ``st[key]`` drawn from random(lo, hi), re-drawn given the turns already elapsed
    (``start`` - ``st[key]``): uniform over the lengths that would still be running."""
    if "start" not in st or key not in st:
        return
    elapsed = st["start"] - st[key]
    lengths = [t for t in range(lo, hi) if t - elapsed >= 1]
    if lengths:
        st["start"] = rng.choice(lengths)
        st[key] = st["start"] - elapsed


def redraw_timers(c: Battle, rng: random.Random) -> Battle:
    """Re-draw every hidden timer in ``c`` on both sides: sleep (Rest's fixed sleep is public and kept), confusion,
    Encore and a partial trap's turns left (same bounds as engine/effects/conditions.py)."""
    rule = c.rules["sleep_rule"]
    trap = (3, 6) if c.rules["end_of_turn_order"] == "gen2" else (3, 7)
    for side in c.sides:
        for p in side.team:
            if p.fainted:
                continue
            if p.status == "slp" and not p.status_state.get("rest"):
                _redraw_timer(p.status_state, *SLEEP_TURNS.get(rule, SLEEP_TURNS["gen3"]), rng)
            if "confusion" in p.volatiles:
                _redraw_timer(p.volatiles["confusion"], *CONFUSION_TURNS, rng)
            if "encore" in p.volatiles:
                _redraw_timer(p.volatiles["encore"], 3, 7, rng, key="duration")
            if "partiallytrapped" in p.volatiles:
                _redraw_timer(p.volatiles["partiallytrapped"], *trap, rng, key="duration")
    return c


def _complete(p: Pokemon, g: Guess) -> PokemonSet:
    """The whole set a "seen" guess stands for (for a position where that Pokemon had not been seen yet)."""
    spread = g.pset if g.spread else p.set
    moves = [g.moves[j] if g.moves is not None and j < len(g.moves) and g.moves[j] is not None else ms.id
             for j, ms in enumerate(p.moves)]
    return PokemonSet(species=p.set.species, moves=moves, ability=g.ability or p.set.ability or "",
                      item=g.item if g.item_set else p.item, nature=spread.nature, evs=dict(spread.evs),
                      ivs=dict(spread.ivs), level=p.set.level, gender=p.set.gender, nickname=p.set.nickname)


def determinize(battle: Battle, me: int, rng: random.Random, keep: str = "none", beliefs: dict | None = None,
                hits: dict | None = None, hit_tries: int = 30, library: str = "") -> Battle:
    """A copy of ``battle`` with the opponent's hidden information re-drawn from ``me``'s point of view.

    ``keep`` (diagnostic, cheats) leaves part of the real battle un-guessed: "seen" keeps the true moves, item,
    ability and stats of the Pokemon already revealed - or only one part of that: "seen_moves", "seen_item" (item and
    ability), "seen_stats" (stats and exact HP); "bench" keeps the true unseen Pokemon. "none" guesses everything.
    ``beliefs``: draw revealed Pokemon's unknown moves and item from the inference model (draw_hidden). The hidden
    timers are re-drawn last (``redraw_timers``), except under "seen", so the draws before them are unchanged."""
    c = apply_hidden(battle.clone(), me, draw_hidden(battle, me, rng, keep, beliefs, hits, hit_tries, library))
    _relink_traps(c)
    return c if keep == "seen" else redraw_timers(c, rng)


def _relink_traps(battle: Battle) -> None:
    """apply_hidden replaces the unrevealed Pokemon, so a trap's source can point at a Pokemon that is no longer in the
    foe's team. The engine then reads the trap as ongoing (or not) from a stale object. Point it at the foe's active."""
    for i in (0, 1):
        side_foe = battle.sides[1 - i]
        foe = side_foe.active
        for p in battle.sides[i].team:
            for vid in ("partiallytrapped", "trapped"):
                trap = p.volatiles.get(vid)
                if trap is None or foe is None:
                    continue
                if not any(trap.get("source") is q for q in side_foe.team):
                    trap["source"] = foe

def _redraw_spread(p: Pokemon, sample, hp_pct: float | None, hp_type: str | None = None) -> None:
    """Stats from a re-drawn EV / IV / nature spread; HP from the observed percentage; live state kept. ``hp_type``:
    the guessed type of a used Hidden Power (its power is that type's standard power)."""
    tmp = Pokemon(sample, p.dex, p.side, p.position, p.rules)
    old = dict(p.stats)
    p.stats = dict(tmp.stats)
    p.maxhp = tmp.maxhp
    for k in list(getattr(p, "mod_stats", {}) or {}):                # gen 1: keep any modification, rescaled
        p.mod_stats[k] = max(1, round(p.mod_stats[k] * p.stats[k] / max(1, old.get(k, 1))))
    p.hp_type, p.hp_power = tmp.hp_type, tmp.hp_power
    if hp_type is not None and hp_type != tmp.hp_type:
        dv_rules = p.rules["stat_formula"] == "dv_statexp"
        p.hp_type, p.hp_power = hidden_power(hp_ivs_for(hp_type, dv_rules), dv_rules)
        if p.rules["hidden_power_power"] == "fixed60":
            p.hp_power = 60
    if p.fainted or p.hp <= 0:
        return
    frac = (hp_pct / 100.0) if hp_pct is not None else 1.0
    p.hp = min(p.maxhp, max(1, round(frac * p.maxhp)))