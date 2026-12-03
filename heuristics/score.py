"""Heuristic scoring for legal battle actions.

Lookup helpers and ``pick`` never see a ``Battle``, only ``observe()`` plus Dex.

Observation shape (see ``engine.observe.observe``):
    obs["me"]["team"]     own Pokemon (full stats, moves, hp, boosts, ...)
    obs["opp"]["team"]    foe Pokemon (species/types if revealed, else
                          {"revealed": False, "position": ...}; hp is hpPct)
    obs["weather"]        field weather or None
    obs["me"|"opp"]["conditions"]   screens, spikes, ...

Use Dex for the type chart and species base stats:
    dex.effectiveness(type, target_types)   # +1 SE, -1 resist, net stages
    dex.type_immune(type, target_types)
    dex.status_immune_by_type(status, types)
    dex.species[id].base_stats              # hp/atk/def/spa/spd/spe
    dex.moves[id]                           # category, status, base_power, ...

Stat helpers (engine.stats): ``apply_stage``, ``calc_stat``, ``calc_hp``.
"""

from __future__ import annotations

import random
from typing import Any, Literal

from engine.actions import Action, Request
from engine.bag import BAG_ITEMS
from engine.dex import PHYSICAL_TYPES, Dex, move_category, move_numbers
from engine.stats import apply_modifier, apply_stage, calc_hp, calc_stat, calc_stat_dv, modifier_4096
from engine.team import legal_spread

Mode = Literal["maxdamage", "greedy", "greedy_lt"]   # greedy_lt: A1, long-term terms

# Tunable weights for greedy. Max-damage ignores these. Damage terms are in
# health-bar units (1.0 == one full HP bar) so they transfer across levels,
# stat formulas and generations.
# Retuned on the independent field sampler (every engine rule drawn on its
# own). Status/setup got a larger share because many sampled games are
# small teams where switching is rare and a single status swing decides it.
W_DMG = 100.0       # damage we deal this turn (fraction of their max HP)
W_TAKEN = 161.3       # damage we take this turn (also the free hit on a switch)
W_KO = 55.0       # chance we KO this turn
W_DEATH = 49.5       # chance our active is KOed this turn
W_RACE = 12.1       # per turn of margin in the 1v1 damage race after this turn
W_SWITCH = 14.4       # tempo cost of a voluntary switch (scaled down on a thin bench)
W_STATUS = 65.0       # landing a fresh status when we cannot just KO
W_SETUP = 55.0       # stat boost when we comfortably live
W_HEAL = 55.0       # recovery scaled by missing HP
W_SELF_KO = 60.0       # Explosion / Self-Destruct: losing our active
W_TYPE = 4.0       # type-chart tiebreak
W_PREDICT = 0.6       # weight on "they attack our current active" when judging a switch-in's free hit
W_SWITCH_WINNING = 15.0       # extra per turn of race margin our current active already holds
W_RECHARGE = 1.0       # how much of the lost recharge turn Hyper Beam pays for
W_ITEM = 40.0       # bag-item heals / revives / cures (only when bag_items is on)
RACE_CAP = 3.0       # race margin clamp (turns)
WAKE_CHANCE = 0.35   # asleep: chance a move that needs us awake is used this turn (sleep turns left are hidden)
IMMUNE = float("-inf")
AVG_DAMAGE_ROLL = 0.925       # gen 3 roll is 85–100% (midpoint); gen 1-2's 217-255/255 averages 0.9255 too
THREAT_STAB_BP = 95           # assumed unrevealed STAB (Surf / Thunderbolt / ...)
HEAL_MOVES = frozenset({"recover", "softboiled", "milkdrink", "moonlight", "morningsun", "synthesis",
                        "rest", "wish", "slackoff", "swallow"})

# Foe stats are not in the observation. Public estimate uses a neutral 0-EV spread
# (tests pin this). Greedy combat estimates use the random_team-like prior below.
ESTIMATE_LEVEL = 100
ESTIMATE_IV = 31
ESTIMATE_EV = 0
ESTIMATE_NATURE = 1.0
COMBAT_HP_EV = 252
COMBAT_ATK_EV = 252
COMBAT_SPE_EV = 4


# ---------------------------------------------------------------------------
# Observation lookups (filled — not heuristics)
# ---------------------------------------------------------------------------

def active(side: dict[str, Any]) -> dict[str, Any] | None:
    """The active (unfainted) Pokemon on this side, or None."""
    for p in side.get("team") or []:
        if p.get("isActive") and not p.get("fainted"):
            return p
    return None


def pokemon_at(side: dict[str, Any], position: int) -> dict[str, Any] | None:
    for p in side.get("team") or []:
        if p.get("position") == position:
            return p
    return None


def our_move_view(obs: dict[str, Any], action: Action) -> dict[str, Any] | None:
    """Move dict from the observation for a ``kind=="move"`` action.

    Keys when present: id, name, type, category, basePower, accuracy, pp, maxpp.
    Struggle (index == -1) has no slot — return None and use dex.moves["struggle"].
    """
    if action.kind != "move" or action.index < 0:
        return None
    me = active(obs["me"])
    if me is None:
        return None
    moves = me.get("moves") or []
    if action.index >= len(moves):
        return None
    return moves[action.index]


def our_staged_stat(mon: dict[str, Any], stat: str) -> int:
    """Own attack/defense/speed after boosts. ``stat`` is atk/def/spa/spd/spe."""
    stats = mon.get("stats") or {}
    if stat not in stats and stat == "spd" and "spa" in stats:
        stat = "spa"   # gen 1 single Special
    raw = int(stats[stat])
    stage = int((mon.get("boosts") or {}).get(stat, 0))
    return apply_stage(raw, stage)


def _rules_map(obs: dict[str, Any] | None) -> dict[str, Any]:
    r = (obs or {}).get("rules")
    if isinstance(r, dict):
        return r
    values = getattr(r, "values", None)
    return values if isinstance(values, dict) else {}


def _rule(obs: dict[str, Any] | None, key: str, default: Any = None) -> Any:
    # inlined _rules_map: called tens of millions of times per evaluation run
    r = obs.get("rules") if obs else None
    if not isinstance(r, dict):
        r = getattr(r, "values", None)
        if not isinstance(r, dict):
            return default
    return r.get(key, default)


_ABILITY_PRIOR: dict[tuple, str | None] = {}


def _ability_prior(dex: Dex | None, species_id: str | None) -> str | None:
    """Most common ability for the species from public usage stats (else its first ability)."""
    if dex is None or not species_id or species_id not in dex.species:
        return None
    key = (dex.gen, species_id)
    if key in _ABILITY_PRIOR:
        return _ABILITY_PRIOR[key]
    sp = dex.species[species_id]
    usage = (sp.usage or {}).get("abilities") or {}
    cands = {a: w for a, w in usage.items() if a in sp.abilities}
    if cands:
        ab = max(cands, key=cands.get)
    else:
        ab = sp.abilities[0] if sp.abilities else None
    _ABILITY_PRIOR[key] = ab or None
    return ab or None


def _ability(obs: dict[str, Any] | None, mon: dict[str, Any] | None, dex: Dex | None = None) -> str | None:
    if not mon or not _rule(obs, "abilities", True):
        return None
    if "ability" in mon:
        return mon.get("ability") or None
    # Foe ability not yet revealed: use the species' usual ability (public data).
    return _ability_prior(dex, mon.get("species"))


def _level(obs: dict[str, Any] | None, mon: dict[str, Any] | None = None) -> int:
    if mon and mon.get("level"):
        return int(mon["level"])
    return int(_rule(obs, "level", ESTIMATE_LEVEL) or ESTIMATE_LEVEL)


# ---------------------------------------------------------------------------
# Estimates and damage
# ---------------------------------------------------------------------------

def estimate_foe_stat(foe: dict[str, Any], stat: str, dex: Dex, ev: int | None = None) -> int | None:
    """Estimate an unseen foe stat from species base stats.

    Foe observations have no ``stats`` dict. Compute a level-100 neutral stat
    from ``dex.species[id].base_stats`` (``calc_hp`` / ``calc_stat``), then
    apply known boosts. Return None if the species is hidden.
    """
    # Hidden slot: observe() only gives {revealed: False, position, ...}.
    species_id = foe.get("species")
    if not foe.get("revealed") or not species_id or species_id not in dex.species:
        return None
    base = dex.species[species_id].base_stats[stat]
    if ev is None:
        ev = ESTIMATE_EV
    # Neutral guess: 31 IV / given EV / nature 1.0. Do not pass boosts into calc_*.
    if stat == "hp":
        return calc_hp(base, ESTIMATE_IV, ev, ESTIMATE_LEVEL)
    raw = calc_stat(base, ESTIMATE_IV, ev, ESTIMATE_LEVEL, ESTIMATE_NATURE)
    stage = int((foe.get("boosts") or {}).get(stat, 0))
    return apply_stage(raw, stage)


def estimate_foe_hp(foe: dict[str, Any], dex: Dex) -> int | None:
    """Current HP from ``hpPct`` × estimated max HP. None if species unknown."""
    maxhp = estimate_foe_stat(foe, "hp", dex)
    if maxhp is None:
        return None
    if "hpPct" in foe:
        pct = float(foe["hpPct"])
    elif foe.get("maxhp"):
        pct = 100.0 * float(foe.get("hp", foe["maxhp"])) / float(foe["maxhp"])
    else:
        pct = 100.0
    return max(1, int(round(maxhp * pct / 100.0)))


def _combat_ev(stat: str) -> int:
    """random_team-like prior: 252 HP, 252 attacking, 4 Spe, 0 bulk."""
    if stat == "hp":
        return COMBAT_HP_EV
    if stat in ("atk", "spa"):
        return COMBAT_ATK_EV
    if stat == "spe":
        return COMBAT_SPE_EV
    return 0


_PRIOR_CACHE: dict[tuple, int] = {}


def _foe_stat_prior(dex: Dex, species_id: str, stat: str, level: int, dv_formula: bool) -> int:
    """Public usage-stats prior for an unseen foe stat.

    Share-weighted mean over the species' common EV spreads / natures (Smogon
    usage data shipped with the Dex). Falls back to the 252 HP / 252 attack
    guess when no spreads exist. Under the DV formula EVs and natures vanish.
    """
    key = (dex.gen, dex.chart, species_id, stat, level, dv_formula)
    hit = _PRIOR_CACHE.get(key)
    if hit is not None:
        return hit
    sp = dex.species[species_id]
    base = sp.base_stats[stat]
    if dv_formula:
        val = calc_stat_dv(base, 15, level, hp=(stat == "hp"))
    else:
        spreads = ((sp.usage or {}).get("spreads") or [])[:6]
        total = sum(float(s.get("share") or 0) for s in spreads)
        if not spreads or total <= 0:
            ev = _combat_ev(stat)
            val = calc_hp(base, ESTIMATE_IV, ev, level) if stat == "hp" else \
                calc_stat(base, ESTIMATE_IV, ev, level, ESTIMATE_NATURE)
        else:
            acc = 0.0
            for s in spreads:
                w = float(s.get("share") or 0) / total
                _, evs = legal_spread(sp, {"stat_formula": "iv_ev_nature"}, "", dict(s.get("evs") or {}))
                ev = int(evs.get(stat, 0))       # gen 1-2 usage spreads made legal under the 510 cap
                nat = dex.natures.get(str(s.get("nature") or "").lower())
                mult = nat.multiplier(stat) if (nat and stat != "hp") else 1.0
                v = calc_hp(base, ESTIMATE_IV, ev, level) if stat == "hp" else \
                    calc_stat(base, ESTIMATE_IV, ev, level, mult)
                acc += w * v
            val = int(round(acc))
    _PRIOR_CACHE[key] = val
    return val


def _combat_foe_stat(foe: dict[str, Any], stat: str, dex: Dex,
                     obs: dict[str, Any] | None = None) -> int | None:
    species_id = foe.get("species")
    if not foe.get("revealed") or not species_id or species_id not in dex.species:
        return None
    if _rule(obs, "special_stat") == "single" and stat == "spd":
        stat = "spa"
    level = _level(obs, foe)
    dv = _rule(obs, "stat_formula", "iv_ev_nature") == "dv_statexp"
    raw = _foe_stat_prior(dex, species_id, stat, level, dv)
    if stat != "hp":
        stage = int((foe.get("boosts") or {}).get(stat, 0))
        raw = apply_stage(raw, stage)
    return raw


def _combat_foe_hp(foe: dict[str, Any], dex: Dex, obs: dict[str, Any] | None = None) -> int | None:
    maxhp = _combat_foe_stat(foe, "hp", dex, obs)
    if maxhp is None:
        return None
    if "hpPct" in foe:
        pct = float(foe["hpPct"])
    elif foe.get("maxhp"):
        pct = 100.0 * float(foe.get("hp", foe["maxhp"])) / float(foe["maxhp"])
    else:
        pct = 100.0
    return max(1, int(round(maxhp * pct / 100.0)))


def _types(mon: dict[str, Any], dex: Dex) -> list[str]:
    if mon.get("types"):
        return list(mon["types"])
    sid = mon.get("species")
    if sid and sid in dex.species:
        return list(dex.species[sid].types)
    return []


def _move_info(dex: Dex, move_view: dict[str, Any] | None, move_id: str | None,
               obs: dict[str, Any] | None = None) -> dict[str, Any] | None:
    mid = (move_view or {}).get("id") or move_id
    if not mid or mid not in dex.moves:
        return None
    mv = dex.moves[mid]
    # without a move view (the foe's known moves) the category and numbers come from the rules (category_rule,
    # move_numbers, knock_off_rule): the same helpers the engine uses
    rules = obs.get("rules") if obs else None
    if rules is not None and not hasattr(rules, "get"):
        rules = None
    cat = move_category(mv, rules)
    bp, acc = move_numbers(mv, rules)
    return {
        "id": mid,
        "type": (move_view or {}).get("type") or mv.type,
        "category": (move_view or {}).get("category") or cat,
        "basePower": (move_view or {}).get("basePower", bp),
        "accuracy": (move_view or {}).get("accuracy", acc),
        "powder": mv.has_flag("powder"),
        "damage": mv.damage,
        "status": mv.status,
        "priority": mv.priority,
        "boosts": mv.boosts,
        "heal": mv.heal,
        "selfdestruct": mv.selfdestruct,
        "ignore_immunity": mv.ignore_immunity,
        "recharge": mv.has_flag("recharge"),
        "charge": mv.has_flag("charge"),
        "multihit": mv.multihit,
        "recoil": mv.recoil,
        "drain": mv.drain,
        "target": mv.target,
    }


def _hits_per_use(info: dict[str, Any]) -> float:
    """Average number of hits (multi-hit moves) or turns-per-hit adjustment (charge moves)."""
    mh = info.get("multihit")
    if isinstance(mh, (tuple, list)) and len(mh) == 2:
        lo, hi = int(mh[0]), int(mh[1])
        if (lo, hi) == (2, 5):
            return 3.0   # gen 3 distribution: 2,3 at 3/8 each; 4,5 at 1/8 each
        return (lo + hi) / 2.0
    if isinstance(mh, int) and mh > 1:
        return float(mh)
    return 1.0


def _accuracy_mult(acc: Any) -> float:
    if acc is True:
        return 1.0
    try:
        return max(0.0, min(1.0, float(acc) / 100.0))
    except (TypeError, ValueError):
        return 1.0


def _roll_mean(base: int) -> float:
    if base <= 0:
        return 0.0
    return sum((base * (100 - r)) // 100 for r in range(16)) / 16.0


class FixedBase(int):
    """The base of a fixed-damage hit (Seismic Toss, Super Fang ...): no damage roll, so a KO is all or nothing."""


# moves whose damage the engine sets in a hook (no damage roll)
FIXED_DAMAGE_IDS = frozenset({"psywave", "superfang", "endeavor"})


def _roll_ko_frac(base: int, hp: int) -> float:
    """Fraction of gen 3 damage rolls (r=0..15) that deal at least ``hp`` (a FixedBase: 1 or 0)."""
    if base <= 0 or hp <= 0:
        return 0.0
    if isinstance(base, FixedBase):
        return 1.0 if base >= hp else 0.0
    hits = 0
    for r in range(16):
        if (base * (100 - r)) // 100 >= hp:
            hits += 1
    return hits / 16.0


def _our_hp(mon: dict[str, Any] | None) -> int | None:
    if not mon:
        return None
    if mon.get("hp") is not None:
        return max(0, int(mon["hp"]))
    return None


def _attack_stat(attacker: dict[str, Any], physical: bool, attacker_is_foe: bool,
                 dex: Dex, obs: dict[str, Any] | None = None, mtype: str | None = None) -> int | None:
    key = "atk" if physical else "spa"
    if attacker_is_foe:
        atk = _combat_foe_stat(attacker, key, dex, obs)
    elif attacker.get("stats"):
        atk = our_staged_stat(attacker, key)
    else:
        return None
    if atk is None:
        return None
    ab = _ability(obs, attacker, dex)
    if physical and ab in ("hugepower", "purepower"):
        atk *= 2
    if physical and ab == "guts" and attacker.get("status"):
        atk = int(atk * 1.5)
    item = attacker.get("item") if _rule(obs, "held_items", True) else None
    if physical and item == "choiceband":
        atk = int(atk * 1.5)
    if physical and item == "thickclub" and attacker.get("species") in ("cubone", "marowak"):
        atk *= 2
    if item and mtype and _GEN3_TYPE_ITEMS.get(item) == mtype:
        atk = int(atk * 1.1)          # engine items.py: x1.1 on whichever attacking stat the move uses
    return atk


def _defense_stat(defender: dict[str, Any], physical: bool, defender_is_foe: bool,
                  dex: Dex, obs: dict[str, Any] | None = None) -> int | None:
    key = "def" if physical else "spd"
    if defender_is_foe:
        defense = _combat_foe_stat(defender, key, dex, obs)
    elif defender.get("stats"):
        defense = our_staged_stat(defender, key)
    else:
        return None
    if defense is None:
        return None
    if physical and _ability(obs, defender, dex) == "marvelscale" and defender.get("status"):
        defense = int(defense * 1.5)
    if not physical and _sand_spdef(obs, defender, dex):
        defense = int(defense * 1.5)
    return defense


def _sand_spdef(obs: dict[str, Any] | None, mon: dict[str, Any], dex: Dex) -> bool:
    """Rule sand_spdef_boost: a Rock type in a sandstorm has x1.5 Special Defense (the engine's Battle.sand_spdef_boosted)."""
    return bool(obs and obs.get("weather") == "sandstorm" and _rule(obs, "sand_spdef_boost", False)
                and "Rock" in _types(mon, dex))


def _hp_frac(mon: dict[str, Any] | None) -> float:
    if not mon:
        return 1.0
    if mon.get("maxhp"):
        return max(0.0, float(mon.get("hp") or 0) / float(mon["maxhp"]))
    if "hpPct" in mon:
        return max(0.0, float(mon["hpPct"]) / 100.0)
    return 1.0


def _ability_blocks_move(obs: dict[str, Any], defender: dict[str, Any], mtype: str, dex: Dex | None = None) -> bool:
    ab = _ability(obs, defender, dex)
    if not ab or not mtype:
        return False
    if ab == "levitate" and mtype == "Ground":
        return True
    if ab == "flashfire" and mtype == "Fire":
        return True
    if ab == "voltabsorb" and mtype == "Electric":
        return True
    if ab == "waterabsorb" and mtype == "Water":
        return True
    return False


def _hook_base_power(obs: dict[str, Any], attacker: dict[str, Any], info: dict[str, Any]) -> int:
    """Base power of a move whose power the engine computes (0 in the data): 0 when the data's power stands."""
    if int(info.get("basePower") or 0) > 0:
        return 0
    mid = info.get("id")
    if mid == "return":
        return 102                                           # happiness 255 (sets are normalised to it)
    if mid in ("reversal", "flail"):
        r = max(int(48 * _hp_frac(attacker)), 1)
        return 200 if r < 2 else 150 if r < 5 else 100 if r < 10 else 80 if r < 17 else 40 if r < 33 else 20
    if mid == "present":
        return 52                                            # 40 / 80 / 120 at 40 / 30 / 10 %; the heal case is 0
    if mid == "hiddenpower":
        return 60 if _rule(obs, "hidden_power_power", "variable") == "fixed60" else 70
    return 0


def _pre_roll_damage(obs: dict[str, Any], attacker: dict[str, Any], defender: dict[str, Any],
                     info: dict[str, Any], dex: Dex, *, attacker_is_foe: bool) -> int | float:
    """Pre-roll damage (gen 3 skeleton). ``IMMUNE`` if the type cannot hit."""
    def_types = _types(defender, dex)
    mtype, cat = info["type"], info["category"]
    mid = info.get("id")
    if mid == "struggle" and _rule(obs, "struggle", "typeless") == "typeless":
        mtype = "???"
    if cat == "Status":
        return 0
    ignore = bool(info.get("ignore_immunity"))
    if def_types and mtype and mtype != "???" and dex.type_immune(mtype, def_types) and not ignore:
        return IMMUNE
    if _ability_blocks_move(obs, defender, mtype or "", dex):
        return IMMUNE
    if _ability(obs, defender, dex) == "wonderguard" and mtype and def_types:
        if dex.effectiveness(mtype, def_types) <= 0:
            return IMMUNE
    if info.get("damage") == "level":
        return _level(obs, attacker)
    if isinstance(info.get("damage"), int) and info["damage"] > 0:
        return int(info["damage"])
    # moves whose damage or power the engine sets in a hook (base power 0 in the data)
    if mid in FIXED_DAMAGE_IDS:
        def_hp = _our_hp(defender) if attacker_is_foe else _combat_foe_hp(defender, dex, obs)
        if mid == "psywave":
            return _level(obs, attacker)                     # mean of random(50, 151) / 100 x level
        if mid == "superfang":
            return max(1, (def_hp or 0) // 2)
        atk_hp = _combat_foe_hp(attacker, dex, obs) if attacker_is_foe else _our_hp(attacker)
        return max(0, (def_hp or 0) - (atk_hp or 0))       # Endeavor
    hook_bp = _hook_base_power(obs, attacker, info)
    if hook_bp:
        info = {**info, "basePower": hook_bp}
        if mid == "hiddenpower" and info.get("type") == "Normal":
            mtype = "???"                                    # a foe's Hidden Power: its type is not shown
    bp = int(info.get("basePower") or 0)
    if bp <= 0:
        return 0
    if mid == "knockoff" and _rule(obs, "knock_off_rule", "gen3") == "modern" and _rule(obs, "held_items", True):
        # modern Knock Off: x1.5 against a target that holds an item (the engine's chain_modify(1.5)); a foe whose item
        # is not known yet is assumed to hold one unless it is known to have lost it
        if defender.get("item") or (attacker_is_foe is False and not defender.get("lostItem")):
            bp = apply_modifier(bp, modifier_4096(1.5))
    hits = _hits_per_use(info)
    if hits != 1.0:
        bp = int(bp * hits)
    if info.get("charge"):
        # Two-turn move: half the damage per turn spent (Solar Beam is instant in sun).
        if not (info.get("id") == "solarbeam" and obs.get("weather") == "sunnyday"):
            bp = max(1, bp // 2)
    physical = cat == "Physical"
    ab_atk = _ability(obs, attacker, dex)
    if ab_atk in ("blaze", "overgrow", "swarm", "torrent") and _hp_frac(attacker) <= 1 / 3:
        pinch_type = {"blaze": "Fire", "overgrow": "Grass", "swarm": "Bug", "torrent": "Water"}[ab_atk]
        if mtype == pinch_type:
            bp = int(bp * 1.5)
    if _ability(obs, defender, dex) == "thickfat" and mtype in ("Fire", "Ice"):
        bp = max(1, bp // 2)
    attack = _attack_stat(attacker, physical, attacker_is_foe, dex, obs, mtype)
    defense = _defense_stat(defender, physical, not attacker_is_foe, dex, obs)
    if attack is None or defense is None:
        return 0
    defense = max(1, defense)
    if _rule(obs, "explosion_halves_defense", True) and mid in ("explosion", "selfdestruct"):
        defense = max(1, defense // 2)
    level = _level(obs, attacker)
    formula = _rule(obs, "damage_formula", "gen3")
    if formula in ("gen1", "gen2"):
        return _old_formula_damage(obs, attacker, defender, info, dex, bp, mtype, physical, level,
                                   attacker_is_foe, formula)
    base = (((2 * level) // 5 + 2) * bp * attack // defense) // 50
    if physical and attacker.get("status") == "brn" and ab_atk != "guts":
        base = base // 2
    screen = "reflect" if physical else "lightscreen"
    def_side = "me" if attacker_is_foe else "opp"
    vols = {v.get("id") for v in defender.get("volatiles") or [] if isinstance(v, dict)}
    if screen in ((obs.get(def_side) or {}).get("conditions") or {}) or screen in vols:   # (gen 1 pool: a volatile)
        base = base // 2
    weather = obs.get("weather")
    if weather and _rule(obs, "weather", "moves_and_abilities") != "none":
        if weather == "raindance":
            if mtype == "Water":
                base = int(base * 1.5)
            elif mtype == "Fire":
                base = base // 2
        elif weather == "sunnyday":
            if mtype == "Fire":
                base = int(base * 1.5)
            elif mtype == "Water":
                base = base // 2
    if physical and base == 0:
        base = 1
    base += 2
    if mtype and mtype != "???" and mtype in _types(attacker, dex):
        base = int(base * 1.5)
    if def_types and mtype and mtype != "???":
        eff = dex.effectiveness(mtype, def_types)
        if eff > 0:
            base <<= eff
        elif eff < 0:
            base >>= -eff
    return max(0, int(base))


_OLD_NEG = (100, 66, 50, 40, 33, 28, 25)          # gen 1-2 negative stat stages (x/100)
# gen 3 type items in the engine (engine/effects/items.py _type_boost)
_GEN3_TYPE_ITEMS = {"blackbelt": "Fighting", "blackglasses": "Dark", "hardstone": "Rock", "magnet": "Electric",
                    "mysticwater": "Water", "nevermeltice": "Ice", "softsand": "Ground", "charcoal": "Fire",
                    "miracleseed": "Grass"}
_GEN2_TYPE_ITEMS = {"blackbelt": "Fighting", "blackglasses": "Dark", "charcoal": "Fire", "dragonscale": "Dragon",
                    "hardstone": "Rock", "magnet": "Electric", "metalcoat": "Steel", "miracleseed": "Grass",
                    "mysticwater": "Water", "nevermeltice": "Ice", "pinkbow": "Normal", "polkadotbow": "Normal",
                    "poisonbarb": "Poison", "sharpbeak": "Flying", "silverpowder": "Bug", "softsand": "Ground",
                    "spelltag": "Ghost", "twistedspoon": "Psychic"}


def _old_stat(obs: dict[str, Any], mon: dict[str, Any], key: str, is_foe: bool, dex: Dex) -> int | None:
    """Gen 1-2 getStat from public information: x1.5 ... x4 / 66 ... 25 per cent stages, burn halving Attack,
    capped at 999 (the engine's ``Battle.old_stat``)."""
    if is_foe:
        v = _combat_foe_stat(mon, key, dex, obs)            # estimated, stages already applied
        if v is None:
            return None
    else:
        stats = mon.get("stats") or {}
        k = "spa" if key == "spd" and "spd" not in stats and "spa" in stats else key
        if k not in stats:
            return None
        raw, b = int(stats[k]), max(-6, min(6, int((mon.get("boosts") or {}).get(k, 0))))
        v = raw * (2 + b) // 2 if b >= 0 else raw * _OLD_NEG[-b] // 100
    if key == "atk" and mon.get("status") == "brn" and _ability(obs, mon, dex) != "guts":
        v //= 2
    v = max(1, min(999, int(v)))
    sp = mon.get("species")
    if _rule(obs, "held_items", True) and mon.get("item") == "thickclub" and key == "atk" and sp in ("cubone", "marowak"):
        v *= 2
    return v


def _old_formula_damage(obs: dict[str, Any], attacker: dict[str, Any], defender: dict[str, Any], info: dict[str, Any],
                        dex: Dex, bp: int, mtype: str, physical: bool, level: int, attacker_is_foe: bool,
                        formula: str) -> int:
    """Pre-roll, non-crit damage with Showdown's gen 1 / gen 2 getDamage (mirrors ``Battle._old_damage``)."""
    a_key, d_key = ("atk", "def") if physical else ("spa", "spd")
    attack = _old_stat(obs, attacker, a_key, attacker_is_foe, dex)
    defense = _old_stat(obs, defender, d_key, not attacker_is_foe, dex)
    if attack is None or defense is None:
        return 0
    if formula == "gen1":
        vols = {v.get("id") for v in defender.get("volatiles") or [] if isinstance(v, dict)}
        if ("reflect" if physical else "lightscreen") in vols:
            defense *= 2
    else:
        def_side = "me" if attacker_is_foe else "opp"
        if ("reflect" if physical else "lightscreen") in ((obs.get(def_side) or {}).get("conditions") or {}):
            defense *= 2
        if not physical and _sand_spdef(obs, defender, dex):
            defense = defense * 3 // 2
    if attack >= 256 or defense >= 256:
        attack, defense = max(1, (attack // 4) & 255), max(1, (defense // 4) & 255)
    if _rule(obs, "explosion_halves_defense", True) and info.get("id") in ("explosion", "selfdestruct") and physical:
        defense = max(1, defense // 2)
    damage = ((level * 2) // 5 + 2) * bp * attack // max(1, defense)
    def_types = _types(defender, dex)
    if formula == "gen1":
        damage = min(997, damage // 50) + 2
    else:
        damage //= 50
        item = attacker.get("item") if _rule(obs, "held_items", True) else None
        if item and _GEN2_TYPE_ITEMS.get(item) == mtype:
            damage = int(damage * 1.1)
        damage = max(1, min(997, damage)) + 2
        w = obs.get("weather")
        if (mtype == "Water" and w == "raindance") or (mtype == "Fire" and w == "sunnyday"):
            damage = damage * 3 // 2
        elif ((mtype == "Fire" or info.get("id") == "solarbeam") and w == "raindance") or \
                (mtype == "Water" and w == "sunnyday"):
            damage //= 2
    if mtype and mtype != "???" and mtype in _types(attacker, dex):
        damage += damage // 2
    if def_types and mtype and mtype != "???":
        if formula == "gen1":
            for t in def_types:
                e = dex.effectiveness(mtype, [t])
                damage = damage * 20 // 10 if e > 0 else damage * 5 // 10 if e < 0 else damage
        else:
            e = dex.effectiveness(mtype, def_types)
            damage = damage * (2 if e == 1 else 4) if e > 0 else damage // (2 if e == -1 else 4) if e < 0 else damage
    return max(0, int(damage))


def _accuracy_rule_mult(obs: dict[str, Any], accuracy) -> float:
    """Hit chance of a move's base accuracy under the accuracy rule (gen 1-2 roll out of 256)."""
    if accuracy is True or accuracy is None:
        return 1.0
    rule = _rule(obs, "accuracy_rule", "percent")
    if rule == "percent":
        return _accuracy_mult(accuracy)
    acc = max(1, min(255, int(accuracy) * 255 // 100))
    if rule == "gen2" and acc == 255:
        return 1.0
    return acc / 256.0


def _crit_multiplier(obs: dict[str, Any], attacker: dict[str, Any], info: dict[str, Any], dex: Dex) -> float:
    mid = info.get("id")
    high = bool(mid and mid in dex.moves and dex.moves[mid].crit_ratio >= 2)
    rule = _rule(obs, "crit_rule", "gen3")
    if rule == "gen1":
        spe = 0
        sid = attacker.get("species")
        if sid and sid in dex.species:
            spe = dex.species[sid].base_stats["spe"]
        num = min(255, max(1, (spe // 2) * 2))
        num = min(255, max(1, num * 4)) if high else num // 2
        p = num / 256.0
        level = _level(obs, attacker)
        return (1 - p) + p * ((2 * level + 5) / (level + 5))
    if rule == "gen2":
        p = (64 if high else 17) / 256.0
        return (1 - p) + p * 2.0
    p = 0.125 if high else 0.0625
    return (1 - p) + p * 2.0


def _hit(obs: dict[str, Any], attacker: dict[str, Any], defender: dict[str, Any],
         info: dict[str, Any], dex: Dex, *, attacker_is_foe: bool) -> tuple[float, int, float]:
    """(expected damage, pre-roll base, accuracy multiplier). expected may be IMMUNE."""
    raw = _pre_roll_damage(obs, attacker, defender, info, dex, attacker_is_foe=attacker_is_foe)
    if raw == IMMUNE:
        return IMMUNE, 0, 0.0
    acc = _accuracy_rule_mult(obs, info.get("accuracy", True))
    base = int(raw)
    if _is_fixed(info):
        return float(base) * acc, FixedBase(base), acc
    expected = _roll_mean(base) * acc * _crit_multiplier(obs, attacker, info, dex)
    return expected, base, acc


def expected_damage(obs: dict[str, Any], move_view: dict[str, Any] | None,
                    dex: Dex, move_id: str | None = None) -> float:
    """Expected HP damage of one of our damaging moves, from public info only."""
    me, foe = active(obs.get("me") or {}), active(obs.get("opp") or {})
    info = _move_info(dex, move_view, move_id, obs)
    if me is None or foe is None or info is None:
        return 0.0
    if not foe.get("revealed"):
        return 0.0
    exp, _, _ = _hit(obs, me, foe, info, dex, attacker_is_foe=False)
    return exp


def matchup(our_types: list[str], foe_types: list[str], dex: Dex) -> float:
    """How good our types are vs theirs: our best effectiveness minus theirs."""
    if not our_types or not foe_types:
        return 0.0

    def best_stage(atk_types: list[str], def_types: list[str]) -> float:
        best = -2.0
        for t in atk_types:
            if dex.type_immune(t, def_types):
                stage = -2.0
            else:
                stage = float(dex.effectiveness(t, def_types))
            if stage > best:
                best = stage
        return best

    return best_stage(our_types, foe_types) - best_stage(foe_types, our_types)


def _stab_infos(types: list[str], bp: int = THREAT_STAB_BP) -> list[dict[str, Any]]:
    infos = []
    for t in types:
        cat = "Physical" if t in PHYSICAL_TYPES else "Special"
        infos.append({
            "id": None, "type": t, "category": cat, "basePower": bp,
            "accuracy": True, "damage": None, "status": None, "priority": 0,
            "boosts": None, "heal": None, "selfdestruct": None, "ignore_immunity": None,
        })
    return infos


def _known_foe_move_ids(foe: dict[str, Any], dex: Dex) -> list[str]:
    out: list[str] = []
    for mv in foe.get("moves") or []:
        mid = mv.get("id") if isinstance(mv, dict) else mv
        if mid in dex.moves:
            out.append(mid)
    if out:
        return out
    by_name = None
    for name in foe.get("revealedMoves") or []:
        if name in dex.moves:
            out.append(name)
            continue
        if by_name is None:
            by_name = {m.name: m.id for m in dex.moves.values()}
        mid = by_name.get(name)
        if mid:
            out.append(mid)
    return out


def _move_infos_for(mon: dict[str, Any], dex: Dex, *, is_foe: bool, obs: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    infos: list[dict[str, Any]] = []
    if is_foe:
        for mid in _known_foe_move_ids(mon, dex):
            info = _move_info(dex, None, mid, obs)
            if info:
                infos.append(info)
        # Only a subset of their moves is known (no open_info "moves" and
        # fewer than four revealed): assume an unrevealed STAB attack too,
        # weaker the more of their set we have already seen.
        all_known = bool(mon.get("moves")) or len(infos) >= 4
        if not all_known:
            known = len(infos)
            bp = int(THREAT_STAB_BP * (1.0 - 0.22 * known))
            infos.extend(_stab_infos(_types(mon, dex), max(40, bp)))
    else:
        for view in mon.get("moves") or []:
            info = _move_info(dex, view, view.get("id") if isinstance(view, dict) else None, obs)
            if info:
                infos.append(info)
    if not infos:
        infos = _stab_infos(_types(mon, dex))
    return infos


def _best_hit(obs: dict[str, Any], attacker: dict[str, Any], defender: dict[str, Any],
              dex: Dex, *, attacker_is_foe: bool) -> tuple[float, int, float]:
    """Best damaging hit (expected, pre-roll, acc). Immune moves count as 0, not IMMUNE.

    Recharge moves are valued at half (two turns per use) so they do not
    dominate the race estimate.
    """
    return _best_hit_excluding(obs, attacker, defender, dex, attacker_is_foe=attacker_is_foe)


# Best-hit results within one pick / score_legal_actions call, where the same attacker / defender pairs are scored
# again for every legal action. Only valid while the observation is not modified (score.py never writes to it); the
# entry holds the objects themselves, so an id can not be reused by a different dict while the entry is alive.
_HIT_CACHE: dict[tuple, tuple] | None = None


class _hit_scope:
    """Turn the best-hit cache on for the outermost scoring call; nested calls share it."""

    def __enter__(self) -> None:
        global _HIT_CACHE
        self.outer = _HIT_CACHE is None
        if self.outer:
            _HIT_CACHE = {}

    def __exit__(self, *exc: Any) -> None:
        global _HIT_CACHE
        if self.outer:
            _HIT_CACHE = None


def _best_hit_excluding(obs: dict[str, Any], attacker: dict[str, Any], defender: dict[str, Any],
                        dex: Dex, *, attacker_is_foe: bool = False,
                        exclude_recharge: bool = False) -> tuple[float, int, float]:
    cache = _HIT_CACHE
    if cache is not None:
        key = (id(obs), id(attacker), id(defender), id(dex), attacker_is_foe, exclude_recharge)
        hit = cache.get(key)
        if hit is not None and hit[0] is obs and hit[1] is attacker and hit[2] is defender:
            return hit[3]
        result = _best_hit_uncached(obs, attacker, defender, dex, attacker_is_foe, exclude_recharge)
        cache[key] = (obs, attacker, defender, result)
        return result
    return _best_hit_uncached(obs, attacker, defender, dex, attacker_is_foe, exclude_recharge)


def _best_hit_uncached(obs: dict[str, Any], attacker: dict[str, Any], defender: dict[str, Any],
                       dex: Dex, attacker_is_foe: bool, exclude_recharge: bool) -> tuple[float, int, float]:
    best_exp, best_base, best_acc = 0.0, 0, 1.0
    for info in _move_infos_for(attacker, dex, is_foe=attacker_is_foe, obs=obs):
        if exclude_recharge and info.get("recharge"):
            continue
        exp, base, acc = _hit(obs, attacker, defender, info, dex, attacker_is_foe=attacker_is_foe)
        if exp == IMMUNE:
            continue
        if info.get("recharge") and not exclude_recharge:
            exp *= 0.5
        if exp > best_exp:
            best_exp, best_base, best_acc = exp, base, acc
    return best_exp, best_base, best_acc


def _speed(mon: dict[str, Any], dex: Dex, is_foe: bool, obs: dict[str, Any] | None = None) -> int | None:
    if is_foe:
        spe = _combat_foe_stat(mon, "spe", dex, obs)
    elif mon.get("stats"):
        spe = our_staged_stat(mon, "spe")
    else:
        return None
    if spe is None:
        return None
    ab = _ability(obs, mon, dex)
    weather = (obs or {}).get("weather")
    if weather == "sunnyday" and ab == "chlorophyll":
        spe *= 2
    if weather == "raindance" and ab == "swiftswim":
        spe *= 2
    if mon.get("status") == "par":
        if _rule(obs, "paralysis_speed", "quarter") == "half":
            spe = max(1, spe // 2)
        else:
            spe = max(1, spe // 4)
    return spe


def _first_prob(me: dict[str, Any], foe: dict[str, Any], dex: Dex, our_priority: int,
                obs: dict[str, Any] | None = None) -> float:
    """Probability we act before the foe (speed ties are a coin flip)."""
    if our_priority > 0:
        return 1.0
    if our_priority < 0:
        return 0.0
    ours, theirs = _speed(me, dex, False, obs), _speed(foe, dex, True, obs)
    if ours is None or theirs is None:
        return 0.5
    if ours == theirs:
        return 0.5
    # The foe speed is an estimate: treat near-ties as uncertain.
    gap = (ours - theirs) / max(1.0, float(theirs))
    if abs(gap) < 0.04:
        return 0.5 + 6.0 * gap
    return 1.0 if ours > theirs else 0.0


def _we_move_first(me: dict[str, Any], foe: dict[str, Any], dex: Dex, our_priority: int,
                   obs: dict[str, Any] | None = None) -> bool:
    return _first_prob(me, foe, dex, our_priority, obs) > 0.5


def _foe_act_prob(foe: dict[str, Any], obs: dict[str, Any] | None) -> float:
    """Chance the foe gets to use a damaging move this turn."""
    vols = {v.get("id") for v in foe.get("volatiles") or [] if isinstance(v, dict)}
    if "mustrecharge" in vols:
        return 0.0
    st = foe.get("status")
    if st == "frz":
        rule = _rule(obs, "freeze_rule", "thaw_20")
        return 0.2 if rule == "thaw_20" else 0.1 if rule == "thaw_10" else 0.0
    if st == "slp":
        rule = _rule(obs, "sleep_rule", "gen3")
        return 0.35 if rule == "gen3" else 0.2
    if st == "par":
        return 0.75
    return 1.0


def _status_chip(mon: dict[str, Any] | None, maxhp: int, obs: dict[str, Any] | None) -> float:
    if not mon or maxhp <= 0:
        return 0.0
    st = mon.get("status")
    if st == "brn":
        den = 8 if _rule(obs, "burn_damage", "eighth") == "eighth" else 16
        return maxhp / den
    if st == "psn":
        den = 8 if _rule(obs, "poison_damage", "eighth") == "eighth" else 16
        return maxhp / den
    if st == "tox":
        return maxhp / 16.0
    return 0.0


def _sand_chip(mon: dict[str, Any] | None, maxhp: int, obs: dict[str, Any] | None, dex: Dex) -> float:
    if not mon or (obs or {}).get("weather") != "sandstorm":
        return 0.0
    if _rule(obs, "weather", "moves_and_abilities") == "none":
        return 0.0
    types = _types(mon, dex)
    if any(t in types for t in ("Rock", "Ground", "Steel")):
        return 0.0
    den = 8 if _rule(obs, "sandstorm_damage", "sixteenth") == "eighth" else 16
    return maxhp / den


def _spike_chip(obs: dict[str, Any], mon: dict[str, Any], dex: Dex, side_key: str = "me") -> float:
    if int(_rule(obs, "spikes_layers", 3) or 0) <= 0:
        return 0.0
    spikes = ((obs.get(side_key) or {}).get("conditions") or {}).get("spikes")
    if not spikes:
        return 0.0
    if "Flying" in _types(mon, dex) or _ability(obs, mon, dex) == "levitate":
        return 0.0
    layers = int(spikes.get("layers") or 1)
    maxhp = int(mon.get("maxhp") or 0)
    if maxhp <= 0:
        return 0.0
    frac = {1: 8, 2: 6, 3: 4}.get(min(layers, 3), 8)
    if _rule(obs, "spikes_damage", "fixed") == "type_scaled":
        types = _types(mon, dex)
        if types and not dex.type_immune("Ground", types):
            return maxhp / frac * 2.0 ** dex.effectiveness("Ground", types)    # layer fraction x Ground effectiveness
    return maxhp / frac


def _foe_has_status(obs: dict[str, Any], status: str) -> bool:
    """A foe has ``status`` (for the clauses: a sleep of its own, from Rest, does not count)."""
    for p in (obs.get("opp") or {}).get("team") or []:
        if p.get("status") == status and not p.get("fainted") and not (status == "slp" and p.get("sleepSelf")):
            return True
    return False


def _leftovers_heal(obs: dict[str, Any], mon: dict[str, Any] | None, maxhp: int | None = None) -> float:
    if not mon or not _rule(obs, "held_items", True):
        return 0.0
    if mon.get("item") != "leftovers":
        return 0.0
    maxhp = int(maxhp or mon.get("maxhp") or 0)
    return maxhp / 16.0 if maxhp else 0.0


# ---------------------------------------------------------------------------
# Action scores
# ---------------------------------------------------------------------------

def score_move(obs: dict[str, Any], action: Action, request: Request,
               dex: Dex, mode: Mode) -> float:
    """Score a ``kind=="move"`` (including Struggle)."""
    view = our_move_view(obs, action)
    mid = action.move_id or (view or {}).get("id")
    info = _move_info(dex, view, mid, obs)
    dmg = expected_damage(obs, view, dex, move_id=mid)
    if dmg == IMMUNE:
        return IMMUNE
    if mode == "maxdamage":
        return dmg

    me, foe = active(obs.get("me") or {}), active(obs.get("opp") or {})
    if me is None or info is None:
        return dmg
    if foe is None or not foe.get("revealed"):
        return dmg
    return _greedy_move_score(obs, me, foe, info, dex, longterm=(mode == "greedy_lt"))


# ---------------------------------------------------------------------------
# Greedy: one-turn outcome + 1v1 damage race, all in health-bar units
# ---------------------------------------------------------------------------

def _ceil_div(a: float, b: float) -> int:
    if b <= 0:
        return 99
    return max(1, int(-(-a // b)))


def _race_margin(our_hp: float, our_dmg: float, their_hp: float, their_dmg: float, first: bool,
                 our_chip: float = 0.0, their_chip: float = 0.0) -> float:
    """Turns of margin in the 1v1 race (+ we KO first). Expected damage per turn.

    ``*_chip`` is net residual damage per turn on that side (status, sand,
    minus Leftovers) and speeds up the other side's clock.
    """
    us_per = our_dmg + max(0.0, their_chip)
    them_per = their_dmg + max(0.0, our_chip)
    if our_hp <= 0:
        return -RACE_CAP
    if their_hp <= 0:
        return RACE_CAP
    if us_per <= 0 and them_per <= 0:
        return 0.0
    if us_per <= 0:
        return -RACE_CAP
    if them_per <= 0:
        return RACE_CAP
    t_us = _ceil_div(their_hp, us_per)
    t_them = _ceil_div(our_hp, them_per)
    m = float(t_them - t_us)
    if m == 0:
        m = 0.5 if first else -0.5
    return max(-RACE_CAP, min(RACE_CAP, m))


def _net_chip(obs: dict[str, Any], mon: dict[str, Any], maxhp: int, dex: Dex) -> float:
    return _status_chip(mon, maxhp, obs) + _sand_chip(mon, maxhp, obs, dex) - _leftovers_heal(obs, mon, maxhp)


def _is_fixed(info: dict[str, Any]) -> bool:
    return info.get("damage") == "level" or (isinstance(info.get("damage"), int) and info["damage"] > 0) \
        or info.get("id") in FIXED_DAMAGE_IDS


def _p_ko(info: dict[str, Any], base: int, acc: float, hp: int | None) -> float:
    """KO chance of a hit with pre-roll ``base`` (a FixedBase from _hit / _best_hit carries its own fixedness)."""
    if hp is None or base <= 0:
        return 0.0
    if _is_fixed(info) or isinstance(base, FixedBase):
        return acc if base >= hp else 0.0
    return acc * _roll_ko_frac(base, hp)


def _status_blocked(obs: dict[str, Any], foe: dict[str, Any], info: dict[str, Any], dex: Dex) -> bool:
    st = info.get("status")
    if not st or foe.get("status"):
        return True
    types = _types(foe, dex)
    if types and dex.status_immune_by_type(st, types):
        return True
    if types and info.get("ignore_immunity") is False and info.get("type") and \
            dex.type_immune(info["type"], types):
        return True     # Thunder Wave on a Ground type, Glare on a Ghost: the move's own type cannot touch it
    if types and _rule(obs, "status_immunities", "gen3") == "modern" and (
            (st == "par" and "Electric" in types) or (info.get("powder") and "Grass" in types)):
        return True     # gen 6-7: Electric types cannot be paralysed; powder moves fail against Grass types
    if st == "slp" and _rule(obs, "sleep_clause", True) and _foe_has_status(obs, "slp"):
        return True
    if st == "frz" and _rule(obs, "freeze_clause", True) and _foe_has_status(obs, "frz"):
        return True
    same = _rule(obs, "same_type_status", "none")
    if info.get("category") != "Status" and info.get("type") in types and ((same == "par_brn_frz" and st in ("par", "brn", "frz"))
                                      or (same == "brn_frz" and st in ("brn", "frz"))):
        return True
    ab = _ability(obs, foe, dex)
    if ab == "insomnia" and st == "slp":
        return True
    if ab == "immunity" and st in ("psn", "tox"):
        return True
    if ab == "limber" and st == "par":
        return True
    if ab == "waterveil" and st == "brn":
        return True
    if "substitute" in {v.get("id") for v in foe.get("volatiles") or []} and (
            _rule(obs, "substitute_rule", "gen3") != "gen1" or st in ("psn", "tox")):
        return True     # a gen 1 Substitute only blocks poison
    return False


# ---------------------------------------------------------------------------
# A1 (mode "greedy_lt"): long-term value terms for moves Greedy scores as zero (README section 16, A1).
# The constants are first guesses, tuned only offline (scripts/a1_offline.py). They apply only in greedy_lt, so plain
# Greedy, the search's rollouts and every reference result are unchanged.
# ---------------------------------------------------------------------------
# Frozen Nov 9 from scripts/a1_tune.py (tuning seed block 9,500,000, 300 pairs per configuration against plain Greedy):
# the best row was Substitute 20 / Hazard 25 / Curse 20 (53.6%); the untuned first guesses scored 52.9%. The grid is flat
# within its interval, so the smaller Substitute and Curse values were chosen as well: they also cut the over-picking.
W_HAZARD = 25.0     # Spikes: a full set of layers against a full foe bench (scaled by the bench and the layers left)
W_CLEAR = 15.0      # Rapid Spin: clearing our own hazards (not in the grid)
W_SUBST = 20.0      # Substitute while it is safe to take the hits
W_CURSE = 20.0      # Curse (not a Ghost): the Attack and Defence stage gain
W_DRUM = 120.0      # Belly Drum: the Attack gain, which must pay for half our HP (W_TAKEN * 0.5) (not in the grid)
W_LEECH = 30.0      # Leech Seed against a long race (not in the grid)
W_EXPLODE = 25.0    # extra cost of Explosion / Self-Destruct, which plain Greedy over-picks (not in the grid)


def _layers(side: dict[str, Any], name: str) -> int:
    """Hazard layers of one side's public conditions ({name: {layers, ...}})."""
    entry = (side.get("conditions") or {}).get(name)
    if isinstance(entry, dict):
        return int(entry.get("layers", 1))
    return 1 if entry else 0


def _bench_alive(side: dict[str, Any] | None) -> int:
    """Living Pokemon of one side that are not active (an unrevealed foe counts as alive: it is not known otherwise)."""
    return sum(1 for p in (side or {}).get("team") or [] if not p.get("fainted") and not p.get("isActive"))


def _has_vol(mon: dict[str, Any], vid: str) -> bool:
    return any(isinstance(v, dict) and v.get("id") == vid for v in mon.get("volatiles") or [])


def _longterm_bonus(obs: dict[str, Any], me: dict[str, Any], foe: dict[str, Any], info: dict[str, Any], dex: Dex, *,
                    our_hp: float, our_max: int, foe_hp: int, taken_frac: float, p_die: float, p_we_act: float,
                    can_ko_now: bool, best_exp: float) -> float:
    mid = info.get("id")
    safe = p_die < 0.15 and taken_frac * 2.0 < our_hp / our_max and not can_ko_now
    calm = max(0.0, 1.0 - 2.0 * taken_frac)
    if mid == "spikes":
        layers, bench = _layers(obs.get("opp") or {}, "spikes"), _bench_alive(obs.get("opp"))
        if not safe or layers >= 3 or bench == 0:
            return 0.0
        return W_HAZARD * (bench / 5.0) * (1.0 - layers / 3.0) * p_we_act
    if mid == "rapidspin":
        layers = _layers(obs.get("me") or {}, "spikes")
        return W_CLEAR * (layers / 3.0) * p_we_act if layers else 0.0
    if mid == "substitute":
        if not safe or _has_vol(me, "substitute") or our_hp / our_max < 0.3:
            return 0.0
        return W_SUBST * calm
    if mid == "curse":
        if not safe or "Ghost" in _types(me, dex):          # a Ghost's Curse costs HP instead
            return 0.0
        return W_CURSE * calm
    if mid == "bellydrum":
        if not safe or our_hp / our_max <= 0.6:
            return 0.0
        return W_DRUM * calm
    if mid == "leechseed":
        if not safe or "Grass" in _types(foe, dex) or _has_vol(foe, "leechseed"):
            return 0.0
        long_race = _ceil_div(foe_hp, max(best_exp, 1e-6)) >= 3
        return W_LEECH * p_we_act if long_race else 0.0
    if mid in ("explosion", "selfdestruct"):
        return -W_EXPLODE * p_we_act
    return 0.0


def _greedy_move_score(obs: dict[str, Any], me: dict[str, Any], foe: dict[str, Any],
                       info: dict[str, Any], dex: Dex, longterm: bool = False) -> float:
    our_hp = _our_hp(me) or 0
    our_max = int(me.get("maxhp") or our_hp or 1)
    foe_hp = _combat_foe_hp(foe, dex, obs) or 1
    foe_max = _combat_foe_stat(foe, "hp", dex, obs) or foe_hp or 1

    exp, base, acc = _hit(obs, me, foe, info, dex, attacker_is_foe=False)
    if exp == IMMUNE:
        return IMMUNE
    act = _foe_act_prob(foe, obs)
    if info.get("id") == "focuspunch":
        # Fails if we are hit before moving: only worth it when the foe likely cannot act.
        acc *= max(0.05, 1.0 - act)
        exp *= max(0.05, 1.0 - act)
    # asleep: a move that needs us awake only happens if we wake; Sleep Talk calls one of our other moves
    wake = 1.0
    if me.get("status") == "slp":
        mv = dex.moves.get(info.get("id") or "")
        if info.get("id") == "sleeptalk":
            exp, p_ko_talk = _sleep_talk_hit(obs, me, foe, dex, foe_hp)
        elif mv is not None and not mv.sleep_usable:
            wake = WAKE_CHANCE
            exp *= wake
            acc *= wake
    p_ko = _p_ko(info, base, acc, foe_hp)
    if me.get("status") == "slp" and info.get("id") == "sleeptalk":
        p_ko = p_ko_talk
    threat_exp, threat_base, threat_acc = _best_hit(obs, foe, me, dex, attacker_is_foe=True)
    threat_exp *= act
    threat_acc *= act
    p_die = threat_acc * _roll_ko_frac(threat_base, our_hp) if our_hp > 0 else 1.0
    pf = _first_prob(me, foe, dex, int(info.get("priority") or 0), obs)

    # Expected: if we go first they only act when not KOed; else we only act if we live.
    p_we_act = pf * 1.0 + (1.0 - pf) * (1.0 - p_die)
    p_they_act = pf * (1.0 - p_ko) + (1.0 - pf) * 1.0
    # Damage past the foe's remaining HP is worthless (no overkill credit).
    dmg_frac = min(exp, float(foe_hp)) / foe_max
    taken_frac = min(1.0, threat_exp / our_max)

    score = W_DMG * dmg_frac * p_we_act
    score += W_KO * p_ko * p_we_act
    score -= W_TAKEN * taken_frac * p_they_act
    score -= W_DEATH * p_die * p_they_act

    # Recoil (Double-Edge ...) costs us HP; drain (Giga Drain) gives some back.
    dealt = min(exp, float(foe_hp))                      # recoil and drain follow the damage actually dealt
    rec = info.get("recoil")
    if rec and isinstance(rec, (tuple, list)) and len(rec) == 2 and rec[1]:
        score -= W_TAKEN * min(1.0, dealt * rec[0] / rec[1] / our_max) * p_we_act
    drn = info.get("drain")
    if drn and isinstance(drn, (tuple, list)) and len(drn) == 2 and drn[1]:
        heal = min(dealt * drn[0] / drn[1], max(0.0, our_max - our_hp))
        score += 0.5 * W_TAKEN * min(1.0, heal / our_max) * p_we_act

    # Hyper Beam: the recharge turn is a free turn for the foe (unless the KO
    # skips it under the gen 1 rule). Charge the next turn's exchange.
    if info.get("recharge"):
        skip = 0.0
        if not _rule(obs, "hyper_beam_recharge_on_ko", True):
            skip = p_ko
        best_alt, _, _ = _best_hit_excluding(obs, me, foe, dex, exclude_recharge=True)
        lost = W_TAKEN * taken_frac + W_DMG * min(best_alt, float(foe_hp)) / foe_max
        score -= (1.0 - skip) * lost * W_RECHARGE

    # Race from next turn on, with our best attack, after this turn's exchange.
    best_exp, _, _ = _best_hit(obs, me, foe, dex, attacker_is_foe=False)
    best_first = _we_move_first(me, foe, dex, 0, obs)
    our_after = our_hp - threat_exp * p_they_act
    foe_after = foe_hp - exp * p_we_act
    margin = _race_margin(our_after, best_exp, foe_after, threat_exp, best_first,
                          _net_chip(obs, me, our_max, dex), _net_chip(obs, foe, foe_max, dex))
    score += W_RACE * margin
    can_ko_now = _p_ko({}, *_best_base(obs, me, foe, dex), foe_hp) >= 0.5 if best_exp > 0 else False

    mid = info.get("id")
    cat_status = info.get("category") == "Status"

    # Self-KO moves: we lose our active, valued by its remaining health bar.
    if info.get("selfdestruct"):
        score -= W_SELF_KO * (our_hp / our_max)

    # Fresh status when we cannot simply KO.
    st = info.get("status")
    if st in ("slp", "par", "brn", "tox", "psn", "frz") and not _status_blocked(obs, foe, info, dex):
        acc_s = _accuracy_rule_mult(obs, info.get("accuracy", True))
        mult = 1.0
        if st == "slp":
            mult = 1.6
        elif st == "par":
            mult = 1.5 if not best_first else 0.7
        elif st == "brn":
            threat_phys = _threat_is_physical(obs, foe, me, dex)
            mult = 1.3 if threat_phys else 0.5
        elif st in ("tox", "psn"):
            long_race = _ceil_div(foe_hp, max(best_exp, 1e-6)) >= 3
            mult = 1.0 if long_race else 0.45
        if can_ko_now:
            mult *= 0.2
        if cat_status:
            score += W_STATUS * acc_s * mult * wake
        else:
            score += 0.35 * W_STATUS * acc_s * mult * wake    # secondary chance moves already score damage

    if cat_status and not st:
        boosts = info.get("boosts") or {}
        raises = [s for s in ("atk", "spa", "spe", "def", "spd") if int(boosts.get(s, 0) or 0) > 0] \
            if info.get("target") == "self" else []          # Swagger's +2 goes to the foe
        safe = p_die < 0.15 and taken_frac * 2.0 < (our_hp / our_max)
        if raises and safe and not can_ko_now:
            cur = max(int((me.get("boosts") or {}).get(s, 0)) for s in raises)
            useful = any(_boost_matters(obs, me, s, dex) for s in raises)
            if useful:
                score += W_SETUP * max(0.0, 1.0 - 2.0 * taken_frac) * (0.4 if cur >= 2 else 1.0) * wake
        pending_wish = mid == "wish" and bool((obs.get("me") or {}).get("wish"))
        if (mid in HEAL_MOVES or info.get("heal")) and our_max and not pending_wish:
            missing = 1.0 - our_hp / our_max
            if missing > 0.3 and p_die < 0.3 and taken_frac < 0.5:
                gain = min(missing, 0.5 if mid != "rest" else missing)
                penalty = 0.6 if mid == "rest" else 1.0
                score += W_HEAL * gain * penalty * max(0.0, 1.0 - taken_frac / max(gain, 1e-6) * 0.5) * wake

    if longterm:                                         # A1: the long-term terms (mode greedy_lt only)
        score += _longterm_bonus(obs, me, foe, info, dex, our_hp=our_hp, our_max=our_max, foe_hp=foe_hp,
                                 taken_frac=taken_frac, p_die=p_die, p_we_act=p_we_act, can_ko_now=can_ko_now,
                                 best_exp=best_exp)
    score += W_TYPE * matchup(_types(me, dex), _types(foe, dex), dex)
    return score


def _sleep_talk_hit(obs: dict[str, Any], me: dict[str, Any], foe: dict[str, Any], dex: Dex,
                    foe_hp: int) -> tuple[float, float]:
    """(expected damage, KO chance) of Sleep Talk: one of our other callable moves, each equally likely."""
    exps, kos = [], []
    for view in me.get("moves") or []:
        mid = view.get("id") if isinstance(view, dict) else view
        mv = dex.moves.get(mid or "")
        if mv is None or mid == "sleeptalk" or mv.has_flag("charge") or mv.has_flag("nosleeptalk"):
            continue
        info = _move_info(dex, view if isinstance(view, dict) else None, mid, obs)
        exp, base, acc = _hit(obs, me, foe, info, dex, attacker_is_foe=False) if info else (0.0, 0, 0.0)
        if exp == IMMUNE:
            exp, base, acc = 0.0, 0, 0.0
        exps.append(exp)
        kos.append(_p_ko(info or {}, base, acc, foe_hp))
    if not exps:
        return 0.0, 0.0
    return sum(exps) / len(exps), sum(kos) / len(kos)


def _best_base(obs: dict[str, Any], me: dict[str, Any], foe: dict[str, Any], dex: Dex) -> tuple[int, float]:
    _, base, acc = _best_hit(obs, me, foe, dex, attacker_is_foe=False)
    return base, acc


def _threat_is_physical(obs: dict[str, Any], foe: dict[str, Any], me: dict[str, Any], dex: Dex) -> bool:
    best, best_phys = 0.0, True
    for info in _move_infos_for(foe, dex, is_foe=True, obs=obs):
        exp, _, _ = _hit(obs, foe, me, info, dex, attacker_is_foe=True)
        if exp != IMMUNE and exp > best:
            best, best_phys = exp, info.get("category") == "Physical"
    return best_phys


def _boost_matters(obs: dict[str, Any], me: dict[str, Any], stat: str, dex: Dex) -> bool:
    """Only boost a stat our moveset uses (Swords Dance on a special attacker is wasted)."""
    if stat in ("def", "spd", "spe"):
        return True
    for view in me.get("moves") or []:
        cat = (view or {}).get("category")
        if stat == "atk" and cat == "Physical":
            return True
        if stat == "spa" and cat == "Special":
            return True
    return False


def score_switch(obs: dict[str, Any], action: Action, request: Request,
                 dex: Dex, mode: Mode) -> float:
    """Score switching to ``action.index``."""
    incoming = pokemon_at(obs.get("me") or {}, action.index)
    if incoming is None or incoming.get("fainted"):
        return IMMUNE
    forced = request.kind in ("switch", "preview")
    if mode == "maxdamage" and not forced:
        return -1e6
    in_hp = _our_hp(incoming) or 0
    in_max = int(incoming.get("maxhp") or in_hp or 1)
    hp_frac = in_hp / in_max
    revealed_foes = [p for p in (obs.get("opp") or {}).get("team") or []
                     if p.get("revealed") and not p.get("fainted")]
    foe = active(obs.get("opp") or {})
    if request.kind == "preview":
        if not revealed_foes:
            return 10.0 * hp_frac
        parts = []
        for f in revealed_foes:
            parts.append(_switch_value(obs, incoming, f, dex, free_hit=False))
        return sum(parts) / len(parts) + 10.0 * hp_frac
    if foe is None or not foe.get("revealed"):
        return 10.0 * hp_frac
    score = _switch_value(obs, incoming, foe, dex, free_hit=not forced)
    if not forced:
        healthy_bench = sum(1 for p in (obs.get("me") or {}).get("team") or []
                            if not p.get("fainted") and not p.get("isActive"))
        # Independent sampling draws team_size 1-6; a thin bench makes a
        # switch cheaper (you have to use who you have) and a deep one keeps
        # the original tempo cost.
        score -= W_SWITCH * min(1.0, 0.40 + 0.20 * healthy_bench)
        # Staying in while already ahead in the race is almost always right:
        # a switch hands the foe a free hit and resets our tempo.
        cur = active(obs.get("me") or {})
        if cur is not None:
            cur_margin = _stay_margin(obs, cur, foe, dex)
            if cur_margin > 0:
                score -= W_SWITCH_WINNING * min(RACE_CAP, cur_margin)
    score -= W_TAKEN * min(1.0, _spike_chip(obs, incoming, dex, "me") / in_max)
    return score


def _stay_margin(obs: dict[str, Any], me: dict[str, Any], foe: dict[str, Any], dex: Dex) -> float:
    our_hp = _our_hp(me) or 0
    our_max = int(me.get("maxhp") or our_hp or 1)
    foe_hp = _combat_foe_hp(foe, dex, obs) or 1
    foe_max = _combat_foe_stat(foe, "hp", dex, obs) or foe_hp or 1
    their_exp, _, _ = _best_hit(obs, foe, me, dex, attacker_is_foe=True)
    their_exp *= _foe_act_prob(foe, obs)
    our_exp, _, _ = _best_hit(obs, me, foe, dex, attacker_is_foe=False)
    first = _we_move_first(me, foe, dex, 0, obs)
    return _race_margin(our_hp, our_exp, foe_hp, their_exp, first,
                        _net_chip(obs, me, our_max, dex), _net_chip(obs, foe, foe_max, dex))


def _predicted_foe_move(obs: dict[str, Any], foe: dict[str, Any], target: dict[str, Any],
                        dex: Dex) -> dict[str, Any] | None:
    """The move the foe most likely picks against ``target`` (its best hit there)."""
    best, best_info = -1.0, None
    for info in _move_infos_for(foe, dex, is_foe=True, obs=obs):
        exp, _, _ = _hit(obs, foe, target, info, dex, attacker_is_foe=True)
        if exp != IMMUNE and exp > best:
            best, best_info = exp, info
    return best_info


def _switch_value(obs: dict[str, Any], incoming: dict[str, Any], foe: dict[str, Any], dex: Dex,
                  *, free_hit: bool) -> float:
    in_hp = _our_hp(incoming) or 0
    in_max = int(incoming.get("maxhp") or in_hp or 1)
    foe_hp = _combat_foe_hp(foe, dex, obs) or 1
    foe_max = _combat_foe_stat(foe, "hp", dex, obs) or foe_hp or 1
    their_exp, their_base, their_acc = _best_hit(obs, foe, incoming, dex, attacker_is_foe=True)
    our_exp, _, _ = _best_hit(obs, incoming, foe, dex, attacker_is_foe=False)
    first = _we_move_first(incoming, foe, dex, 0, obs)
    score = 0.0
    hp_after = in_hp
    if free_hit:
        act = _foe_act_prob(foe, obs)
        # The foe chooses its move against our *current* active; the switch-in
        # eats that move, not its best move against the switch-in. Blend the
        # prediction with the worst case so a wrong read is not fatal.
        pred_exp, pred_base, pred_acc = their_exp, their_base, their_acc
        cur = active(obs.get("me") or {})
        if cur is not None and cur is not incoming:
            pinfo = _predicted_foe_move(obs, foe, cur, dex)
            if pinfo is not None:
                e, b, a = _hit(obs, foe, incoming, pinfo, dex, attacker_is_foe=True)
                if e == IMMUNE:
                    e, b, a = 0.0, 0, 0.0
                pred_exp, pred_base, pred_acc = e, b, a
        w = W_PREDICT
        hit_exp = act * (w * pred_exp + (1.0 - w) * their_exp)
        p_die_pred = pred_acc * _roll_ko_frac(pred_base, in_hp) if in_hp > 0 else 1.0
        p_die_worst = their_acc * _roll_ko_frac(their_base, in_hp) if in_hp > 0 else 1.0
        p_die = act * (w * p_die_pred + (1.0 - w) * p_die_worst)
        score -= W_TAKEN * min(1.0, hit_exp / in_max)
        score -= W_DEATH * p_die
        hp_after = in_hp - hit_exp
    margin = _race_margin(hp_after, our_exp, foe_hp, their_exp, first,
                          _net_chip(obs, incoming, in_max, dex), _net_chip(obs, foe, foe_max, dex))
    score += W_RACE * margin
    # Prefer a wall that their known/likely attacks cannot touch.
    if their_exp <= 0:
        score += 0.5 * W_TAKEN
    score += W_TYPE * matchup(_types(incoming, dex), _types(foe, dex), dex)
    return score


def score_item(obs: dict[str, Any], action: Action, request: Request,
               dex: Dex, mode: Mode) -> float:
    """Score a bag item. Max-damage never uses items; greedy will heal/revive/cure.

    Items resolve before moves and replace our attack, so the foe still gets a
    free hit.  Heal value must beat that free hit — otherwise the bot loops
    potions while never attacking.
    """
    if mode != "greedy":
        return -1e6
    item = BAG_ITEMS.get(action.item_id or "")
    target = pokemon_at(obs.get("me") or {}, action.index)
    if item is None or target is None or target.get("fainted") and item.kind != "revive":
        return -1e6
    me = active(obs.get("me") or {})
    foe = active(obs.get("opp") or {})
    on_active = me is not None and target.get("position") == me.get("position")
    our_exp = 0.0
    foe_hp = 1
    foe_max = 1
    # Using an item skips our attack. If we can reasonably KO this turn, don't.
    if on_active and foe is not None:
        our_exp, _, _ = _best_hit(obs, me, foe, dex, attacker_is_foe=False)
        foe_hp = _combat_foe_hp(foe, dex, obs) or 1
        foe_max = _combat_foe_stat(foe, "hp", dex, obs) or foe_hp or 1
        if our_exp >= 0.9 * foe_hp:
            return -1e6
    hp = _our_hp(target) or 0
    maxhp = int(target.get("maxhp") or hp or 1)
    hp_frac = hp / maxhp if maxhp else 0.0
    missing = max(0.0, 1.0 - hp_frac)
    # Tempo: give up a turn of damage (scale by how much we actually forgo).
    opp_frac = min(our_exp, float(foe_hp)) / foe_max if on_active and foe is not None else 0.35
    score = -W_DMG * (0.55 * opp_frac + 0.25)

    post_hp = float(hp)
    if item.kind == "heal":
        heal_amt = float(maxhp) if item.amount is None else float(item.amount)
        post_hp = min(float(maxhp), hp + heal_amt)
        heal_frac = 1.0 if item.amount is None else min(1.0, item.amount / maxhp)
        useful = min(missing, heal_frac)
        if useful < 0.15:
            return -1e6
        # Prefer heals that actually change survival; soft mid-HP top-offs are weak.
        urgency = 1.35 if hp_frac < 0.30 else (0.7 if hp_frac < 0.45 else 0.25)
        if not on_active:
            urgency *= 0.35
        score += W_ITEM * useful * urgency
        if item.statuses and target.get("status"):
            score += 0.45 * W_STATUS
    elif item.kind == "revive":
        healthy = sum(1 for p in (obs.get("me") or {}).get("team") or []
                      if not p.get("fainted"))
        score += W_ITEM * (1.15 if healthy <= 1 else 0.55)
        return score
    elif item.kind == "cure":
        if not target.get("status"):
            return -1e6
        weight = 0.85 if on_active else 0.25
        if target.get("status") in ("par", "slp", "frz"):
            weight += 0.25
        score += W_STATUS * weight
    elif item.kind == "boost":
        if not on_active:
            return -1e6
        # Same idea as a setup move: only when we live the hit.
        if foe is not None and me is not None:
            their_exp, _, _ = _best_hit(obs, foe, me, dex, attacker_is_foe=True)
            if their_exp >= 0.9 * hp:
                return -1e6
        score += W_SETUP * 0.55
    else:
        return -1e6

    # Active item use: foe still attacks after the item (bracket 1). Charge it.
    if on_active and foe is not None and foe.get("revealed"):
        act = _foe_act_prob(foe, obs)
        threat_exp, threat_base, threat_acc = _best_hit(obs, foe, me, dex, attacker_is_foe=True)
        threat_exp *= act
        threat_acc *= act
        taken_frac = min(1.0, threat_exp / maxhp) if maxhp else 1.0
        p_die = threat_acc * _roll_ko_frac(threat_base, int(post_hp)) if post_hp > 0 else 1.0
        # Heal that still leaves us OHKOed is wasted.
        if item.kind == "heal" and p_die >= 0.9:
            return -1e6
        score -= W_TAKEN * taken_frac
        score -= W_DEATH * p_die
        best_exp, _, _ = _best_hit(obs, me, foe, dex, attacker_is_foe=False)
        best_first = _we_move_first(me, foe, dex, 0, obs)
        our_after = post_hp - threat_exp
        margin = _race_margin(our_after, best_exp, float(foe_hp), threat_exp, best_first,
                              _net_chip(obs, me, maxhp, dex), _net_chip(obs, foe, foe_max, dex))
        score += W_RACE * margin
        # Healing that only buys one more free hit (still KO'd next turn, no damage
        # dealt) is a potion loop. Cancel the heal bonus; keep a tiny crumb so a
        # forced stay-alive (e.g. to switch next) is not -inf relative to dying now.
        if item.kind == "heal" and our_after > 0 and threat_exp >= our_after and margin <= 0:
            score -= W_ITEM * useful * urgency
            score += 4.0
    return score


def score_action(obs: dict[str, Any], action: Action, request: Request,
                 dex: Dex, mode: Mode = "maxdamage") -> float:
    """Dispatch on ``action.kind``. Recharge is the only legal action that turn."""
    if action.kind == "recharge":
        return 0.0
    if action.kind == "move":
        return score_move(obs, action, request, dex, mode)
    if action.kind == "switch":
        return score_switch(obs, action, request, dex, mode)
    if action.kind == "item":
        return score_item(obs, action, request, dex, mode)
    return 0.0


# ---------------------------------------------------------------------------
# Policy — filled (uses your scores)
# ---------------------------------------------------------------------------

def pick(obs: dict[str, Any], request: Request, dex: Dex, *,
         mode: Mode = "maxdamage", rng: random.Random | None = None,
         rules: Any = None) -> Action:
    """Choose a legal action: argmax ``score_action``, random among ties."""
    if not request.actions:
        raise ValueError("no legal actions")
    if rules is not None and not obs.get("rules"):
        if isinstance(rules, dict):
            obs = {**obs, "rules": rules}
        else:
            values = getattr(rules, "values", None)
            if isinstance(values, dict):
                obs = {**obs, "rules": values}
    rng = rng or random.Random()
    best: list[Action] = []
    best_score: float | None = None
    with _hit_scope():
        for action in request.actions:
            score = score_action(obs, action, request, dex, mode)
            if best_score is None or score > best_score:
                best, best_score = [action], score
            elif score == best_score:
                best.append(action)
    return rng.choice(best)


def score_legal_actions(obs: dict[str, Any], request: Request, dex: Dex, *,
                        mode: Mode = "greedy", rules: Any = None) -> list[tuple[Action, float]]:
    """Score every legal action. Immune / impossible actions get ``-1e9``."""
    if rules is not None and not obs.get("rules"):
        values = rules if isinstance(rules, dict) else getattr(rules, "values", None)
        if isinstance(values, dict):
            obs = {**obs, "rules": values}
    out = []
    with _hit_scope():
        for action in request.actions:
            score = score_action(obs, action, request, dex, mode)
            out.append((action, -1e9 if score == IMMUNE else float(score)))
    return out


# ---------------------------------------------------------------------------
# Tactical view: the mechanics numbers Greedy's scores are built from (also the learned bot's inputs)
# ---------------------------------------------------------------------------

def tactical_view(obs: dict[str, Any], dex: Dex, rules: Any = None, with_bench: bool = True) -> dict[str, Any] | None:
    """Damage / KO / speed / race numbers for the current matchup, from public information only.

    These are the quantities ``score_move`` and ``score_switch`` combine (health-bar fractions, probabilities),
    without the weights that combine them: a learned policy gets the *mechanics* (damage formula, stat estimates,
    speed order) and still has to learn the *strategy*. Returns None when there is no matchup to evaluate (no
    active Pokemon of ours, or the opposing active one is not revealed yet, e.g. at team preview).

    ``{"ctx": {...}, "moves": [...], "bench": {position: {...}}}``:
        ctx    threat   expected damage the foe's best known/likely hit does to our active (fraction of its max HP)
               p_die    chance that hit KOs our active
               our_hit  expected damage of our best hit (fraction of the foe's max HP, capped at its remaining HP)
               first    chance we move before the foe (priority 0)
               margin   1v1 race margin if we stay in, in [-1, 1] (+: we win the damage race)
               chip_me / chip_foe   status / weather / Leftovers HP change per turn (fraction of max HP)
               foe_act  chance the foe can attack this turn (sleep, paralysis, recharge ...)
        moves  one entry per own move slot: dmg (fraction of the foe's max HP), p_ko, first (move order incl.
               priority), status_ok (a status move that would land)
        bench  one entry per healthy benched Pokemon of ours, keyed by team position: threat / p_die (the foe's
               best hit on it), our_hit (its best hit on the foe), first, margin (race margin after switching in),
               spike (entry hazard damage, fraction of its max HP)
    """
    if rules is not None and not obs.get("rules"):
        values = rules if isinstance(rules, dict) else getattr(rules, "values", None)
        if isinstance(values, dict):
            obs = {**obs, "rules": values}
    me, foe = active(obs.get("me") or {}), active(obs.get("opp") or {})
    if me is None or foe is None or not foe.get("revealed"):
        return None
    our_hp = _our_hp(me) or 0
    our_max = int(me.get("maxhp") or our_hp or 1)
    foe_hp = _combat_foe_hp(foe, dex, obs) or 1
    foe_max = _combat_foe_stat(foe, "hp", dex, obs) or foe_hp or 1
    act = _foe_act_prob(foe, obs)
    threat_exp, threat_base, threat_acc = _best_hit(obs, foe, me, dex, attacker_is_foe=True)
    best_exp, _, _ = _best_hit(obs, me, foe, dex, attacker_is_foe=False)
    chip_me, chip_foe = _net_chip(obs, me, our_max, dex), _net_chip(obs, foe, foe_max, dex)
    first0 = _first_prob(me, foe, dex, 0, obs)
    margin = _race_margin(our_hp, best_exp, foe_hp, threat_exp * act, first0 > 0.5, chip_me, chip_foe)
    ctx = {
        "threat": min(1.0, threat_exp * act / our_max),
        "p_die": threat_acc * act * _roll_ko_frac(threat_base, our_hp) if our_hp > 0 else 1.0,
        "our_hit": min(best_exp, float(foe_hp)) / foe_max,
        "first": first0,
        "margin": margin / RACE_CAP,
        "chip_me": max(-1.0, min(1.0, chip_me / our_max)),
        "chip_foe": max(-1.0, min(1.0, chip_foe / foe_max)),
        "foe_act": act,
    }

    moves: list[dict[str, float]] = []
    for view in me.get("moves") or []:
        info = _move_info(dex, view, view.get("id") if isinstance(view, dict) else None, obs)
        if info is None:
            moves.append({"dmg": 0.0, "p_ko": 0.0, "first": 0.5, "status_ok": 0.0})
            continue
        exp, base, acc = _hit(obs, me, foe, info, dex, attacker_is_foe=False)
        if exp == IMMUNE:
            exp, p_ko = 0.0, 0.0
        else:
            p_ko = _p_ko(info, base, acc, foe_hp)
        status_ok = bool(info.get("status")) and not _status_blocked(obs, foe, info, dex)
        moves.append({"dmg": min(exp, float(foe_hp)) / foe_max, "p_ko": p_ko,
                      "first": _first_prob(me, foe, dex, int(info.get("priority") or 0), obs),
                      "status_ok": float(status_ok)})

    bench: dict[int, dict[str, float]] = {}
    for p in ((obs.get("me") or {}).get("team") or []) if with_bench else []:
        if p.get("isActive") or p.get("fainted"):
            continue
        in_hp = _our_hp(p) or 0
        in_max = int(p.get("maxhp") or in_hp or 1)
        their_exp, their_base, their_acc = _best_hit(obs, foe, p, dex, attacker_is_foe=True)
        our_exp, _, _ = _best_hit(obs, p, foe, dex, attacker_is_foe=False)
        first = _first_prob(p, foe, dex, 0, obs)
        p_die = their_acc * act * _roll_ko_frac(their_base, in_hp) if in_hp > 0 else 1.0
        m = _race_margin(in_hp - act * their_exp, our_exp, foe_hp, their_exp, first > 0.5,
                         _net_chip(obs, p, in_max, dex), chip_foe)
        bench[int(p.get("position", len(bench)))] = {
            "threat": min(1.0, act * their_exp / in_max), "p_die": p_die,
            "our_hit": min(our_exp, float(foe_hp)) / foe_max, "first": first, "margin": m / RACE_CAP,
            "spike": min(1.0, _spike_chip(obs, p, dex, "me") / in_max)}
    return {"ctx": ctx, "moves": moves, "bench": bench}
