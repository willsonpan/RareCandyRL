"""N4 slice 2: the damage the opponent's Pokemon has dealt to us, and which guessed spreads it rules out.

``hit_from_turn`` reads one turn: the opponent's damaging move landed on our active Pokemon, and nothing else in the turn
moved our defender's HP or its damage (we know our own HP exactly, and our own items, status, boosts and screens). The
hit is an interval: the HP lost, less the weather chip, plus a Leftovers heal of up to maxhp/16 when the defender
survived. A knockout is one-sided (at least the HP it had).

``consistent`` says whether a candidate PokemonSet could have dealt a recorded hit. It is crit-tolerant, so a critical
hit never rejects the truth, and it accepts any candidate holding a damage-changing item or ability (not modelled here).
``determinize.draw_hidden`` uses it to reject guessed spreads (``hits=...``), so only spreads that explain the damage
already seen are guessed for that Pokemon.

The arithmetic is the one ``scripts/n4_fit_check.py`` checked: the true spread explains 93% of clean hits (99% with a
critical hit allowed) on the baseline rules.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .damage_infer import attacker_stat, gen3_hit_range

# Attacker items and abilities that change its damage (a candidate with one is accepted without a test).
DAMAGE_ITEMS = {"choiceband", "choicespecs", "lifeorb", "silverpowder", "metalpowder", "thickclub", "deepseatooth",
                "deepseascale", "lightball", "souldew"}
DAMAGE_ABILITIES = {"hugepower", "purepower", "guts", "technician", "hustle", "sheerforce", "adaptability",
                    "tintedlens", "skilllink", "toughclaws"}
# Defender abilities that change the damage taken, and end-of-turn effects not modelled here.
DEFENDER_ABILITIES = {"thickfat", "marvelscale", "filter", "solidrock", "furcoat", "raindish", "dryskin", "solarpower"}
DEFENDER_ITEMS_EXCLUDED = {"blacksludge", "sitrusberry", "oranberry", "berry"}
DEFENDER_VOLATILES_EXCLUDED = {"leechseed", "ingrain", "aquaring", "substitute", "protect", "detect", "endure",
                               "confusion"}                     # a confused Pokemon can hit itself (its own HP)
DEFENDER_STATUS_OK = {None, "par", "slp", "frz"}                 # poison and burn deal residual damage
WEATHER_OK = {None, "sandstorm", "hail"}                         # rain and sun change damage
# Moves whose damage is not one fixed formula (variable power, multi-hit, fixed or self-KO damage).
NOT_A_PLAIN_HIT = {"explosion", "selfdestruct", "memento", "mirrorcoat", "counter", "metalburst", "bide", "superfang",
                   "endeavor", "seismictoss", "nightshade", "dragonrage", "sonicboom", "finalgambit", "psywave",
                   "magnitude", "lowkick", "grassknot", "heavyslam", "flail", "reversal", "eruption", "waterspout",
                   "hiddenpower", "return", "frustration", "present", "beatup", "pursuit", "triplekick", "doublekick",
                   "furyattack", "furyswipes", "pinmissile", "cometpunch", "doubleslap", "doublehit", "rollout",
                   "iceball", "iciclespear", "bonemerang", "bulletseed", "rockblast", "spikecannon", "armthrust",
                   "twineedle", "gyroball", "electroball", "crushgrip", "wrap", "bind", "firespin", "clamp", "whirlpool",
                   "sandtomb"}
# Our own moves whose effect on our Pokemon would confound the hit (healing, shields, self-KO, pass or switch).
OUR_MOVES_CONFOUNDING = {"rest", "softboiled", "recover", "milkdrink", "moonlight", "morningsun", "synthesis",
                         "painsplit", "wish", "healbell", "aquaring", "ingrain", "roost", "slackoff", "substitute",
                         "protect", "detect", "endure", "explosion", "selfdestruct", "memento", "destinybond",
                         "perishsong", "batonpass", "uturn", "voltswitch", "dragontail", "leechseed"}


@dataclass(frozen=True)
class HitRecord:
    """One damaging hit that the opponent's Pokemon at team position ``pos`` landed on our active Pokemon."""

    pos: int                      # the attacker's team position on its side
    move_id: str
    move_type: str
    bp: int
    physical: bool
    defender_types: tuple
    defender_stat: int            # our defender's Defense (physical) or Special Defense, exact
    lo: float                     # the hit's damage lies in [lo, hi] (hi = inf after a knockout)
    hi: float


def weather_damage(weather, defender) -> int:
    """Chip damage the weather deals to the defender at end of turn (maxhp/16 in Gen 3)."""
    if weather == "sandstorm" and not {"Rock", "Ground", "Steel"} & set(defender.types):
        return defender.maxhp // 16
    if weather == "hail" and "Ice" not in defender.types:
        return defender.maxhp // 16
    return 0


def _defender_ok(p, side, weather) -> bool:
    if any(p.boosts.values()) or p.status not in DEFENDER_STATUS_OK:
        return False
    if p.ability and p.ability.lower() in DEFENDER_ABILITIES:
        return False
    if p.item and (p.item.lower() in DEFENDER_ITEMS_EXCLUDED or p.item.lower().endswith("berry")):
        return False
    if p.volatiles and any(k in DEFENDER_VOLATILES_EXCLUDED for k in p.volatiles):
        return False
    if side.conditions and any(k in side.conditions for k in ("reflect", "lightscreen")):
        return False
    if weather == "sandstorm" and "Rock" in p.types:
        return False                                    # Rock gets x1.5 Sp.Def in a sandstorm
    return True


def _attacker_ok(p) -> bool:
    return not any(p.boosts.values()) and p.status != "brn"


def hit_from_turn(snap, battle, side: int, entries) -> HitRecord | None:
    """The hit the opponent landed on ``side``'s active Pokemon this turn, or None when the turn is not a clean
    observation of it. ``snap`` is the battle before the turn, ``battle`` after it, and ``entries`` the action_log
    entries of the turn (("move" | "switch", turn, side, what))."""
    opp = 1 - side
    if any(e[0] == "switch" and e[2] == side for e in entries):
        return None                                     # our switch: the damage went to a Pokemon we did not see
    our_moves = [e[3] for e in entries if e[0] == "move" and e[2] == side]
    if len(our_moves) != 1:
        return None                                     # we must have acted once: an unlogged turn is not clean
    for mid in our_moves:                               # our own moves that change our HP (heal, recoil, drain)
        mv = battle.dex.move(mid)
        if mid in OUR_MOVES_CONFOUNDING or getattr(mv, "drain", None) or getattr(mv, "recoil", None):
            return None
    opp_entries = [e for e in entries if e[0] == "move" and e[2] == opp]
    if len(opp_entries) != 1:
        return None
    move = battle.dex.move(opp_entries[0][3])
    if move.base_power <= 0 or move.id in NOT_A_PLAIN_HIT or move.base_id == "hiddenpower" \
            or getattr(move, "damage", None) or getattr(move, "ohko", False):     # Hidden Power: its type is hidden
        return None
    category = move.category.lower()
    if category not in ("physical", "special"):
        return None
    d0, d1 = snap.sides[side].active, battle.sides[side].active
    a0, a1 = snap.sides[opp].active, battle.sides[opp].active
    if d0 is None or d1 is None or a0 is None or a1 is None or d1.position != d0.position or a1.position != a0.position:
        return None
    weather = snap.field.weather
    if battle.field.weather != weather or weather not in WEATHER_OK:
        return None
    if d1.hp > 0 and d0.hp <= d1.hp:
        return None                                     # no damage: a miss, a protect, or an absorbed hit
    if d1.hp <= 0 and d0.hp <= 0:
        return None
    if not (_defender_ok(d0, snap.sides[side], weather) and _defender_ok(d1, battle.sides[side], weather)):
        return None
    if weather and d0.item and d0.item.lower() == "leftovers":
        return None                                     # weather chip with Leftovers: the HP change does not add up
    if not (_attacker_ok(a0) and _attacker_ok(a1)):
        return None
    physical = category == "physical"
    chip = weather_damage(weather, d0) if d1.hp > 0 else 0
    heal = d0.maxhp // 16 if (d1.hp > 0 and d0.item and d0.item.lower() == "leftovers") else 0
    if d1.hp <= 0:
        # A knockout: the loss is capped at the HP left, and a weather chip may have finished it, so the hit is at
        # least the HP it had less that chip.
        lo, hi = float(d0.hp - weather_damage(weather, d0)), math.inf
    else:
        loss = d0.hp - d1.hp                           # pre - post = hit - heal + chip
        lo, hi = float(loss - chip), float(loss - chip + heal)
    return HitRecord(pos=a0.position, move_id=move.id, move_type=move.type, bp=move.base_power, physical=physical,
                     defender_types=tuple(d0.types), defender_stat=d0.stats["def" if physical else "spd"], lo=lo, hi=hi)


def consistent(dex, pset, rec: HitRecord) -> bool:
    """Could ``pset`` (a candidate attacker set) have dealt ``rec``? Crit-tolerant, so a true set is never rejected by
    a critical hit; a candidate with a damage-changing item or ability is accepted (not modelled)."""
    if pset.item and pset.item.lower() in DAMAGE_ITEMS:
        return True
    if pset.ability and pset.ability.lower() in DAMAGE_ABILITIES:
        return True
    species = dex.species[pset.species]
    eff = dex.effectiveness(rec.move_type, list(rec.defender_types))
    lo, hi = gen3_hit_range(pset.level, rec.bp, attacker_stat(dex, pset, rec.physical), rec.defender_stat,
                            rec.physical, rec.move_type in species.types, eff)
    if lo <= rec.hi and rec.lo <= hi:
        return True
    return 2 * lo <= rec.hi and rec.lo <= 2 * hi
