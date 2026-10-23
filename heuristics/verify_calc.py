"""Verifier calculations over a reconstructed public position.

The real Battle is never an input. Engine damage/stat hooks run on a new,
single-Pokemon-per-side position populated exclusively from observe() and Dex.
Unseen spreads are bounded over legal IVs, EVs and natures, rather than treated
as known. Estimates assume the target stays in and the public state is unchanged
before this move; unmodelled conditional moves remain unknown.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from engine import Battle, PokemonSet, Rules
from engine.battle import ActiveMove, CRIT_CHANCE
from engine.dex import Dex, STATS
from engine.effects import ABILITIES, MOVES
from engine.rng import BattleRNG
from engine.stats import ACC_TABLE, calc_hp, calc_stat, calc_stat_dv

from .score import _combat_foe_stat, active


@dataclass(frozen=True)
class MoveEstimate:
    damage: float | None
    damage_range: tuple[float, float] | None
    ko_range: tuple[float, float] | None
    hit_range: tuple[float, float] | None
    reason: str


def rules_for(obs: dict, rules=None) -> Rules:
    values = obs.get("rules") or (rules.values if isinstance(rules, Rules) else rules)
    return Rules(values=values) if isinstance(values, dict) else Rules()


def stat_bounds(mon: dict, dex: Dex, rules: Rules, stat: str) -> tuple[int, int]:
    if stat in (mon.get("stats") or {}):
        value = int(mon["stats"][stat])
        return value, value
    if stat == "spd" and rules["special_stat"] == "single":
        stat = "spa"
    base = dex.species[mon["species"]].base_stats[stat]
    level = int(mon.get("level") or rules["level"])
    if rules["stat_formula"] == "dv_statexp":
        return (calc_stat_dv(base, 0, level, hp=stat == "hp"),
                calc_stat_dv(base, 15, level, hp=stat == "hp"))
    if stat == "hp":
        return calc_hp(base, 0, 0, level), calc_hp(base, 31, 252, level)
    return calc_stat(base, 0, 0, level, .9), calc_stat(base, 31, 252, level, 1.1)


def abilities_for(mon: dict, dex: Dex, rules: Rules) -> tuple[str, ...]:
    if not rules["abilities"]:
        return ("",)
    if "ability" in mon:
        return (mon.get("ability") or "",)
    return dex.species[mon["species"]].abilities or ("",)


def public_battle(obs: dict, dex: Dex, rules: Rules, foe_stats: dict,
                  foe_ability: str) -> Battle:
    me, foe = active(obs["me"]), active(obs["opp"])
    sets = []
    for mon in (me, foe):
        moves = [m["id"] for m in mon.get("moves") or [] if m["id"] in dex.moves]
        sets.append(PokemonSet(species=mon["species"], moves=moves or ["struggle"],
                               ability=mon.get("ability") or "", item=mon.get("item")))
    b = Battle(dex, [sets[0]], [sets[1]], rules=rules, log=False)
    b.phase = "move"
    b.turn = int(obs.get("turn") or 0)
    b.field.weather = obs.get("weather")
    for idx, mon in enumerate((me, foe)):
        p = b.sides[idx].team[0]
        b.sides[idx].active = p
        p.is_active = True
        p.types = list(mon.get("types") or p.types)
        p.stats = dict(mon.get("stats") or foe_stats)
        p.maxhp = int(mon.get("maxhp") or p.stats["hp"])
        p.hp = int(mon.get("hp") if mon.get("hp") is not None else
                   max(1, round(p.maxhp * float(mon.get("hpPct", 100)) / 100)))
        p.status = mon.get("status")
        p.boosts.update(mon.get("boosts") or {})
        p.volatiles = {v["id"]: {k: val for k, val in v.items() if k != "id"}
                       for v in mon.get("volatiles") or []}
        b.sides[idx].conditions = dict(obs["me" if idx == 0 else "opp"].get("conditions") or {})
    b.sides[1].active.ability = foe_ability
    if b.gen1_mod_stats():
        for side in b.sides:
            b.recompute_mod_stats(side.active)   # gen 1: stored modified stats from the public stages
    return b


class _DamageRNG(BattleRNG):
    def __init__(self, crit: bool, roll: int):
        super().__init__(0)
        self.crit, self.roll = crit, roll

    def chance(self, numerator, denominator=1):
        return self.crit

    def damage_roll(self, base):
        return (base * (100 - self.roll)) // 100

    def range(self, lo, hi):
        if (lo, hi) == (217, 256):   # gen 1-2 roll: map the 16 enumerated rolls onto 255 (max) ... 217 (min)
            return 255 - round(self.roll * 38 / 15)
        return super().range(lo, hi)


def _crit_p(b: Battle, move: ActiveMove) -> float:
    user, target = (s.active for s in b.sides)
    if ABILITIES.get(target.ability, {}).get("blocks_crit"):
        return 0.0
    rule, high = b.rules["crit_rule"], move.crit_ratio >= 2
    if rule == "gen1":   # Showdown gen 1 (see Battle.get_damage)
        num = min(255, max(1, (user.species.base_stats["spe"] // 2) * 2))
        num = min(255, max(1, num * 4)) if high else num // 2
        return num / 256
    if rule == "gen2":
        return (64 if high else 17) / 256
    stage = max(0, min(5, move.crit_ratio))
    return 1 / CRIT_CHANCE[stage] if stage else 0.0


def _execution(obs: dict, move, rules: Rules) -> tuple[float, float, str]:
    me = active(obs["me"])
    vols = {v["id"]: v for v in me.get("volatiles") or []}
    if "mustrecharge" in vols:
        return 0, 0, "You must recharge this turn."
    if move.has_flag("charge") and "twoturnmove" not in vols and not (
            move.id == "solarbeam" and obs.get("weather") == "sunnyday"):
        return 0, 0, "The move charges this turn and deals no damage yet."
    lo = hi = 1.0
    notes = []
    if me.get("status") == "slp":
        if rules["sleep_rule"] in ("gen1", "gen2"):
            if move.sleep_usable:
                lo = 0
                notes.append("This sleep-usable move still loses the waking turn; sleep duration is hidden.")
            else:
                return 0, 0, "Sleeping Pokemon also lose their waking turn under these rules."
        elif not move.sleep_usable:
            lo = 0
            notes.append("The remaining sleep duration is not in the observation.")
    if me.get("ability") == "truant":
        lo = 0
        notes.append("The current Truant phase is not in the observation.")
    if me.get("status") == "frz" and not move.has_flag("defrost"):
        p = .2 if rules["freeze_rule"] == "thaw_20" else 0.0
        lo, hi = lo * p, hi * p
        notes.append("Includes the chance of thawing before the move.")
    elif me.get("status") == "par":
        lo, hi = lo * .75, hi * .75
        notes.append("Includes the 25% full-paralysis chance.")
    if "partiallytrapped" in vols and rules["partial_trap"] == "gen1_skip":
        blocks = vols["partiallytrapped"].get("blocksMove")
        if blocks is True:
            return 0, 0, "Gen 1 partial trapping prevents your move this turn."
        if blocks is None:
            lo = 0
            notes.append("Whether the Gen 1 trap still blocks your move is not observed.")
    if "confusion" in vols:
        lo *= .5
        notes.append("Includes confusion; the remaining confusion duration is hidden.")
    return lo, hi, " ".join(notes)


def _hit_p(b: Battle, move: ActiveMove) -> float:
    user, target = (s.active for s in b.sides)
    lock = user.volatiles.get("partialtrappinglock")
    if lock and lock.get("move") == move.id and lock.get("continuing"):
        return 1.0
    if move.accuracy is True:
        return 1.0
    a, e = user.boosts["accuracy"], target.boosts["evasion"]
    rule = b.rules["accuracy_rule"]
    if rule != "percent":   # same arithmetic as Battle._try_move_hit
        from engine.battle import GEN1_ACC_TABLE, GEN2_ACC_NEG, GEN2_ACC_POS
        acc = int(move.accuracy) * 255 // 100
        if rule == "gen2":
            acc *= GEN2_ACC_POS[a] if a > 0 else GEN2_ACC_NEG[-a]
            acc *= GEN2_ACC_NEG[e] if e > 0 else GEN2_ACC_POS[-e] if e < 0 else 1
            acc = max(1, min(255, int(acc)))
            return 1.0 if acc == 255 else acc / 256
        acc = max(1, min(255, acc * GEN1_ACC_TABLE[a + 6] // 100 * GEN1_ACC_TABLE[-e + 6] // 100))
        return acc / 256
    acc = float(move.accuracy)
    acc *= ACC_TABLE[a] if a > 0 else 1 / ACC_TABLE[-a]
    acc /= ACC_TABLE[e] if e > 0 else 1 / ACC_TABLE[-e]
    acc = b.run_modify(target, "on_modify_accuracy", acc, user, move)
    return min(1, max(0, acc / 100))


def _profile(b: Battle, mid: str, status_penalty: bool = True) -> tuple[float, float, float]:
    """Expected potential damage / max HP, KO probability, hit probability."""
    user, target = (s.active for s in b.sides)
    user.status_penalty = status_penalty
    if b.gen1_mod_stats():
        b.recompute_mod_stats(user, status_drop=status_penalty)
    move = ActiveMove(b.dex.moves[mid], b.rules)
    # A successful ordinary attack after sleep/freeze necessarily follows a
    # cure in _before_move. Damage hooks such as Guts must see that cured state.
    if user.status == "frz" or (user.status == "slp" and not move.sleep_usable):
        b.cure_status(user, silent=True)
    hook = MOVES.get(mid, {}).get("on_modify_move")
    if hook:
        hook(b, user, move)
    if (not move.ignore_immunity and (b.dex.type_immune(move.type, target.types) or
            b.run_immunity(target, move.type) is False)):
        return 0, 0, 0
    if ((target.ability == "waterabsorb" and move.type == "Water") or
            (target.ability == "voltabsorb" and move.type == "Electric") or
            (target.ability == "flashfire" and move.type == "Fire" and target.status != "frz") or
            (mid in ("explosion", "selfdestruct") and "damp" in (user.ability, target.ability))):
        return 0, 0, 0
    hit = _hit_p(b, move)
    if "substitute" in target.volatiles and not move.has_flag("bypasssub"):
        return 0, 0, hit
    expected = ko = 0.0
    fixed = move.damage is not None or "damage" in MOVES.get(mid, {})
    pcrit = 0.0 if fixed else _crit_p(b, move)
    for crit, weight in ((False, 1 - pcrit), (True, pcrit)):
        if not weight:
            continue
        for roll in range(16):
            b.rng = _DamageRNG(crit, roll)
            damage = max(0, int(b.get_damage(user, target, move) or 0))
            expected += weight * damage / 16
            ko += weight * (damage >= target.hp) / 16
    return expected * hit / target.maxhp, ko * hit, hit


def estimate_move(obs: dict, dex: Dex, rules: Rules, mid: str) -> MoveEstimate:
    me, foe = active(obs["me"]), active(obs["opp"])
    move = dex.moves[mid]
    exe_lo, exe_hi, note = _execution(obs, move, rules)
    if exe_hi == 0:
        return MoveEstimate(0, (0, 0), (0, 0), (0, 0), note)
    hooks = MOVES.get(mid, {})
    unsupported = (move.multihit or move.ohko or
                   mid in ("counter", "mirrorcoat", "psywave", "return", "pursuit",
                           "focuspunch", "fakeout", "beatup", "present", "brickbreak") or
                   (hooks.get("damage") and mid not in ("superfang", "endeavor")))
    if unsupported:
        return MoveEstimate(None, None, None, None,
                            "This conditional or multi-hit move is not modelled by the verifier yet.")
    bounds = {s: stat_bounds(foe, dex, rules, s) for s in STATS}
    profiles = [{s: bounds[s][end] for s in STATS} for end in (0, 1)]
    # The combat helper applies stages. This position applies them itself, so
    # request raw prior stats to avoid counting a public boost twice.
    unboosted = {**foe, "boosts": {}}
    prior = {s: int(_combat_foe_stat(unboosted, s, dex, obs) or bounds[s][1]) for s in STATS}
    if foe.get("stats"):
        prior = dict(foe["stats"])
    abilities = abilities_for(foe, dex, rules)
    # The gen 1 recalculation flag is absent from observe(). Bound both states
    # rather than assuming that a visible burn still halves physical damage.
    penalties = (True, False) if rules["status_stat_glitch"] and me.get("status") == "brn" else (True,)
    values = [_profile(public_battle(obs, dex, rules, stats, ability), mid, penalty)
              for stats, ability, penalty in product(profiles, abilities, penalties)]
    center = _profile(public_battle(obs, dex, rules, prior, abilities[0]), mid)[0]
    dmg_lo, dmg_hi = min(v[0] for v in values) * exe_lo, max(v[0] for v in values) * exe_hi
    ko_lo, ko_hi = min(v[1] for v in values) * exe_lo, max(v[1] for v in values) * exe_hi
    # Focus Band is the only shipped defensive item that can prevent a direct KO.
    if rules["held_items"]:
        if foe.get("item") == "focusband":
            ko_lo *= .9
            ko_hi *= .9
        elif "item" not in foe and "focusband" in dex.items:
            ko_lo *= .9
    hit_range = (min(v[2] for v in values) * exe_lo, max(v[2] for v in values) * exe_hi)
    reason = note or "Uses public conditions and legal ranges for hidden stats, abilities and status mechanics."
    return MoveEstimate(center * (exe_lo + exe_hi) / 2, (dmg_lo, dmg_hi),
                        (ko_lo, ko_hi), hit_range, reason)


def speed_range(obs: dict, dex: Dex, rules: Rules, foe: bool) -> tuple[int, int]:
    mon = active(obs["opp" if foe else "me"])
    lo, hi = stat_bounds(mon, dex, rules, "spe")
    stats = {s: stat_bounds(active(obs["opp"]), dex, rules, s)[0] for s in STATS}
    values = []
    penalties = (True, False) if rules["status_stat_glitch"] and mon.get("status") == "par" else (True,)
    for speed, ability, penalty in product((lo, hi), abilities_for(mon, dex, rules), penalties):
        b = public_battle(obs, dex, rules, stats, ability if foe else "")
        p = b.sides[1 if foe else 0].active
        p.stats["spe"] = speed
        p.ability = ability
        p.status_penalty = penalty
        if b.gen1_mod_stats():
            b.recompute_mod_stats(p, status_drop=penalty)
        values.append(b.action_speed(p))
    return min(values), max(values)
