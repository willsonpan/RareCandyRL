"""Full-information state features for the RL value / Q network (vq_net.py). No PyTorch needed.

A position is described from one side's point of view (``me``) with everything known: both teams' true sets, stats,
HP, statuses and hidden counters. The network trains on real positions and, inside the search, is evaluated on guessed
worlds (determinize.py), which are complete positions too, so it never has to reason about hidden information.

encode_state(battle, me) -> (mon_num [12, MON_DIM] float32, mon_ids [12, N_IDS] int64, glob [GLOB_DIM] float32)
    rows 0-5: our team by team position, rows 6-11: theirs by team position (empty rows are zeros)
    mon_ids: species, ability, item, move 1-4 (0 = none), over the gen 1-3 pools (``vocab``)
    glob: the mechanics block (damage / KO / speed numbers) from both sides' view, the field, our request kind, the rules
Action slots (N_SLOTS = 12, features.ActionIndexer's layout without bag items): move 0-3, Struggle, recharge, switch to
team position 0-5.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from engine import Battle, Dex, observe
from engine.actions import Action
from engine.dex import PHYSICAL_TYPES, move_category, move_numbers
from engine.rules import Rules

from .mech import MECH_DIM, mechanics_block

ENC_VERSION = 1
MAX_TEAM, MAX_MOVES, N_SLOTS = 6, 4, 12
TYPES = ["Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground", "Flying",
         "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel"]
CATEGORIES = ["Physical", "Special", "Status"]
STATUSES = ["brn", "par", "psn", "tox", "slp", "frz"]
STATS = ["atk", "def", "spa", "spd", "spe"]
BOOSTS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
VOLATILES = ["substitute", "leechseed", "confusion", "taunt", "encore", "partiallytrapped", "partialtrappinglock",
             "perishsong", "curse", "mustrecharge", "twoturnmove", "choicelock", "destinybond", "focuspunch", "trapped",
             "flashfire", "nightmare", "torment"]
WEATHERS = ["raindance", "sunnyday", "sandstorm", "hail"]
SIDE_CONDITIONS = ["spikes", "reflect", "lightscreen", "safeguard", "mist"]
REQUESTS = ["move", "switch", "other"]
_TYPE_I = {t: i for i, t in enumerate(TYPES)}
_CAT_I = {c: i for i, c in enumerate(CATEGORIES)}
_STATUS_I = {s: i for i, s in enumerate(STATUSES)}
_VOL_I = {v: i for i, v in enumerate(VOLATILES)}
_WEATHER_I = {w: i for i, w in enumerate(WEATHERS)}

# one move slot: present, pp left, type, category, power, accuracy, priority, stage vs the foe's active, immune, STAB
MOVE_DIM = 2 + len(TYPES) + len(CATEGORIES) + 6
# one Pokemon: present, active, fainted, hp, max hp, status, sleep left, toxic stage, types, stats, boosts, volatiles, moves
PRESENT_COL, ACTIVE_COL, FAINTED_COL, HP_COL = 0, 1, 2, 3
_STATUS = 5
_SLEEP = _STATUS + len(STATUSES)
_TOX = _SLEEP + 1
_TYPES = _TOX + 1
_STATS = _TYPES + len(TYPES)
_BOOSTS = _STATS + len(STATS)
_VOLS = _BOOSTS + len(BOOSTS)
MOVE_OFF = _VOLS + len(VOLATILES)
MON_DIM = MOVE_OFF + MAX_MOVES * MOVE_DIM
N_IDS = 3 + MAX_MOVES
FIELD_DIM = len(WEATHERS) + 2 + 2 * (len(SIDE_CONDITIONS) + 1) + 1 + len(REQUESTS)
RULES_DIM = Rules.vector_size()
GLOB_DIM = 2 * MECH_DIM + FIELD_DIM + RULES_DIM


@lru_cache(maxsize=1)
def vocab() -> dict[str, dict[str, int]]:
    """id -> index (1-based; 0 = none) for species, moves, abilities and items of the gen 1-3 pools."""
    sets: dict[str, set] = {"species": set(), "moves": set(), "abilities": set(), "items": set()}
    for gen in (1, 2, 3):
        dex = Dex.load(gen)
        sets["species"] |= set(dex.species)
        sets["moves"] |= set(dex.moves)
        sets["abilities"] |= set(dex.abilities)
        sets["items"] |= set(dex.items)
    return {k: {x: i + 1 for i, x in enumerate(sorted(v))} for k, v in sets.items()}


def vocab_sizes() -> tuple[int, int, int, int]:
    v = vocab()
    return len(v["species"]), len(v["moves"]), len(v["abilities"]), len(v["items"])


def action_slot(a: Action) -> int | None:
    """The action slot of an action (None for a bag item: no slot)."""
    if a.kind == "move":
        return 4 if a.index == -1 else a.index
    if a.kind == "recharge":
        return 5
    if a.kind == "switch":
        return 6 + a.index
    return None


def legal_mask(battle: Battle, me: int) -> np.ndarray:
    mask = np.zeros(N_SLOTS, dtype=bool)
    req = battle.request(me)
    if req.kind not in ("wait", "end"):
        for a in req.actions:
            s = action_slot(a)
            if s is not None:
                mask[s] = True
    return mask


def _move_block(dex: Dex, p, slot, foe, out: np.ndarray, off: int) -> None:
    mv = dex.moves.get(slot.id)
    if mv is None:
        return
    rules = p.rules                                       # category_rule / move_numbers / knock_off_rule
    mtype, cat = mv.type, move_category(mv, rules)
    power, acc = move_numbers(mv, rules)
    if mv.base_id == "hiddenpower":                       # type and power from the IVs
        mtype, power = p.hp_type, p.hp_power
        cat = "Special" if rules["category_rule"] == "by_move" else ("Physical" if mtype in PHYSICAL_TYPES else "Special")
    out[off] = 1.0
    out[off + 1] = slot.pp / slot.maxpp if slot.maxpp else 0.0
    if mtype in _TYPE_I:
        out[off + 2 + _TYPE_I[mtype]] = 1.0
    c = off + 2 + len(TYPES)
    out[c + _CAT_I.get(cat, 2)] = 1.0
    r = c + len(CATEGORIES)
    out[r] = power / 150.0
    out[r + 1] = 1.0 if acc is True else float(acc) / 100.0
    out[r + 2] = mv.priority / 5.0
    if foe is not None and cat != "Status":
        if dex.type_immune(mtype, foe.types):
            out[r + 4] = 1.0
        else:
            out[r + 3] = dex.effectiveness(mtype, foe.types) / 2.0
    out[r + 5] = float(mtype in p.types)


def _mon_row(dex: Dex, p, foe, num: np.ndarray, ids: np.ndarray, v: dict) -> None:
    active = p.is_active and not p.fainted
    num[PRESENT_COL] = 1.0
    num[ACTIVE_COL] = float(active)
    num[FAINTED_COL] = float(p.fainted)
    num[HP_COL] = p.hp / p.maxhp if p.maxhp else 0.0
    num[4] = p.maxhp / 700.0
    if p.status in _STATUS_I:
        num[_STATUS + _STATUS_I[p.status]] = 1.0
    if p.status == "slp":
        num[_SLEEP] = p.status_state.get("time", 0) / 8.0
    if p.status == "tox":
        num[_TOX] = p.status_state.get("stage", 0) / 15.0
    for t in p.types:
        if t in _TYPE_I:
            num[_TYPES + _TYPE_I[t]] = 1.0
    for k, s in enumerate(STATS):
        num[_STATS + k] = p.stats.get(s, 0) / 500.0
    if active:
        for k, s in enumerate(BOOSTS):
            num[_BOOSTS + k] = p.boosts.get(s, 0) / 6.0
        for vid in p.volatiles:
            if vid in _VOL_I:
                num[_VOLS + _VOL_I[vid]] = 1.0
    for j, slot in enumerate(p.moves[:MAX_MOVES]):
        _move_block(dex, p, slot, foe, num, MOVE_OFF + j * MOVE_DIM)
        ids[3 + j] = v["moves"].get(slot.id, 0)
    ids[0] = v["species"].get(p.species.id, 0)
    ids[1] = v["abilities"].get(p.ability or "", 0)
    ids[2] = v["items"].get(p.item or "", 0)


def _field(battle: Battle, me: int, out: np.ndarray, off: int) -> None:
    w = battle.field.weather
    if w in _WEATHER_I:
        out[off + _WEATHER_I[w]] = 1.0
    o = off + len(WEATHERS)
    out[o] = (battle.field.weather_turns or 0) / 8.0
    out[o + 1] = float(bool(w) and battle.field.weather_turns is None)
    o += 2
    for side in (battle.sides[me], battle.sides[1 - me]):
        c = side.conditions
        out[o] = (c["spikes"].get("layers", 1) / 3.0) if "spikes" in c else 0.0
        for j, name in enumerate(SIDE_CONDITIONS[1:]):
            out[o + 1 + j] = float(name in c)
        out[o + len(SIDE_CONDITIONS)] = float("wish" in side.slot_conditions)
        o += len(SIDE_CONDITIONS) + 1
    out[o] = battle.turn / 100.0
    kind = battle.request(me).kind
    out[o + 1 + (0 if kind == "move" else 1 if kind == "switch" else 2)] = 1.0


def _rules_vec(rules: Rules) -> np.ndarray:
    vec = getattr(rules, "_sf_vec", None)
    if vec is None:
        vec = np.asarray(rules.vector(), dtype=np.float32)
        try:
            rules._sf_vec = vec
        except AttributeError:
            pass
    return vec


def encode_state(battle: Battle, me: int, mech: str = "full") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-information encoding of ``battle`` from ``me``'s point of view (see the module docstring).
    ``mech``: "full", "nobench" (mechanics blocks without their switch-in numbers, most of their cost) or "none" (both
    blocks left at zero): the cheaper variants of the encoder ablation. A network trained with a variant (vq_net
    ``mech``) masks the same part, so its evaluator can skip computing it."""
    if mech not in ("full", "nobench", "none"):
        raise ValueError(f"mech {mech!r}: full, nobench or none")
    dex, v = battle.dex, vocab()
    num = np.zeros((2 * MAX_TEAM, MON_DIM), dtype=np.float32)
    ids = np.zeros((2 * MAX_TEAM, N_IDS), dtype=np.int64)
    sides = (battle.sides[me], battle.sides[1 - me])
    actives = [s.active if s.active is not None and not s.active.fainted else None for s in sides]
    for k, side in enumerate(sides):
        for p in side.team[:MAX_TEAM]:
            row = k * MAX_TEAM + p.position
            _mon_row(dex, p, actives[1 - k], num[row], ids[row], v)
    glob = np.zeros(GLOB_DIM, dtype=np.float32)
    if mech != "none":
        bench = mech == "full"
        oa, ob = observe(battle, me), observe(battle, 1 - me)
        glob[:MECH_DIM] = mechanics_block({**oa, "opp": ob["me"]}, dex, battle.rules, bench=bench)
        glob[MECH_DIM:2 * MECH_DIM] = mechanics_block({**ob, "opp": oa["me"]}, dex, battle.rules, bench=bench)
    _field(battle, me, glob, 2 * MECH_DIM)
    glob[2 * MECH_DIM + FIELD_DIM:] = _rules_vec(battle.rules)
    return np.nan_to_num(num), ids, np.nan_to_num(glob)


def hp_rule_rows(mon_num: np.ndarray, chunk: int = 65536) -> np.ndarray:
    """The search's HP rule ((our HP fractions - theirs) / team size) of encoded rows [N, 12, MON_DIM]."""
    out = np.zeros(len(mon_num), dtype=np.float64)
    for i in range(0, len(mon_num), chunk):
        m = mon_num[i:i + chunk].astype(np.float32)
        alive = m[..., PRESENT_COL] * (1.0 - m[..., FAINTED_COL])
        hp = m[..., HP_COL] * alive
        n = np.maximum(np.maximum(m[:, :MAX_TEAM, PRESENT_COL].sum(1), m[:, MAX_TEAM:, PRESENT_COL].sum(1)), 1.0)
        out[i:i + chunk] = (hp[:, :MAX_TEAM].sum(1) - hp[:, MAX_TEAM:].sum(1)) / n
    return out