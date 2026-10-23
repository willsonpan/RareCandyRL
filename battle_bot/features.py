"""Step 1 - turn what a side may see into network inputs, and map actions to policy outputs.

Everything here works from ``engine.observe(battle, side)`` (a dict) and the ``Request`` the battle sends that
side; nothing may read the ``Battle`` object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from engine.actions import Action, Request
from engine.bag import BAG_ITEMS
from engine.dex import Dex, move_category, move_numbers
from engine.effects import MOVES as MOVE_HOOKS
from engine.observe import PUBLIC_VOLATILES
from engine.rules import Rules
from heuristics.score import score_legal_actions

from .mech import MECH_BENCH_KEYS, MECH_CTX_KEYS, MECH_DIM, MECH_MOVE_KEYS, mechanics_block  # noqa: F401

# ---------------------------------------------------------------- vocabularies (fixed order = fixed tensor layout)
TYPES = ["Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground", "Flying",
         "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel"]
CATEGORIES = ["Physical", "Special", "Status"]
STATUSES = ["brn", "par", "psn", "tox", "slp", "frz"]
BOOST_KEYS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
STAT_KEYS = ["atk", "def", "spa", "spd", "spe"]
VOLATILES = sorted(PUBLIC_VOLATILES | {"choicelock"})      # choicelock is only ever visible on our own side
WEATHERS = ["raindance", "sunnyday", "sandstorm", "hail"]
SIDE_CONDITIONS = ["reflect", "lightscreen", "safeguard", "mist"]       # + spikes layers and wish, see side_block
PHASES = ["start", "preview", "move", "switch", "midturn_switch", "ended"]
MAX_TEAM = 6
MAX_MOVES = 4
assert (MAX_TEAM, MAX_MOVES) == (6, 4)                  # mech.py is written for these sizes
STAT6 = ["hp", "atk", "def", "spa", "spd", "spe"]


def _union(attr: str) -> list[str]:
    out: set[str] = set()
    for gen in (1, 2, 3):
        out |= set(getattr(Dex.load(gen), attr))
    return sorted(out)


# identities that matter for decisions: abilities, held items, and moves with special engine behaviour (hooks)
ABILITY_VOCAB = _union("abilities")
ITEM_VOCAB = _union("items")
HOOK_MOVES = sorted(MOVE_HOOKS)
VOLATILE_EFFECTS = ["confusion", "leechseed", "substitute", "taunt", "encore", "curse", "destinybond", "perishsong",
                    "attract", "yawn", "focusenergy", "nightmare", "torment"]
SIDE_EFFECTS = ["spikes", "reflect", "lightscreen", "safeguard", "mist"]

# ---------------------------------------------------------------- block sizes -> OBS_DIM
MOVE_EFFECT_DIM = (2 + len(STATUSES) + len(VOLATILE_EFFECTS) + 1 + 2 * len(BOOST_KEYS) + 6 + len(WEATHERS)
                   + len(SIDE_EFFECTS) + 6 + len(STATUSES) + 2 + 2 * len(BOOST_KEYS) + 1)
MOVE_BASE_DIM = 1 + len(TYPES) + len(CATEGORIES) + 3                 # present, type, category, power, acc, pp
MATCH_DIM = 3                                                          # vs the opposing active: effectiveness, immune, STAB
MOVE_DIM = MOVE_BASE_DIM + MATCH_DIM + MOVE_EFFECT_DIM + len(HOOK_MOVES)   # + matchup + effects + special-move identity
MON_MATCH_DIM = 4      # best own move vs their active, their active's types vs this Pokemon (stage / immunity each)
MON_HEAD = 5                                             # present, revealed, hp, fainted, active
IDENTITY_DIM = len(STAT6) + len(ABILITY_VOCAB) + len(ITEM_VOCAB)     # base stats, ability, item
_OWN_HEAD = MON_HEAD + len(STATUSES) + len(TYPES) + len(BOOST_KEYS) + len(STAT_KEYS) + 1 + len(VOLATILES) + IDENTITY_DIM
_FOE_HEAD = MON_HEAD + len(STATUSES) + len(TYPES) + len(BOOST_KEYS) + len(VOLATILES) + IDENTITY_DIM
OWN_DIM = _OWN_HEAD + MAX_MOVES * MOVE_DIM               # active Pokemon: full move descriptions
FOE_DIM = _FOE_HEAD + MAX_MOVES * MOVE_DIM
OWN_BENCH_DIM = _OWN_HEAD + MON_MATCH_DIM + MAX_MOVES * MOVE_BASE_DIM    # team blocks: matchup + compact moves
FOE_BENCH_DIM = _FOE_HEAD + MON_MATCH_DIM + MAX_MOVES * MOVE_BASE_DIM
SIDE_DIM = 1 + len(SIDE_CONDITIONS) + 1                  # spikes layers / 3, conditions, wish pending
FIELD_DIM = len(WEATHERS) + 2 + 2 * SIDE_DIM + 1 + len(PHASES)
# mechanics block (heuristics.score.tactical_view): damage / KO / speed / race numbers the net could not otherwise
# compute (the damage formula and stat estimates are not something to rediscover from win / loss alone)
# (MECH_* keys / MECH_DIM / mechanics_block live in mech.py, which needs no PyTorch: the V network uses them too)
# layout: [our active, their active] (copies, so the move-slot logits line up with a fixed place in the input)
#         + our 6 Pokemon by team position + their 6 by team position + field + mechanics block
STATE_DIM = OWN_DIM + FOE_DIM + MAX_TEAM * OWN_BENCH_DIM + MAX_TEAM * FOE_BENCH_DIM + FIELD_DIM + MECH_DIM
# Greedy's own score for every base action slot (4 moves, Struggle, recharge, 6 switches): relative to its best action
# and scaled, plus a flag on its choice. The policy starts from Greedy's ranking and learns where to deviate.
GREEDY_SLOTS = 12
GREEDY_SCALE = 200.0          # Greedy score units: best-vs-other gaps have a median ~80, 90th percentile ~200
GREEDY_DIM = 2 * GREEDY_SLOTS
OBS_DIM = STATE_DIM + GREEDY_DIM


@dataclass
class FeatureBatch:
    """All network inputs for one decision (or a stacked batch of decisions).

    Fields:
        obs_vec        float tensor [OBS_DIM] (or [B, OBS_DIM]) from ``encode_observation``
        rules_vec      float tensor [Rules.vector_size()] from ``encode_rules``
        action_mask    bool tensor [n_actions]; True where the action is legal now
        legal_actions  the original ``list[Action]`` from ``request.actions``
    """

    obs_vec: Any
    rules_vec: Any
    action_mask: Any
    legal_actions: list[Action]


class ActionIndexer:
    """Fixed numbering of every possible action, so the policy head has one logit per action.

    Layout:
        [0 .. max_moves-1]                        move slot i                (Action("move", i))
        [max_moves]                               Struggle                   (Action("move", -1))
        [max_moves+1]                             recharge                   (Action("recharge"))
        [switch_base .. switch_base+max_team-1]   switch to / lead with team member j (Action("switch", j))
        [item_base ..]                            bag item k on member j     (only when ``max_bag_item_kinds``)
    """

    def __init__(self, dex: Dex, *, max_moves: int = MAX_MOVES, max_team: int = MAX_TEAM,
                 max_bag_item_kinds: int | None = None) -> None:
        """Build the layout above."""
        self.dex = dex
        self.max_moves = max_moves
        self.max_team = max_team
        self.max_bag_item_kinds = max_bag_item_kinds
        self.struggle_index = max_moves
        self.recharge_index = max_moves + 1
        self.switch_base = max_moves + 2
        self.item_base = self.switch_base + max_team
        self.bag_item_ids = sorted(BAG_ITEMS)[:max_bag_item_kinds] if max_bag_item_kinds else []
        self.n_actions = self.item_base + len(self.bag_item_ids) * max_team

    def action_to_index(self, action: Action) -> int:
        """Return the logit index of one ``Action`` (ValueError for an action the layout cannot express)."""
        if action.kind == "move":
            return self.struggle_index if action.index == -1 else action.index
        if action.kind == "recharge":
            return self.recharge_index
        if action.kind == "switch":
            return self.switch_base + action.index
        if action.kind == "item":
            if action.item_id not in self.bag_item_ids:
                raise ValueError(f"bag item {action.item_id!r} has no slot (set max_bag_item_kinds)")
            k = self.bag_item_ids.index(action.item_id)
            return self.item_base + k * self.max_team + action.index
        raise ValueError(f"unknown action kind: {action}")

    def try_index(self, action: Action) -> int | None:
        """Like ``action_to_index`` but None for an action this layout cannot express (a bag item without a slot,
        when the rules allow bag items but the net was built without them)."""
        try:
            return self.action_to_index(action)
        except ValueError:
            return None

    def index_to_action(self, index: int, request: Request) -> Action:
        """Return the legal ``Action`` in ``request.actions`` whose index is ``index``."""
        for action in request.actions:
            if self.try_index(action) == index:
                return action
        raise ValueError(f"index {index} is not legal: {request.actions}")

    def build_mask(self, request: Request) -> Any:
        """Bool tensor of length ``n_actions``: True for every legal action this layout can express.

        Actions without a slot (bag items for a layout without them) are left out: the net simply never uses
        them. A request always keeps at least one expressible action (a move, Struggle, recharge or switch).
        """
        mask = torch.zeros(self.n_actions, dtype=torch.bool)
        for action in request.actions:
            i = self.try_index(action)
            if i is not None:
                mask[i] = True
        return mask


# ---------------------------------------------------------------- small helpers
def one_hot(value: Any, vocab: list) -> list[float]:
    """1.0 at ``value``'s position in ``vocab`` (all zeros if absent or None)."""
    return [1.0 if value == v else 0.0 for v in vocab]


def multi_hot(values: Any, vocab: list) -> list[float]:
    """1.0 at every position of ``vocab`` that appears in ``values``."""
    s = set(values or [])
    return [1.0 if v in s else 0.0 for v in vocab]


def boosts_block(boosts: dict | None) -> list[float]:
    """Stat stages scaled to [-1, 1]; missing keys are 0 (the opponent's dict may be empty)."""
    b = boosts or {}
    return [float(b.get(k, 0)) / 6.0 for k in BOOST_KEYS]


def volatiles_block(volatiles: Any) -> list[float]:
    """Public volatile conditions as flags; ``volatiles`` is a list of {"id": ...} dicts (or of ids)."""
    ids = {v.get("id") if isinstance(v, dict) else v for v in volatiles or []}
    return multi_hot(ids, VOLATILES)


def _boosts(b: dict | None, scale: float = 1.0) -> list[float]:
    b = b or {}
    return [scale * float(b.get(k, 0)) / 2.0 for k in BOOST_KEYS]


def move_effects(m: Any) -> list[float]:
    """What a dex ``Move`` does beyond type / power (``MOVE_EFFECT_DIM`` floats): priority, target, status,
    volatile, stalling, stat changes, healing / drain / recoil, multi-hit, high crit, weather, hazards / screens,
    Wish, switching, self-KO, OHKO, fixed damage, secondary effects and Sleep Talk usability."""
    if m is None:
        return [0.0] * MOVE_EFFECT_DIM
    self_target = m.target == "self"
    self_boosts = (m.boosts if self_target else None) or (m.self_effect or {}).get("boosts")
    foe_boosts = None if self_target else m.boosts
    heal = (m.heal[0] / m.heal[1]) if m.heal else 0.0
    drain = (m.drain[0] / m.drain[1]) if m.drain else 0.0
    recoil = (m.recoil[0] / m.recoil[1]) if m.recoil else 0.0
    hits = (sum(m.multihit) / 2 if isinstance(m.multihit, (tuple, list)) else m.multihit) if m.multihit else 1
    sec_status, flinch, confusion = [0.0] * len(STATUSES), 0.0, 0.0
    sec_foe, sec_self = [0.0] * len(BOOST_KEYS), [0.0] * len(BOOST_KEYS)
    for sec in (m.secondaries or ((m.secondary,) if m.secondary else ())):
        ch = float(sec.get("chance", 100)) / 100.0
        if sec.get("status") in STATUSES:
            sec_status[STATUSES.index(sec["status"])] = ch
        if sec.get("volatileStatus") == "flinch":
            flinch = ch
        if sec.get("volatileStatus") == "confusion":
            confusion = ch
        if sec.get("boosts"):
            sec_foe = [a + b for a, b in zip(sec_foe, _boosts(sec["boosts"], ch))]
        if (sec.get("self") or {}).get("boosts"):
            sec_self = [a + b for a, b in zip(sec_self, _boosts(sec["self"]["boosts"], ch))]
    vol = m.volatile_status
    return ([m.priority / 5.0, float(self_target)] + one_hot(m.status, STATUSES)
            + one_hot(vol, VOLATILE_EFFECTS) + [float(m.stalling_move)]
            + _boosts(self_boosts) + _boosts(foe_boosts)
            + [heal, drain, recoil, float(hits) / 5.0, float(m.crit_ratio > 1), float(bool(m.ohko))]
            + one_hot(m.weather, WEATHERS) + one_hot(m.side_condition, SIDE_EFFECTS)
            + [float(m.slot_condition == "wish"), float(bool(m.self_switch)), float(bool(m.force_switch)),
               float(bool(m.selfdestruct)), float(m.damage is not None), float(m.sleep_usable)]
            + sec_status + [flinch, confusion] + sec_foe + sec_self + [float(m.base_id in MOVE_HOOKS)])


def move_block(move: Any, dex: Dex | None = None, full: bool = True, att_types: list[str] | None = None,
               def_types: list[str] | None = None, rules: Any = None) -> list[float]:
    """One move: [present, type, category, power/150, accuracy/100, pp ratio, effects, special-move identity];
    zeros if None.

    ``move`` is an own move dict from ``observe`` (has pp / maxpp; its type / power are the real ones, e.g. for
    Hidden Power) or a dex ``Move`` for a revealed opponent move (PP unknown -> 1.0).
    """
    if move is None:
        return [0.0] * (MOVE_DIM if full else MOVE_BASE_DIM)
    if isinstance(move, dict):
        mtype, cat = move.get("type"), move.get("category")
        bp, acc = move.get("basePower", 0), move.get("accuracy", True)
        pp, maxpp = move.get("pp"), move.get("maxpp")
        data = dex.moves.get(move.get("id")) if dex is not None else None
    else:
        mtype, cat = move.type, move_category(move, rules)       # rules: category_rule / move_numbers / knock_off_rule
        bp, acc = move_numbers(move, rules)
        pp = maxpp = None
        data = move
    acc_f = 1.0 if acc is True else float(acc or 0) / 100.0
    pp_f = 1.0 if not maxpp else float(pp or 0) / float(maxpp)
    base = [1.0] + one_hot(mtype, TYPES) + one_hot(cat, CATEGORIES) + [float(bp or 0) / 150.0, acc_f, pp_f]
    if not full:
        return base
    hook_id = data.base_id if data is not None else None
    return (base + _match(dex, mtype, att_types, def_types, cat) + move_effects(data)
            + one_hot(hook_id, HOOK_MOVES))


def _match(dex: Dex | None, mtype: str | None, att_types: list[str] | None, def_types: list[str] | None,
           category: str | None) -> list[float]:
    """[type effectiveness stage / 2, immune, STAB] of a damaging move against the opposing active Pokemon."""
    if dex is None or not mtype or not def_types or category == "Status":
        return [0.0, 0.0, 0.0]
    immune = dex.type_immune(mtype, def_types)
    stage = 0 if immune else dex.effectiveness(mtype, def_types)
    return [stage / 2.0, float(immune), float(bool(att_types) and mtype in att_types)]


def mon_match(dex: Dex, mon_types: list[str] | None, mon_moves: list[tuple[str, str]], foe_types: list[str] | None
              ) -> list[float]:
    """How a Pokemon matches up with the opposing active one (public types only):
    [best stage of its damaging moves / 2, all its damaging moves blocked, best stage of the foe's types against it
    / 2, immune to all of the foe's types]."""
    if not mon_types or not foe_types:
        return [0.0] * MON_MATCH_DIM
    stages = [(-9 if dex.type_immune(t, foe_types) else dex.effectiveness(t, foe_types))
              for t, cat in mon_moves if t and cat != "Status"]
    best = max(stages) if stages else 0
    back = [(-9 if dex.type_immune(t, mon_types) else dex.effectiveness(t, mon_types)) for t in foe_types]
    worst = max(back)
    return [max(best, -2) / 2.0, float(bool(stages) and best == -9), max(worst, -2) / 2.0, float(worst == -9)]


def identity_block(p: dict, dex: Dex, known: bool) -> list[float]:
    """Base stats / 255, ability and held item (one-hot); for the opponent only what has been revealed."""
    if not known:
        return [0.0] * IDENTITY_DIM
    sp = dex.species.get(p.get("species"))
    base = [float(sp.base_stats[s]) / 255.0 for s in STAT6] if sp is not None else [0.0] * len(STAT6)
    return base + one_hot(p.get("ability"), ABILITY_VOCAB) + one_hot(p.get("item"), ITEM_VOCAB)


def _moves_by_name(dex: Dex) -> dict[str, Any]:
    """Display name -> dex Move, cached on the dex (revealed opponent moves are reported by name)."""
    cache = getattr(dex, "_bb_moves_by_name", None)
    if cache is None:
        cache = {m.name: m for m in dex.moves.values()}
        dex._bb_moves_by_name = cache
    return cache


def encode_own_mon(p: dict | None, dex: Dex, full: bool = True, foe_types: list[str] | None = None) -> list[float]:
    """One of our Pokemon (everything is known): ``OWN_DIM`` floats (``OWN_BENCH_DIM`` with ``full=False``,
    compact moves); all zeros for an empty slot."""
    if p is None:
        return [0.0] * (OWN_DIM if full else OWN_BENCH_DIM)
    stats = p.get("stats") or {}
    moves = list(p.get("moves") or [])[:MAX_MOVES]
    out = [1.0, float(bool(p.get("revealed"))), float(p.get("hp", 0)) / float(p.get("maxhp") or 1),
           float(bool(p.get("fainted"))), float(bool(p.get("isActive")))]
    out += one_hot(p.get("status"), STATUSES) + multi_hot(p.get("types"), TYPES) + boosts_block(p.get("boosts"))
    out += [float(stats.get(k, 0)) / 500.0 for k in STAT_KEYS] + [float(p.get("maxhp") or 0) / 700.0]
    out += volatiles_block(p.get("volatiles"))
    out += identity_block(p, dex, True)
    if not full:
        out += mon_match(dex, p.get("types"), [(m.get("type"), m.get("category")) for m in moves], foe_types)
    for j in range(MAX_MOVES):
        out += move_block(moves[j] if j < len(moves) else None, dex, full, p.get("types"), foe_types)
    return out


def encode_foe_mon(p: dict | None, dex: Dex, full: bool = True, my_types: list[str] | None = None,
                   rules: Any = None) -> list[float]:
    """One opponent Pokemon from public info only: ``FOE_DIM`` floats. An unrevealed member is present=1,
    revealed=0 and otherwise zero; an empty slot (smaller team) is all zeros."""
    size = FOE_DIM if full else FOE_BENCH_DIM
    if p is None:
        return [0.0] * size
    revealed = bool(p.get("revealed"))
    hp = p.get("hpPct", 0.0 if p.get("fainted") else 100.0)
    out = [1.0, float(revealed), float(hp) / 100.0, float(bool(p.get("fainted"))), float(bool(p.get("isActive")))]
    if not revealed:
        return out + [0.0] * (size - len(out))
    out += one_hot(p.get("status"), STATUSES) + multi_hot(p.get("types"), TYPES) + boosts_block(p.get("boosts"))
    out += volatiles_block(p.get("volatiles"))
    out += identity_block(p, dex, True)
    by_name = _moves_by_name(dex)
    known = [by_name.get(n) for n in (p.get("revealedMoves") or [])][:MAX_MOVES]
    if not full:
        # bench: how it matches up with OUR active Pokemon (its STAB types stand in for unknown moves)
        out += mon_match(dex, p.get("types"), [(t, "Physical") for t in p.get("types") or []], my_types)
    for j in range(MAX_MOVES):
        out += move_block(known[j] if j < len(known) else None, dex, full, p.get("types"), my_types, rules)
    return out


def side_block(side: dict) -> list[float]:
    """Spikes layers / 3, screen-type conditions, and a pending Wish."""
    cond = side.get("conditions") or {}
    spikes = float((cond.get("spikes") or {}).get("layers", 0)) / 3.0
    return [spikes] + [1.0 if c in cond else 0.0 for c in SIDE_CONDITIONS] + [float(bool(side.get("wish")))]


def _by_position(team: list[dict]) -> list[dict | None]:
    """Team in stable ``position`` order, padded to ``MAX_TEAM`` with None."""
    slots: list[dict | None] = [None] * MAX_TEAM
    for i, p in enumerate(team or []):
        pos = p.get("position", i)
        if 0 <= pos < MAX_TEAM:
            slots[pos] = p
    return slots


def _active(team: list[dict]) -> dict | None:
    return next((p for p in team or [] if p.get("isActive")), None)


def greedy_block(obs: dict[str, Any], request: Request, dex: Dex, indexer: "ActionIndexer",
                 rules: Any = None) -> list[float]:
    """``GREEDY_DIM`` floats: per base action slot, (Greedy score - its best score) / GREEDY_SCALE clipped to
    [-1, 0] (-1 = illegal or hopeless), then a 1 on Greedy's choice(s). Public information only, like Greedy."""
    rel, best = [-1.0] * GREEDY_SLOTS, [0.0] * GREEDY_SLOTS
    scored = score_legal_actions(obs, request, dex, rules=rules) if request.actions else []
    if not scored:
        return rel + best
    top = max(s for _, s in scored)
    for action, s in scored:
        i = indexer.try_index(action)
        if i is None or i >= GREEDY_SLOTS:
            continue
        rel[i] = max(-1.0, (s - top) / GREEDY_SCALE) if s > -1e8 else -1.0
        best[i] = 1.0 if s == top and s > -1e8 else 0.0
    return rel + best


def encode_observation(obs: dict[str, Any], dex: Dex, rules: Any = None) -> Any:
    """Public observation -> float tensor of length ``OBS_DIM``.

    Layout: our active Pokemon, their active Pokemon (repeated up front so "move slot i" always has its move at
    the same input position), then our 6 and their 6 Pokemon by team position (switch targets), then the field,
    then the mechanics block (damage / KO / speed numbers for every move and switch).
    """
    mine, theirs = _active(obs["me"]["team"]), _active(obs["opp"]["team"])
    my_types = (mine or {}).get("types")
    foe_types = (theirs or {}).get("types") if theirs and theirs.get("revealed") else None
    obs_rules = obs.get("rules")
    if obs_rules is not None and not hasattr(obs_rules, "get"):
        obs_rules = None
    vec: list[float] = (encode_own_mon(mine, dex, foe_types=foe_types)
                        + encode_foe_mon(theirs, dex, my_types=my_types, rules=obs_rules))
    for p in _by_position(obs["me"]["team"]):
        vec += encode_own_mon(p, dex, full=False, foe_types=foe_types)
    for p in _by_position(obs["opp"]["team"]):
        vec += encode_foe_mon(p, dex, full=False, my_types=my_types, rules=obs_rules)
    turns = obs.get("weatherTurns")
    vec += one_hot(obs.get("weather"), WEATHERS)
    vec += [float(turns or 0) / 8.0, float(bool(obs.get("weather")) and turns is None)]   # timer / permanent
    vec += side_block(obs["me"]) + side_block(obs["opp"])
    vec += [float(obs.get("turn", 0)) / 100.0] + one_hot(obs.get("phase"), PHASES)
    vec += mechanics_block(obs, dex, rules)
    assert len(vec) == STATE_DIM, (len(vec), STATE_DIM)
    arr = np.nan_to_num(np.asarray(vec, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    return torch.from_numpy(arr)


_RULES_CACHE: dict[str, Any] = {}


def encode_rules(rules: Any) -> Any:
    """Active rules -> float tensor of length ``Rules.vector_size()``.

    ``obs["rules"]`` is the flat ``Rules.values`` dict (not {"preset", "values"}), so it is passed as ``values``.
    """
    if isinstance(rules, dict):
        key = repr(sorted(rules.get("values", rules).items()))
        vec = _RULES_CACHE.get(key)
        if vec is None:
            vec = torch.tensor(Rules(values=rules.get("values", rules)).vector(), dtype=torch.float32)
            if len(_RULES_CACHE) > 4096:
                _RULES_CACHE.clear()
            _RULES_CACHE[key] = vec
        return vec
    vec = getattr(rules, "_bb_vector", None)          # a Rules object: computed once and kept on it
    if vec is None:
        vec = torch.tensor(rules.vector(), dtype=torch.float32)
        try:
            rules._bb_vector = vec
        except AttributeError:
            pass
    return vec


def build_features(obs: dict[str, Any], request: Request, dex: Dex,
                   indexer: ActionIndexer, rules: Any = None) -> FeatureBatch:
    """Bundle the observation, rules and legal-action mask for one decision."""
    return FeatureBatch(
        obs_vec=torch.cat([encode_observation(obs, dex, rules),
                           torch.tensor(greedy_block(obs, request, dex, indexer, rules), dtype=torch.float32)]),
        rules_vec=encode_rules(rules if rules is not None else obs["rules"]),
        action_mask=indexer.build_mask(request),
        legal_actions=list(request.actions),
    )
