"""Rollout search: the battle bot. At each decision it guesses the opponent's hidden information, plays each candidate
move a few turns ahead in every guess, and keeps the move whose positions end up best. No PyTorch needed unless a V
network scores the rollout ends.

At one decision of side ``me``, for each candidate action:
    1. guess a world: a copy of the battle in which everything ``me`` has not seen about the opponent is re-drawn
       (determinize.py), or drawn from the opponent filter (particles.py) when one is given;
    2. play the candidate; the opponent plays what Greedy would play in that world;
    3. Greedy plays both sides for ``depth`` more steps (0 = to the end of the game);
    4. score the end from ``me``'s side: +1 / -1 / 0 if the game ended, else the HP rule (our HP fractions minus theirs,
       over the team size), a value.py judge (``value_path``) or the V network (``vq_path``: all rollout ends of a
       decision in one batched call).
``Q(a)`` is the mean over ``rollouts`` worlds; every candidate is played in the same worlds with the same seeds (common
random numbers). The search leaves the default move (Greedy's) only for a candidate at least ``min_gap`` better.

Depth convention: ``depth`` counts the steps AFTER the searched one, so a rollout makes depth + 1 Battle.step calls.
``sharp`` (depth 2) scores positions 3 steps ahead, like QBench's hp3 / v3 and afterstate depth 3; ``sharp_d1``
(depth 1) matches hp2 / v2 and afterstate depth 2.

Measured against Greedy (800 paired games each, seed 7600000): ``sharp`` 80.8% +- 2.7% on gen 3 OU and 71.4% +- 3.1%
under random rule sets; twice the worlds (``sharp_deep``) +1.4% +- 3.0% for 2.1x the time. The search is limited by
bias (the HP rule, Greedy rollouts, the guesses), not by rollout noise.
``fair=False`` searches the real battle (knows the hidden information): for comparison only.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from engine import Battle, observe
from engine.actions import Action
from engine.rng import BattleRNG
from heuristics.score import pick, score_legal_actions

from .costs import COUNTS
from .determinize import determinize


Policy = Callable[[Battle, int], "Action | None"]     # (battle, side) -> action
WorldFn = Callable[[int], Battle]                     # rollout seed -> a fresh guessed world


@dataclass
class SearchConfig:
    rollouts: int = 16           # guessed worlds per decision (every candidate is played in the same worlds)
    depth: int = 4               # steps played after the searched one before scoring (0 = to the end)
    candidates: int = 3          # search the base policy's top N actions (0 = every legal action)
    temperature: float = 0.05    # softmax(Q / temperature), reported in SearchResult.probs
    base_mode: str = "greedy"    # heuristics.score mode of every other decision (the opponent, the rollouts)
    fair: bool = True            # re-draw the opponent's hidden information before every rollout
    min_gap: float = 0.03        # leave the default action only for a candidate at least this much better
    min_z: float = 0.0           # ... and at least this many standard errors better (0 = min_gap alone; z > 0 lost)
    skip_gap: float = 80.0       # Greedy's best beats its 2nd by this many score units: no search (0 = never)
    skip_rollouts: int = 4       # rollouts of the default action alone for the value of a skipped decision
    batch: int = 4               # rollouts per round; stop once no candidate can still beat the default by min_gap
    stop_z: float = 1.5          # "can still": mean gain + stop_z x its standard error >= min_gap (0 = never stop)
    max_turn: int = 100          # no search from this turn on (stalled games); the base policy plays (0 = no cap)
    value_path: str = ""         # value.py judge scoring rollout ends; "" = the HP rule
    reveal: str = "none"         # DIAGNOSTIC, cheats: keep part of the real hidden information (determinize ``keep``)
    vq_path: str = ""            # V network (vq_net.py) scoring non-terminal rollout ends, batched; overrides value_path
    pf_particles: int = 0        # > 0: worlds from the opponent filter (particles.py) with this many particles
    pf_history: int = 8          # the filter weighs the opponent's last N executed actions
    pf_eps: float = 0.05         # the filter's probability that the opponent did not play Greedy's choice

    def __post_init__(self) -> None:
        if self.reveal not in REVEALS:
            raise ValueError(f"reveal {self.reveal!r}: choose one of {REVEALS}")


REVEALS = ("none", "seen", "bench", "seen_moves", "seen_item", "seen_stats")

# Named search budgets. "fast" (4 worlds x 2 steps after the move, Greedy's top 3) for behaviour policies; "sharp"
# (8 worlds x 2 steps, Greedy's top 6, every decision searched) is the strongest measured; sharp_d1 / sharp_d3 are the
# same with 1 / 3 steps after the move (depth controls, and sharp_d1 is the leaf depth V was trained on).
PRESETS: dict[str, dict[str, Any]] = {
    "fast": dict(rollouts=4, depth=2, stop_z=0.0),
    "sharp": dict(rollouts=8, depth=2, stop_z=0.0, skip_gap=0.0, candidates=6),
    "sharp_d1": dict(rollouts=8, depth=1, stop_z=0.0, skip_gap=0.0, candidates=6),
    "sharp_d3": dict(rollouts=8, depth=3, stop_z=0.0, skip_gap=0.0, candidates=6),
    "sharp_deep": dict(rollouts=16, depth=2, stop_z=0.0, skip_gap=0.0, candidates=6),
    "default": {},
    "deep": dict(rollouts=32, depth=4),
    "long": dict(rollouts=16, depth=6),
}


def make_config(preset: str = "default", **overrides: Any) -> SearchConfig:
    """``SearchConfig`` of a named preset; any override that is not None replaces the preset's value."""
    if preset not in PRESETS:
        raise ValueError(f"unknown search preset {preset!r}; choose one of {sorted(PRESETS)}")
    values = dict(PRESETS[preset])
    values.update({k: v for k, v in overrides.items() if v is not None})
    return SearchConfig(**values)


def config_from_spec(spec: str, **extra: Any) -> SearchConfig:
    """A config from a short name: ``<preset>[+priv][@field=value,...][:checkpoint]``, e.g. sharp, sharp+priv,
    sharp_d1@min_gap=0.01, sharp:checkpoints/vq_aft.pt (V scores the rollout ends), sharp@pf_particles=32."""
    body, _, ckpt = spec.partition(":")
    body, _, opts = body.partition("@")
    priv = body.endswith("+priv")
    preset = body[: -len("+priv")] if priv else body
    if preset not in PRESETS:
        raise ValueError(f"unknown procedure or search preset {preset!r} in {spec!r}; presets: {sorted(PRESETS)}")
    base, over = SearchConfig(), {}
    for part in filter(None, (x.strip() for x in opts.split(","))):
        key, sep, val = part.partition("=")
        key = key.strip()
        if not sep or not hasattr(base, key):
            raise ValueError(f"{spec!r}: bad override {part!r} (use field=value with a SearchConfig field)")
        kind = type(getattr(base, key))
        over[key] = val.strip().lower() in ("1", "true", "yes") if kind is bool else kind(val.strip())
    if ckpt:
        over["vq_path"] = ckpt
    return make_config(preset, **{"fair": not priv, **over, **extra})


def add_search_arguments(parser: Any) -> None:
    """The search-budget command-line flags shared by search_eval / train_value. An explicit flag overrides the preset."""
    parser.add_argument("--search-preset", choices=sorted(PRESETS), default="default",
                        help="search budget: fast, sharp (the strongest measured), sharp_d1 / sharp_d3 (1 / 3 steps "
                             "after the move), sharp_deep, default, deep, long")
    parser.add_argument("--rollouts", type=int, default=None, help="guessed worlds per decision (overrides the preset)")
    parser.add_argument("--depth", type=int, default=None, help="steps after the searched one (0 = to the end)")
    parser.add_argument("--candidates", type=int, default=None, help="Greedy's top N actions (0 = all)")
    parser.add_argument("--min-gap", type=float, default=None,
                        help="leave Greedy's choice only for an action at least this much better")
    parser.add_argument("--min-z", type=float, default=None,
                        help="... and at least this many standard errors better (0 = min-gap alone)")
    parser.add_argument("--skip-gap", type=float, default=None,
                        help="keep Greedy's choice without search when it leads its 2nd choice by this much (0 = never)")
    parser.add_argument("--stop-z", type=float, default=None,
                        help="stop rollouts early once no move can still beat the default (0 = always all rollouts)")
    parser.add_argument("--max-turn", type=int, default=None, help="no search from this turn on (0 = no cap)")
    parser.add_argument("--reveal", choices=REVEALS, default=None,
                        help="DIAGNOSTIC (cheats): keep part of the true hidden information in every guessed world")
    parser.add_argument("--vq", type=str, default=None, help="V network (vq_net.py) scoring the rollout ends")
    parser.add_argument("--pf", type=int, default=None, help="opponent filter (particles.py) with this many particles")


def config_from_args(a: Any, **extra: Any) -> SearchConfig:
    """Build the config from ``add_search_arguments`` flags (``extra``: temperature, fair, value_path ...)."""
    values = dict(rollouts=a.rollouts, depth=a.depth, candidates=a.candidates, min_gap=a.min_gap,
                  min_z=getattr(a, "min_z", None), skip_gap=a.skip_gap, stop_z=a.stop_z, max_turn=a.max_turn,
                  reveal=getattr(a, "reveal", None), vq_path=getattr(a, "vq", None), pf_particles=getattr(a, "pf", None))
    values.update(extra)
    return make_config(a.search_preset, **values)


@dataclass
class SearchResult:
    actions: list[Action]                        # searched actions, best base-policy score first
    q: list[float]                               # mean rollout score per action, in [-1, 1]
    probs: list[float] = field(default_factory=list)   # softmax(q / temperature)
    se: list[float] = field(default_factory=list)      # standard error of q[i] - q[default] over the shared rollouts
    value: float = 0.0                           # q of the chosen action
    best: Action | None = None                   # the chosen action: argmax q if it beats the default by min_gap
    default: Action | None = None                # what we would play without search (Greedy / own_policy)
    rollouts: int = 0                            # rollouts used per candidate (fewer when stopped early / skipped)
    skipped: bool = False                        # clear-cut decision: default kept without comparing candidates


_JUDGES: dict[str, Any] = {}
_VQ: dict[str, Any] = {}


def judge_for(cfg: SearchConfig) -> Any:
    """The value.py judge of ``cfg.value_path`` (loaded once per process), or None for the HP rule."""
    if not cfg.value_path:
        return None
    if cfg.value_path not in _JUDGES:
        from .value import load_judge
        _JUDGES[cfg.value_path] = load_judge(cfg.value_path)
    return _JUDGES[cfg.value_path]


def vq_for(cfg: SearchConfig) -> Any:
    """The V network of ``cfg.vq_path`` (vq_net.VQEvaluator, loaded once per process), or None."""
    if not cfg.vq_path:
        return None
    if cfg.vq_path not in _VQ:
        from .vq_net import VQEvaluator                  # PyTorch only when a network is used
        _VQ[cfg.vq_path] = VQEvaluator(cfg.vq_path)
    return _VQ[cfg.vq_path]


def leaf_value(battle: Battle, me: int, judge: Any = None) -> float:
    """+1 / -1 / 0 at the end of the game; otherwise the learned value (``judge``) or, without one,
    (our HP fractions - theirs) / team size."""
    if battle.ended:
        if battle.winner is None:
            return 0.0
        return 1.0 if battle.winner == me else -1.0
    if judge is not None:
        return judge(battle, me)
    mine, theirs = battle.sides[me].team, battle.sides[1 - me].team

    def total(team: list) -> float:
        return sum(p.hp / p.maxhp for p in team if not p.fainted and p.maxhp)

    return (total(mine) - total(theirs)) / float(max(1, len(mine), len(theirs)))


def base_action(battle: Battle, side: int, mode: str, rng: random.Random) -> Action | None:
    """The base policy's choice for ``side`` (None when the side has nothing to decide)."""
    req = battle.request(side)
    if req.kind in ("wait", "end") or not req.actions:
        return None
    COUNTS["greedy"] += 1
    return pick(observe(battle, side), req, battle.dex, mode=mode, rng=rng, rules=battle.rules)


def _step(battle: Battle, mode: str, rng: random.Random, fixed: dict[int, Action] | None = None,
          own: tuple[int, Policy] | None = None) -> None:
    choices: dict[int, Action] = {}
    for s in (0, 1):
        if fixed and s in fixed:
            choices[s] = fixed[s]
            continue
        if own is not None and s == own[0]:
            req = battle.request(s)
            a = own[1](battle, s) if req.kind not in ("wait", "end") and req.actions else None
        else:
            a = base_action(battle, s, mode, rng)
        if a is not None:
            choices[s] = a
    COUNTS["step"] += 1
    battle.step(choices)


def play_out(battle: Battle, me: int, action: Action, opp_action: Action | None, seed: int, cfg: SearchConfig,
             own_policy: Policy | None = None, inplace: bool = False) -> Battle:
    """The position after ``action`` (opponent: ``opp_action``) and ``cfg.depth`` more steps: the opponent plays Greedy,
    we play ``own_policy`` (default: Greedy too). ``inplace``: play on ``battle`` itself (only for a throwaway copy)."""
    c = battle if inplace else battle.clone()
    c.rng = BattleRNG(seed)
    if hasattr(c, "log_enabled"):
        c.log_enabled = False
    rng = random.Random(seed)
    fixed = {me: action}
    if opp_action is not None:
        fixed[1 - me] = opp_action
    own = (me, own_policy) if own_policy is not None else None
    _step(c, cfg.base_mode, rng, fixed)
    steps = 0
    while not c.ended and (cfg.depth <= 0 or steps < cfg.depth):
        _step(c, cfg.base_mode, rng, own=own)
        steps += 1
    return c


def rollout(battle: Battle, me: int, action: Action, opp_action: Action | None, seed: int,
            cfg: SearchConfig, own_policy: Policy | None = None, inplace: bool = False) -> float:
    """Score of one copy (``play_out``, then the HP rule or the value.py judge)."""
    return leaf_value(play_out(battle, me, action, opp_action, seed, cfg, own_policy, inplace), me, judge_for(cfg))


def softmax(values: list[float], temperature: float) -> list[float]:
    t = max(1e-6, float(temperature))
    m = max(values)
    e = [math.exp((v - m) / t) for v in values]
    z = sum(e)
    return [x / z for x in e]


def search(battle: Battle, me: int, cfg: SearchConfig, seed: int, own_policy: Policy | None = None,
           filt: Any = None) -> SearchResult | None:
    """Rollout values of ``me``'s candidate actions. None when there is no real choice (0 or 1 legal action) or the
    game is past ``cfg.max_turn``.

    Candidates: Greedy's top ``cfg.candidates`` actions. ``own_policy`` (optional): its choice becomes the default move
    (added as a candidate if new) and it plays our side in the rollouts. ``filt`` (particles.OpponentFilter, used when
    cfg.fair and cfg.pf_particles > 0): the worlds come from guesses weighted by what the opponent did."""
    req = battle.request(me)
    if req.kind in ("wait", "end") or len(req.actions) < 2:
        return None
    if cfg.max_turn and battle.turn >= cfg.max_turn:
        return None                                      # stalled game: no more search, the base policy plays
    obs = observe(battle, me)
    scored = score_legal_actions(obs, req, battle.dex, mode=cfg.base_mode, rules=battle.rules)
    COUNTS["greedy"] += 1
    order = sorted(range(len(scored)), key=lambda i: -scored[i][1])          # stable: ties keep request order
    if cfg.candidates > 0:
        order = order[: cfg.candidates]
    cands = [scored[i][0] for i in order]
    default = cands[0]
    if own_policy is not None:
        mine = own_policy(battle, me)
        if mine is not None:
            if mine not in cands:
                cands.append(mine)
            default = mine
    seed_rng = random.Random(seed)
    seeds = [seed_rng.randrange(2 ** 31) for _ in range(max(1, cfg.rollouts))]
    world_fn = None
    if filt is not None and cfg.fair and cfg.pf_particles > 0:
        world_fn = filt.worlds(battle, seeds, random.Random(seed + 0x5F3759DF))
    d = cands.index(default)
    sc = sorted((s for _, s in scored), reverse=True)
    if cfg.skip_gap > 0 and default == scored[order[0]][0] and sc[0] - sc[1] >= cfg.skip_gap:
        # clear-cut: Greedy's choice is far ahead; keep it and estimate only its value
        vals = _values(battle, me, [default], seeds[: max(1, cfg.skip_rollouts)], cfg, own_policy, world_fn)[0]
        v = sum(vals) / len(vals)
        return SearchResult(actions=[default], q=[v], probs=[1.0], se=[0.0], value=v, best=default, default=default,
                            rollouts=len(vals), skipped=True)
    values: list[list[float]] = [[] for _ in cands]
    step = max(1, cfg.batch) if cfg.stop_z > 0 else len(seeds)
    for start in range(0, len(seeds), step):
        for i, vs in enumerate(_values(battle, me, cands, seeds[start:start + step], cfg, own_policy, world_fn)):
            values[i] += vs
        n = len(values[0])
        if n >= len(seeds) or cfg.stop_z <= 0:
            continue
        hopeless = True                                  # can any candidate still beat the default by min_gap?
        for i in range(len(cands)):
            if i == d:
                continue
            diffs = [a - b for a, b in zip(values[i], values[d])]
            m = sum(diffs) / n
            sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / max(1, n - 1))
            if m + cfg.stop_z * sd / math.sqrt(n) >= cfg.min_gap:
                hopeless = False
                break
        if hopeless:
            break
    n = len(values[0])
    q = [sum(vs) / n for vs in values]
    probs = softmax(q, cfg.temperature)
    se = [_diff_se(vs, values[d]) for vs in values]
    top = max(range(len(q)), key=lambda i: (q[i], -i))
    bar = max(cfg.min_gap, cfg.min_z * se[top]) if cfg.min_z > 0 else cfg.min_gap
    pick_i = top if q[top] - q[d] >= bar else d
    return SearchResult(actions=cands, q=q, probs=probs, se=se, value=q[pick_i], best=cands[pick_i], default=default,
                        rollouts=n)


def _diff_se(vs: list[float], base: list[float]) -> float:
    """Standard error of mean(vs - base): the rollouts are paired (shared worlds), so difference them first."""
    n = len(vs)
    if n < 2:
        return 0.0
    diffs = [a - b for a, b in zip(vs, base)]
    m = sum(diffs) / n
    return math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1) / n)


def _values(battle: Battle, me: int, cands: list[Action], seeds: list[int], cfg: SearchConfig,
            own_policy: Policy | None, world_fn: WorldFn | None = None) -> list[list[float]]:
    """Rollout scores ``[candidate][seed]``: one world per seed shared by every candidate (common random numbers); the
    last candidate plays on the world itself (one copy fewer). With a V network, every non-terminal end position of
    this call is scored in one batch."""
    vq = vq_for(cfg)
    judge = None if vq is not None else judge_for(cfg)
    out = [[0.0] * len(seeds) for _ in cands]
    pending, where = [], []
    for j, s in enumerate(seeds):
        if world_fn is not None:
            w = world_fn(s)
        elif cfg.fair:
            w = determinize(battle, me, random.Random(s), keep=cfg.reveal)
            COUNTS["world"] += 1
        else:
            w = battle
        o = base_action(w, 1 - me, cfg.base_mode, random.Random(s))
        for i, a in enumerate(cands):
            end = play_out(w, me, a, o, s, cfg, own_policy, inplace=(w is not battle) and i == len(cands) - 1)
            if vq is None or end.ended:
                out[i][j] = leaf_value(end, me, judge)
            else:
                pending.append((end, me))
                where.append((i, j))
    if pending:
        for (i, j), v in zip(where, vq.values(pending)):
            out[i][j] = float(v)
    return out


def search_action(battle: Battle, me: int, cfg: SearchConfig, seed: int, rng: random.Random | None = None,
                  own_policy: Policy | None = None, filt: Any = None) -> tuple[Action, SearchResult | None]:
    """The searched action for ``me`` (the base policy's when there is no real choice)."""
    res = search(battle, me, cfg, seed, own_policy, filt)
    if res is not None:
        return res.best, res
    return base_action(battle, me, cfg.base_mode, rng or random.Random(seed)), None