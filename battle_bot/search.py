"""Rollout search: Monte Carlo action values from copies of the real battle (the training-time teacher).

At one decision of side ``me``, for each candidate action:
    1. copy the battle (``Battle.clone``) and give the copy its own random seed;
    2. play the candidate action; the opponent plays what the base policy (Greedy) would play;
    3. let the base policy play both sides for ``depth`` more steps (0 = to the end of the game);
    4. score the final position from ``me``'s side: +1 / -1 / 0 if the game ended, otherwise the HP potential
       (our HP fractions - theirs, divided by the team size, in [-1, 1]).
``Q(a)`` is the mean score over ``rollouts`` copies. Every candidate uses the same seeds (common random numbers),
so action comparisons are not drowned in damage-roll luck. Training targets: policy = softmax(Q / temperature)
over the searched actions, value = the expected Q under that policy.

This is one step of policy iteration over the base policy: evaluate Greedy by playing it out, then improve on it.

Fair search (``fair=True``, the default): each rollout starts from ``determinize.determinize`` - a copy in which the
opponent's unseen Pokemon, moves, item and ability are re-drawn - and the opponent's move this turn is what Greedy
would play *in that copy*. So the search knows only what our side has seen, like the network trained on its labels.
(``fair=False`` copies the real battle: it knows the opponent's team and next move; its labels could not be learned.)

The search departs from the default action (Greedy's choice, or ``own_policy``'s) only when another candidate is
better by at least ``min_gap`` (and, with ``min_z``, by that many standard errors): most decisions are near-ties
where the rollout estimate is mostly noise.
No PyTorch needed.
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

from .determinize import determinize


Policy = Callable[[Battle, int], "Action | None"]     # (battle, side) -> action; used for our own continuation


@dataclass
class SearchConfig:
    rollouts: int = 16           # copies per candidate action (same seeds / same guessed worlds for every candidate)
    depth: int = 4               # steps played after the searched one before scoring (0 = to the end)
    candidates: int = 3          # search the base policy's top N actions (0 = every legal action)
    temperature: float = 0.05    # softmax(Q / temperature), reported in SearchResult.probs
    base_mode: str = "greedy"    # heuristics.score mode used for every other decision
    fair: bool = True            # re-draw the opponent's hidden information before every rollout
    min_gap: float = 0.03        # leave the default action only for a candidate at least this much better
    min_z: float = 0.0           # ... and at least this many standard errors better (0 = min_gap alone). At 4 rollouts
                                 # the standard error of the gap (0.042) is larger than min_gap, so 40% of departures
                                 # from the base policy are rollout luck - but filtering them LOSES games (400 each:
                                 # z=1 -7.1%, z=1.5 -5.6%, z=2 -9.0%), because the edge over Greedy comes from
                                 # deviating often and a higher bar walks the policy back toward Greedy. Keep at 0.
    # speed: these only skip work whose result would almost surely be "keep the default action"
    skip_gap: float = 80.0       # Greedy's best beats its 2nd by this many score units: no search (0 = never);
                                 # measured: the full search never overturned Greedy above 80 (8% of positions)
    skip_rollouts: int = 4       # rollouts of the default action alone for the value of a skipped decision
    batch: int = 4               # rollouts per round; stop once no candidate can still beat the default by min_gap
    stop_z: float = 1.5          # "can still": mean gain + stop_z x its standard error >= min_gap (0 = never stop);
                                 # measured: 1.6x faster, same choice as the full 16 rollouts on 147 / 147 positions
    max_turn: int = 100          # no search from this turn on (stalled games); the base policy plays (0 = no cap)
    value_path: str = ""         # learned position value (value.py, trained by RL) used to score rollout ends;
                                 # "" = the fixed HP-difference rule
    policy_role: str = "base"    # what a network passed as own_policy does. "base": it is the default action, one
                                 # more candidate and our side's policy in the rollouts (expert iteration).
                                 # "proposer": it only adds its choice as one more candidate; Greedy stays the default
                                 # and plays the rollouts, so a network weaker than Greedy can help but not hurt
    belief: str = "usage"        # how determinize.py re-draws unseen opposing Pokemon: "usage" = the usage prior
                                 # alone; "teammates" = weighted by how often they appear next to the revealed ones
                                 # (measured: no effect, -0.9% +- 2.8% under random rules, -0.6% +- 4.6% on gen 3 OU)
    reveal: str = "none"         # DIAGNOSTIC, cheats: "seen" = the guessed worlds keep the true hidden sets of the
                                 # revealed opposing Pokemon, "bench" = the true unseen ones (determinize.py keep).
                                 # Measured (sharp, gen 3 OU, 400 paired games): perfect information +10.5% +- 4.3%,
                                 # "seen" alone +9.9% +- 4.3%, "bench" alone +4.2% +- 4.8% - the gap is the revealed
                                 # Pokemon's hidden sets, not who is on the bench; within them, moves +4.0% +- 4.7%,
                                 # stats and HP +3.5% +- 4.7%, item and ability -2.0% +- 3.0%

    evidence: str = "none"       # "speed": a revealed opposing Pokemon's guessed stats must agree with every turn
                                 # order seen so far (determinize.py; public information, any opponent). Measured:
                                 # +1.5% +- 2.7% (sharp, gen 3 OU, 400 paired games) - the expected size, not yet
                                 # confirmed; ~9% slower

    def __post_init__(self) -> None:
        if self.evidence not in EVIDENCE:
            raise ValueError(f"evidence {self.evidence!r}: choose one of {EVIDENCE}")
        if self.policy_role not in POLICY_ROLES:
            raise ValueError(f"policy_role {self.policy_role!r}: choose one of {POLICY_ROLES}")
        if self.belief not in BELIEFS:
            raise ValueError(f"belief {self.belief!r}: choose one of {BELIEFS}")
        if self.reveal not in REVEALS:
            raise ValueError(f"reveal {self.reveal!r}: choose one of {REVEALS}")


POLICY_ROLES = ("base", "proposer")
BELIEFS = ("usage", "teammates")
REVEALS = ("none", "seen", "bench", "seen_moves", "seen_item", "seen_stats")
EVIDENCE = ("none", "speed")



# Named search budgets. "default" is what the 75.2% (400 games) result used. "fast" is ~10x cheaper per game (measured
# 4.7 s vs ~49 core-seconds per game) and won 72.5% +- 9.8% over 80 games in the sandbox, so judge iterations,
# evaluation sweeps and label collection can use it; "deep" / "long" are the play-time add-ons the pipeline compares.
# "sharp" is "fast" with 8 rollouts, every decision searched, and Greedy's top 6 actions as candidates (~2x the cost
# of "fast"). The width is the largest effect found in the whole Phase 1 sweep: on 400 games per arm, paired against
# the same search at top 3, widening to 4 / 5 / 6 / 8 / all scored +3.5% / +5.0% / +7.2% / +5.5% / +6.2%. A clean rise
# to 6 and a flat top after it - 6, 8 and all are within each other's intervals, and 6 is the cheapest of the three.
# It peaks rather than keeps climbing because the rollout budget is fixed: more candidates split the same evidence,
# so a candidate that got lucky wins more often. The other presets keep the top 3 they were measured at.
# "sharp_deep" is "sharp" with twice the rollouts - more evidence per candidate, the limit the width ran into - as its
# slower add-on. Not measured yet: the pipeline's sweep compares it with "sharp" before the lobby's deep bot uses it.
PRESETS: dict[str, dict[str, Any]] = {
    "fast": dict(rollouts=4, depth=2, stop_z=0.0),
    "sharp": dict(rollouts=8, depth=2, stop_z=0.0, skip_gap=0.0, candidates=6),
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


def add_search_arguments(parser: Any) -> None:
    """The search-budget command-line flags shared by search_eval / collect_search / train_value. An explicit flag
    overrides the preset; leave it out to keep the preset's value (``make_config`` fills in the rest)."""
    parser.add_argument("--search-preset", choices=sorted(PRESETS), default="default",
                        help="search budget: fast (4 rollouts x 2 steps), sharp (8 x 2, top 6 actions, every decision "
                             "searched; ~2x fast and the strongest measured), default (16 x 4), deep (32 x 4), "
                             "long (16 x 6)")
    parser.add_argument("--rollouts", type=int, default=None, help="guessed worlds per decision (overrides the preset)")
    parser.add_argument("--depth", type=int, default=None, help="steps per rollout before scoring (0 = to the end)")
    parser.add_argument("--candidates", type=int, default=None, help="Greedy's top N actions (0 = all)")
    parser.add_argument("--min-gap", type=float, default=None,
                        help="leave Greedy's choice only for an action at least this much better")
    parser.add_argument("--min-z", type=float, default=None,
                        help="... and at least this many standard errors better (0 = min-gap alone); scales the bar to "
                             "the judge's value range and to the rollout count")
    parser.add_argument("--skip-gap", type=float, default=None,
                        help="keep Greedy's choice without search when it leads its 2nd choice by this much (0 = never)")
    parser.add_argument("--stop-z", type=float, default=None,
                        help="stop rollouts early once no move can still beat the default (0 = always all rollouts)")
    parser.add_argument("--max-turn", type=int, default=None, help="no search from this turn on (0 = no cap)")
    parser.add_argument("--policy-role", choices=POLICY_ROLES, default=None,
                        help="a network given to the search (--policy-checkpoint / --base-checkpoint): base = it is the "
                             "default move and plays our rollouts; proposer = it only adds a candidate (default: base)")
    parser.add_argument("--belief", choices=BELIEFS, default=None,
                        help="how unseen opposing Pokemon are guessed: usage prior alone, or weighted by teammates of "
                             "the revealed ones (default: usage)")
    parser.add_argument("--evidence", choices=EVIDENCE, default=None,
                        help="speed: guessed stats of revealed opposing Pokemon must agree with the turn orders seen so "
                             "far (default: none)")
    parser.add_argument("--reveal", choices=REVEALS, default=None,
                        help="DIAGNOSTIC (cheats): keep the true hidden sets of the revealed opposing Pokemon (seen; or "
                             "only their moves / item and ability / stats and HP) or the true unseen ones (bench) in "
                             "every guessed world")


def config_from_args(a: Any, **extra: Any) -> SearchConfig:
    """Build the config from ``add_search_arguments`` flags (``extra``: temperature, fair, value_path ...)."""
    return make_config(a.search_preset, rollouts=a.rollouts, depth=a.depth, candidates=a.candidates, min_gap=a.min_gap,
                       min_z=getattr(a, "min_z", None), skip_gap=a.skip_gap, stop_z=a.stop_z, max_turn=a.max_turn,
                       policy_role=getattr(a, "policy_role", None), belief=getattr(a, "belief", None),
                       reveal=getattr(a, "reveal", None), evidence=getattr(a, "evidence", None), **extra)

@dataclass
class SearchResult:
    actions: list[Action]                        # searched actions, best base-policy score first
    q: list[float]                               # mean rollout score per action, in [-1, 1]
    probs: list[float] = field(default_factory=list)   # softmax(q / temperature)
    se: list[float] = field(default_factory=list)      # standard error of q[i] - q[default] over the shared rollouts;
                                                 # the scale min_gap is compared against (0 for the default itself)
    value: float = 0.0                           # sum(probs * q)
    best: Action | None = None                   # the chosen action: argmax q if it beats the default by min_gap
    default: Action | None = None                # what we would play without search (Greedy / own_policy)
    rollouts: int = 0                            # rollouts used per candidate (fewer when stopped early / skipped)
    skipped: bool = False                        # clear-cut decision: default kept without comparing candidates


_JUDGES: dict[str, Any] = {}


def judge_for(cfg: SearchConfig) -> Any:
    """The learned value model of ``cfg.value_path`` (loaded once per process), or None for the HP rule."""
    if not cfg.value_path:
        return None
    if cfg.value_path not in _JUDGES:
        from .value import load_judge
        _JUDGES[cfg.value_path] = load_judge(cfg.value_path)
    return _JUDGES[cfg.value_path]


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
    battle.step(choices)


def rollout(battle: Battle, me: int, action: Action, opp_action: Action | None, seed: int,
            cfg: SearchConfig, own_policy: Policy | None = None, inplace: bool = False) -> float:
    """Score of one copy: play ``action`` (opponent: ``opp_action``), then ``cfg.depth`` more steps: the opponent
    plays Greedy, we play ``own_policy`` (default: Greedy too). ``inplace``: play on ``battle`` itself (only for a
    throwaway copy, e.g. the last candidate on a guessed world)."""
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
    return leaf_value(c, me, judge_for(cfg))


def softmax(values: list[float], temperature: float) -> list[float]:
    t = max(1e-6, float(temperature))
    m = max(values)
    e = [math.exp((v - m) / t) for v in values]
    z = sum(e)
    return [x / z for x in e]


def search(battle: Battle, me: int, cfg: SearchConfig, seed: int,
           own_policy: Policy | None = None) -> SearchResult | None:
    """Rollout values of ``me``'s candidate actions. None when there is no real choice (0 or 1 legal action).

    Candidates: Greedy's top ``cfg.candidates`` actions, plus ``own_policy``'s choice when one is given."""
    req = battle.request(me)
    if req.kind in ("wait", "end") or len(req.actions) < 2:
        return None
    if cfg.max_turn and battle.turn >= cfg.max_turn:
        return None                                      # stalled game: no more search, the base policy plays
    obs = observe(battle, me)
    scored = score_legal_actions(obs, req, battle.dex, mode=cfg.base_mode, rules=battle.rules)
    order = sorted(range(len(scored)), key=lambda i: -scored[i][1])          # stable: ties keep request order
    if cfg.candidates > 0:
        order = order[: cfg.candidates]
    cands = [scored[i][0] for i in order]
    default = cands[0]
    proposer = cfg.policy_role == "proposer"
    if own_policy is not None:
        mine = own_policy(battle, me)
        if mine is not None:
            if mine not in cands:
                cands.append(mine)
            if not proposer:
                default = mine
    rollout_policy = None if proposer else own_policy
    seed_rng = random.Random(seed)
    seeds = [seed_rng.randrange(2 ** 31) for _ in range(max(1, cfg.rollouts))]
    d = cands.index(default)
    sc = sorted((s for _, s in scored), reverse=True)
    if cfg.skip_gap > 0 and default == scored[order[0]][0] and sc[0] - sc[1] >= cfg.skip_gap:
        # clear-cut: Greedy's choice is far ahead; keep it and estimate only its value
        vals = _values(battle, me, [default], seeds[: max(1, cfg.skip_rollouts)], cfg, rollout_policy)[0]
        v = sum(vals) / len(vals)
        return SearchResult(actions=[default], q=[v], probs=[1.0], se=[0.0], value=v, best=default, default=default,
                            rollouts=len(vals), skipped=True)
    values: list[list[float]] = [[] for _ in cands]
    step = max(1, cfg.batch) if cfg.stop_z > 0 else len(seeds)
    for start in range(0, len(seeds), step):
        for i, vs in enumerate(_values(battle, me, cands, seeds[start:start + step], cfg, rollout_policy)):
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
            own_policy: Policy | None) -> list[list[float]]:
    """Rollout scores ``[candidate][seed]``: one world per seed (fair: hidden information re-drawn), shared by every
    candidate (common random numbers); the last candidate plays on the world itself (one copy fewer)."""
    out: list[list[float]] = [[] for _ in cands]
    for s in seeds:
        w = (determinize(battle, me, random.Random(s), belief=cfg.belief, keep=cfg.reveal, evidence=cfg.evidence)
             if cfg.fair else battle)
        o = base_action(w, 1 - me, cfg.base_mode, random.Random(s))
        for i, a in enumerate(cands):
            out[i].append(rollout(w, me, a, o, s, cfg, own_policy, inplace=cfg.fair and i == len(cands) - 1))
    return out


def search_action(battle: Battle, me: int, cfg: SearchConfig, seed: int, rng: random.Random | None = None,
                  own_policy: Policy | None = None) -> tuple[Action, SearchResult | None]:
    """The searched action for ``me`` (the only legal action when there is no choice)."""
    res = search(battle, me, cfg, seed, own_policy)
    if res is not None:
        return res.best, res
    return base_action(battle, me, cfg.base_mode, rng or random.Random(seed)), None
