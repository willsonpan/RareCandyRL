"""Rollout search: the battle bot. At each decision it guesses the opponent's hidden information, plays each candidate
move a few turns ahead in every guess, and keeps the move whose positions end up best. No PyTorch needed unless a V
network scores the rollout ends.

At one decision of side ``me``, for each candidate action:
    1. guess a world: a copy of the battle in which everything ``me`` has not seen about the opponent is re-drawn
       (determinize.py);
    2. play the candidate; the opponent plays what Greedy would play in that world;
    3. Greedy plays both sides for ``depth`` more steps (0 = to the end of the game);
    4. score the end from ``me``'s side: +1 / -1 / 0 if the game ended, else the HP rule (our HP fractions minus theirs,
       over the team size), or the V network (``vq_path``: all rollout ends of a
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

Phase 1 levers (all off by default, then the search is exactly the one above; the research summary in README.md):
    own_top=N   (L2) a learned model (``own_model``, the adaptive bot's opponent model) names its N most likely actions for
                OUR side; they join Greedy's candidates, the default stays Greedy's;
    reply_k=K   (L3) a world whose opponent is a learned model plays its top K replies, weighted by probability, and the
                world's value is their weighted mean (K = 0 or 1: the single sampled reply);
    endgame=N   (L4) a rollout goes on past ``depth`` (at most ``endgame_cap`` more steps) while both sides have at most
                N Pokemon left, so short games are played to their end instead of scored by the HP rule.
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
from .spec_split import split_spec
from engine.actions import Request

Policy = Callable[[Battle, int], "Action | None"]     # (battle, side) -> action


@dataclass
class SearchConfig:
    rollouts: int = 16           # guessed worlds per decision (every candidate is played in the same worlds)
    depth: int = 4               # steps played after the searched one before scoring (0 = to the end)
    candidates: int = 3          # search the base policy's top N actions (0 = every legal action)
    temperature: float = 0.05    # softmax(Q / temperature), reported in SearchResult.probs
    base_mode: str = "greedy"    # heuristics.score mode of every other decision (the opponent, the rollouts)
    fair: bool = True            # re-draw the opponent's hidden information before every rollout
    team_library: str = ""       # A3 closer test: draw the unseen opponent sets from a real-team library (determinize.library_team)
    min_gap: float = 0.03        # leave the default action only for a candidate at least this much better
    min_z: float = 0.0           # ... and at least this many standard errors better (0 = min_gap alone; z > 0 lost)
    skip_gap: float = 80.0       # Greedy's best beats its 2nd by this many score units: no search (0 = never)
    skip_rollouts: int = 4       # rollouts of the default action alone for the value of a skipped decision
    batch: int = 4               # rollouts per round; stop once no candidate can still beat the default by min_gap
    stop_z: float = 1.5          # "can still": mean gain + stop_z x its standard error >= min_gap (0 = never stop)
    max_turn: int = 100          # no search from this turn on (stalled games); the base policy plays (0 = no cap)
    search_off: str = ""         # N3: "LO-HI" = no search for turns LO..HI inclusive (the base policy plays); "" = search
                                 # every turn. A controlled test of the midgame finding (scripts/loss_mining.py)
    hit_filter: bool = False     # N4 slice 2: guessed spreads must explain the damage the opponent's Pokemon dealt us
    hit_tries: int = 30          # draws tried per revealed Pokemon before keeping the last one (hit_filter only)
    reveal: str = "none"         # DIAGNOSTIC, cheats: keep part of the real hidden information (determinize ``keep``)
    vq_path: str = ""            # V network (vq_net.py) scoring non-terminal rollout ends, batched ("" = the HP rule)
    opp_eps: float = 0.0         # opponent model: chance the opponent plays another action than the base policy's
    opp_top: int = 0             # ... drawn from the base policy's next-best opp_top actions (0 = any other legal one)
    opp_model: str = ""          # Phase 2 student checkpoint (student_policy.py): the modelled opponent samples its action
                                 # from the student's distribution over its legal actions ("" = Greedy, with opp_eps)
    opp_mode: str = ""           # heuristic the modelled opponent plays: "" = base_mode, "greedy" or "maxdamage".
                                 # Only the opponent changes: candidates and our own continuation still use base_mode.
    rollout_switches: str = "all"
    opp_learned: str = ""        # step 4 opponent model (opp_model.py): the opponent's first reply in each world is sampled
                                 # from it, all worlds in one batched call ("" = off)
    opp_learned_all: bool = False  # ... and every later opponent decision of the rollouts too (one call per step: slow)
    infer_path: str = ""         # set-inference model (infer_net.py): revealed opposing Pokemon's unknown moves and item
                                 # in the guessed worlds come from it ("" = usage sets, as before)
    opp_flags: tuple = ()        # (set by the adaptive bot) the real opponent's earlier decisions this game:
                                 # ((matched Greedy, matched MaxDamage), ...) for a v5 opponent model
    own_model: str = ""          # L2: learned model (opp_model.py) whose most likely moves for OUR side join the candidates
                                 # ("" = off; the adaptive bot fills it with its own model when own_top > 0)
    own_top: int = 0             # ... its own_top best actions that are not already among Greedy's top ``candidates``
    reply_k: int = 0             # L3: each learned-model world plays its top reply_k replies, weighted by probability,
                                 # instead of one sampled reply (0 or 1 = one sampled reply, as before; cost ~ k x)
    endgame: int = 0             # L4: when both sides have at most this many Pokemon left at the end of the rollout,
                                 # keep playing to the end of the game (0 = off)
    endgame_cap: int = 60        # ... for at most this many extra steps
    root_agg: str = "mean"       # N1: how the guessed worlds' values combine into one choice: "mean" (as before), "vote"
                                 # (the candidate that is best in the most worlds), "median", or "lcb" (mean minus
                                 # root_z standard errors). The default-action bar below still uses the mean.
    root_z: float = 1.0          # ... the number of standard errors for root_agg "lcb"
    root_game: str = "none"      # N5: "none" (as before) or "nash": in each guessed world our candidates and the opponent's
                                 # replies play a zero-sum matrix game (reply values, unweighted); the root plays the
                                 # candidate with the largest equilibrium weight, averaged over the worlds (see nash_top).
                                 # Only differs from "none" when reply_k > 1 (one reply per world leaves nothing to mix).
    prior: str = ""              # I1: a move prior taught by Kakuna (a student checkpoint, see student_policy.py) plays OUR
                                 # side in the rollouts. "" = off (Greedy plays, as before). own_policy, when given, wins.
    prior_top: int = 0           # I1: the prior's N most likely actions for our side join Greedy's candidates (its
                                 # distribution over our legal options; one network call per decision). 0 = off.
    prior_rollout: bool = True   # I1: False = the prior does not play our side in the rollouts (candidates-only arm; needs
                                 # prior_top > 0). True = as above.
    joint_k: int = 0             # idea 3: joint search over OUR second move. 0 = off (as before). k > 0: after each root
                                 # action and each opponent reply, our k best next moves (by the base score) are searched,
                                 # each against a sampled opponent reply, and the best one is kept (expectiminimax, depth 3).
    rollout_policy: str = ""     # N5: a learned rollout policy (battle_bot/rollout_student.py, a student distilled from the
                                 # opponent model) replaces Greedy's scoring for every side that plays the base policy in the
                                 # rollouts. "" = off (Greedy, as before). Changes the rollouts only, never the default move.

    def __post_init__(self) -> None:
        if self.prior_top < 0:
            raise ValueError(f"prior_top {self.prior_top}: must be >= 0")
        if self.prior_top > 0 and not self.prior:
            raise ValueError("prior_top > 0 needs prior=PATH (a Kakuna-taught student checkpoint)")
        if self.prior and not self.prior_rollout and not self.prior_top:
            raise ValueError("prior with prior_rollout=0 needs prior_top > 0 (otherwise the prior does nothing)")
        if self.root_agg not in ROOT_AGGS:
            raise ValueError(f"root_agg {self.root_agg!r}: choose one of {ROOT_AGGS}")
        if self.root_game not in ROOT_GAMES:
            raise ValueError(f"root_game {self.root_game!r}: choose one of {ROOT_GAMES}")
        if self.root_z < 0:
            raise ValueError(f"root_z {self.root_z}: must be >= 0")
        if self.reveal not in REVEALS:
            raise ValueError(f"reveal {self.reveal!r}: choose one of {REVEALS}")
        if not 0.0 <= self.opp_eps <= 1.0:
            raise ValueError(f"opp_eps {self.opp_eps}: must be between 0 and 1")
        if self.opp_top < 0:
            raise ValueError(f"opp_top {self.opp_top}: must be >= 0")
        if self.opp_mode not in OPP_MODES:
            raise ValueError(f"opp_mode {self.opp_mode!r}: choose one of {OPP_MODES}")
        if self.rollout_switches not in ROLLOUT_SWITCHES:
            raise ValueError(f"rollout_switches {self.rollout_switches!r}: choose one of {ROLLOUT_SWITCHES}")
        if self.own_top < 0:
            raise ValueError(f"own_top {self.own_top}: must be >= 0")
        if self.reply_k < 0:
            raise ValueError(f"reply_k {self.reply_k}: must be >= 0")
        if not 0 <= self.endgame <= 6:
            raise ValueError(f"endgame {self.endgame}: must be between 0 and 6")
        if self.endgame_cap < 1:
            raise ValueError(f"endgame_cap {self.endgame_cap}: must be >= 1")
        search_window(self.search_off)                  # raises on a malformed window

REVEALS = ("none", "seen", "bench", "seen_moves", "seen_item", "seen_stats")


def search_window(text: str) -> tuple[int, int] | None:
    """N3: parse ``search_off`` ("LO-HI", inclusive turns) into (lo, hi); None when empty. Raises on a bad window."""
    if not text:
        return None
    try:
        lo_s, hi_s = text.split("-")
        lo, hi = int(lo_s), int(hi_s)
    except ValueError:
        raise ValueError(f"search_off {text!r}: use LO-HI, for example 20-39") from None
    if lo < 0 or hi < lo:
        raise ValueError(f"search_off {text!r}: need 0 <= LO <= HI")
    return lo, hi
ROOT_AGGS = ("mean", "vote", "median", "lcb")     # N1: how guessed worlds' values combine at the root (see root_top)
ROOT_GAMES = ("none", "nash")                     # N5: the root as a zero-sum game over the opponent's replies (nash_top)
OPP_MODES = ("", "greedy", "maxdamage")
ROLLOUT_SWITCHES = ("all", "forced")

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
    sharp_d1@min_gap=0.01, sharp:checkpoints/vq100k.pt (V scores the rollout ends)."""
    body, _, ckpt = split_spec(spec)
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
    """The search-budget command-line flags shared by the search evaluators. An explicit flag overrides the preset."""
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
    parser.add_argument("--opp-mode", choices=["greedy", "maxdamage"], default=None,
                        help="heuristic the modelled opponent plays (default: the base policy, Greedy)")

def config_from_args(a: Any, **extra: Any) -> SearchConfig:
    """Build the config from ``add_search_arguments`` flags (``extra``: temperature, fair ...)."""
    values = dict(rollouts=a.rollouts, depth=a.depth, candidates=a.candidates, min_gap=a.min_gap,
                  min_z=getattr(a, "min_z", None), skip_gap=a.skip_gap, stop_z=a.stop_z, max_turn=a.max_turn,
                  reveal=getattr(a, "reveal", None), vq_path=getattr(a, "vq", None),
                  opp_mode=getattr(a, "opp_mode", None))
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


_VQ: dict[str, Any] = {}


def vq_for(cfg: SearchConfig) -> Any:
    """The V network of ``cfg.vq_path`` (loaded once per process), or None. A replay prior checkpoint (idea 1) gives its
    calibrated value head (replay_prior.ReplayValue); any other checkpoint is a vq_net.VQEvaluator."""
    if not cfg.vq_path:
        return None
    if cfg.vq_path not in _VQ:
        from .replay_prior import ReplayValue, is_replay_checkpoint
        if is_replay_checkpoint(cfg.vq_path):
            _VQ[cfg.vq_path] = ReplayValue(cfg.vq_path)
        else:
            from .vq_net import VQEvaluator              # PyTorch only when a network is used
            _VQ[cfg.vq_path] = VQEvaluator(cfg.vq_path)
    return _VQ[cfg.vq_path]


def leaf_value(battle: Battle, me: int) -> float:
    """+1 / -1 / 0 at the end of the game; otherwise (our HP fractions - theirs) / team size (the HP rule)."""
    if battle.ended:
        if battle.winner is None:
            return 0.0
        return 1.0 if battle.winner == me else -1.0
    mine, theirs = battle.sides[me].team, battle.sides[1 - me].team

    def total(team: list) -> float:
        return sum(p.hp / p.maxhp for p in team if not p.fainted and p.maxhp)

    return (total(mine) - total(theirs)) / float(max(1, len(mine), len(theirs)))


def base_action(battle: Battle, side: int, mode: str, rng: random.Random,
                moves_only: bool = False) -> Action | None:
    """The base policy's choice for ``side`` (None when the side has nothing to decide). ``moves_only``: on a normal
    turn, voluntary switches are not considered (a forced replacement still is)."""
    req = battle.request(side)
    if req.kind in ("wait", "end") or not req.actions:
        return None
    if moves_only and req.kind == "move":
        acts = tuple(a for a in req.actions if a.kind != "switch")
        if acts and len(acts) < len(req.actions):
            req = Request(kind=req.kind, actions=acts)
    COUNTS["greedy"] += 1
    return pick(observe(battle, side), req, battle.dex, mode=mode, rng=rng, rules=battle.rules)

_OPP_MODELS: dict[str, Any] = {}      # checkpoint path -> StudentPolicy, loaded once per process


def student_model(path: str) -> Any:
    """The Phase 2 student of ``path`` (student_policy.StudentPolicy), loaded once per process."""
    model = _OPP_MODELS.get(path)
    if model is None:
        from battle_bot.student_policy import StudentPolicy
        model = _OPP_MODELS[path] = StudentPolicy(path, fallback=None)
    return model


_LEARNED: dict[str, Any] = {}          # checkpoint path -> opp_model.OpponentModel, loaded once per process


def learned_model(path: str) -> Any:
    """The step 4 opponent model of ``path``, loaded once per process (one torch thread: the façade runs several
    games in threads of one process, the engine runners one process per core)."""
    model = _LEARNED.get(path)
    if model is None:
        import torch
        torch.set_num_threads(1)
        from battle_bot.opp_model import OpponentModel, split_blind
        base, blind = split_blind(path)                 # 'PATH#blind': the rule-blind ceiling diagnostic
        model = _LEARNED[path] = OpponentModel(base, rule_blind=blind)
    return model

def infer_beliefs(battle: Battle, me: int, path: str):
    """The set-inference model's beliefs about the opponent's revealed Pokemon from ``me``'s observation, or None."""
    if not path:
        return None
    try:
        from battle_bot.infer_analyzer import beliefs
        return beliefs(observe(battle, me), battle.dex, battle.rules, path)
    except Exception:
        return None

_PRIORS: dict = {}


def prior_policy(path: str):
    """I1: the Kakuna-taught move prior at ``path`` (a StudentPolicy), loaded once per process. Its fallback (Greedy) is
    used only when a decision has no legal option the student can name (counted in ``fallbacks``)."""
    if path not in _PRIORS:
        from .student_policy import StudentPolicy

        def greedy_fallback(battle: Battle, side: int):
            from .behavior import make_policy          # behavior imports this module: import here, not at the top
            return make_policy("greedy", battle.dex, battle.rules, 0)(battle, side)

        from .replay_prior import ReplayPrior, is_replay_checkpoint
        from .selfplay import SelfplayPrior, is_selfplay_checkpoint
        if is_selfplay_checkpoint(path):                 # I3 variant: the distilled search policy (selfplay_train.py)
            _PRIORS[path] = SelfplayPrior(path, fallback=greedy_fallback)
        elif is_replay_checkpoint(path):                 # idea 1: the replay prior (same interface as the student)
            _PRIORS[path] = ReplayPrior(path, fallback=greedy_fallback)
        else:
            _PRIORS[path] = StudentPolicy(path, fallback=greedy_fallback)
    return _PRIORS[path]


def rollout_base(path: str, mode: str, rng: random.Random):
    """N5: the base policy of the rollouts when cfg.rollout_policy is set: the learned rollout policy at ``path``
    (battle_bot/rollout_student.py), with Greedy's base_action where it has no option to name."""
    from .rollout_student import rollout_student

    student = rollout_student(path)

    def choose(battle: Battle, side: int, cheap: bool):
        return student.choose(battle, side, cheap, fallback=lambda: base_action(battle, side, mode, rng, moves_only=cheap))
    return choose


def own_model_actions(battle: Battle, me: int, cfg: SearchConfig, seed: int) -> list[Action]:
    """L2: the learned model's ``cfg.own_top`` most likely actions for OUR side, from our own view (its distribution
    over our legal actions; it was trained on a strong player's decisions, so it names what such a player would
    consider). The adaptive bot supplies its opponent model as ``own_model`` when ``own_top`` is set without one."""
    if not cfg.own_model:
        raise ValueError("own_top > 0 needs own_model=PATH (the adaptive bot supplies its own opponent model)")
    dist = learned_model(cfg.own_model).distributions([(battle, me)], random.Random(seed ^ 0x2545F491))[0]
    return sorted(dist, key=lambda a: -dist[a])[:cfg.own_top]


def _sample_dist(dist: dict, rng: random.Random) -> Action | None:
    """One draw from {action: probability} (None for an empty distribution)."""
    if not dist:
        return None
    r = rng.random() * sum(dist.values())
    acc, last = 0.0, None
    for action, p in dist.items():
        acc += p
        last = action
        if r < acc:
            return action
    return last


def _student_sample(battle: Battle, side: int, path: str, rng: random.Random) -> Action | None:
    """A draw from the student's distribution over the side's legal actions (None: no decision, or no option)."""
    return _sample_dist(student_model(path).option_distribution(battle, side), rng)


def _learned_sample(battle: Battle, side: int, path: str, rng: random.Random, flags: tuple = ()) -> Action | None:
    """A draw from the learned opponent model's distribution (one unbatched call)."""
    return _sample_dist(learned_model(path).distributions([(battle, side)], rng, flags=list(flags))[0], rng)


def _root_replies(worlds: list, me: int, ocfgs: list, seeds: list[int]) -> list:
    """The modelled opponent's first reply in every world. Worlds whose opponent model is a learned model are scored
    together, one batched call per (checkpoint, opponent history); the others use opponent_action as before."""
    replies: list = [None] * len(worlds)
    learned: dict[tuple, list[int]] = {}
    for j, (w, ocfg, s) in enumerate(zip(worlds, ocfgs, seeds)):
        if ocfg.opp_learned:
            learned.setdefault((ocfg.opp_learned, ocfg.opp_flags), []).append(j)
        else:
            replies[j] = opponent_action(w, 1 - me, ocfg, random.Random(s))
    for (path, flags), idx in learned.items():
        dists = learned_model(path).distributions([(worlds[j], 1 - me) for j in idx],
                                                  random.Random(seeds[idx[0]] ^ 0x9E3779B1), flags=list(flags))
        for j, dist in zip(idx, dists):
            replies[j] = _sample_dist(dist, random.Random(seeds[j]))
    return replies


def _top_replies(dist: dict, k: int) -> list[tuple]:
    """[(action, weight)]: the ``k`` most likely replies of a distribution, weights renormalised to sum to 1. An empty
    distribution (the side has no decision) gives one reply, None."""
    if not dist:
        return [(None, 1.0)]
    ranked = sorted(dist.items(), key=lambda t: -t[1])[:max(1, k)]
    total = sum(p for _, p in ranked) or 1.0
    return [(a, p / total) for a, p in ranked]


def _root_reply_sets(worlds: list, me: int, ocfgs: list, seeds: list[int], k: int) -> list[list[tuple]]:
    """L3: the modelled opponent's replies in every world as [(action, weight)]. A learned-model world gets its top ``k``
    replies weighted by probability (one batched call per (checkpoint, opponent history), as in _root_replies); any
    other world keeps its single heuristic reply with weight 1."""
    sets: list = [None] * len(worlds)
    learned: dict[tuple, list[int]] = {}
    for j, (w, ocfg, s) in enumerate(zip(worlds, ocfgs, seeds)):
        if ocfg.opp_learned:
            learned.setdefault((ocfg.opp_learned, ocfg.opp_flags), []).append(j)
        else:
            sets[j] = [(opponent_action(w, 1 - me, ocfg, random.Random(s)), 1.0)]
    for (path, flags), idx in learned.items():
        dists = learned_model(path).distributions([(worlds[j], 1 - me) for j in idx],
                                                  random.Random(seeds[idx[0]] ^ 0x9E3779B1), flags=list(flags))
        for j, dist in zip(idx, dists):
            sets[j] = _top_replies(dist, k)
    return sets


def opponent_action(battle: Battle, side: int, cfg: SearchConfig, rng: random.Random,
                    cheap: bool = False) -> Action | None:
    """The modeled opponent's choice: the learned model's sample if ``cfg.opp_learned_all`` (the first reply of a world
    comes from _root_replies instead), the student's sample if ``cfg.opp_model`` is set, else the heuristic
    ``cfg.opp_mode`` (default: ``cfg.base_mode``; ``cheap``: without voluntary switches), except with probability
    ``cfg.opp_eps`` another action, drawn uniformly from that heuristic's next-best ``cfg.opp_top`` actions (0: from
    every other legal action). With opp_eps = 0, opp_mode = "" and no model this is exactly ``base_action``."""
    if cfg.opp_learned and cfg.opp_learned_all:
        a = _learned_sample(battle, side, cfg.opp_learned, rng, cfg.opp_flags)
        if a is not None:
            return a
    if cfg.opp_model:
        a = _student_sample(battle, side, cfg.opp_model, rng)
        if a is not None:
            return a
    mode = cfg.opp_mode or cfg.base_mode
    a = base_action(battle, side, mode, rng, moves_only=cheap)
    if a is None or cfg.opp_eps <= 0 or rng.random() >= cfg.opp_eps:
        return a
    req = battle.request(side)
    others = [x for x in req.actions if x != a]
    if not others:
        return a
    if cfg.opp_top > 0:
        scored = score_legal_actions(observe(battle, side), req, battle.dex, mode=mode, rules=battle.rules)
        ranked = [x for x, _ in sorted(scored, key=lambda t: -t[1]) if x != a]
        others = ranked[: cfg.opp_top] or others
    return rng.choice(others)

def _step(battle: Battle, mode: str, rng: random.Random, fixed: dict[int, Action] | None = None,
          own: tuple[int, Policy] | None = None, opp: tuple[int, SearchConfig] | None = None,
          cheap: bool = False, base=None) -> None:
    """One step: ``fixed`` sides play their given action, ``own``'s side plays its policy, ``opp``'s side the modeled
    opponent (``opponent_action``), every other side the base policy (``base(battle, side, cheap)`` when given, N5's
    learned rollout policy; else Greedy's ``base_action``). ``cheap``: heuristic choices skip voluntary
    switches (rollout_switches = "forced")."""
    choices: dict[int, Action] = {}
    for s in (0, 1):
        if fixed and s in fixed:
            a = fixed[s]
            if str(a) not in {str(x) for x in battle.legal_actions(s)}:
                # the candidate is not legal in this world (a trap whose source moved on): play a legal action
                COUNTS["illegal"] += 1
                legal = battle.legal_actions(s)
                a = rng.choice(legal) if legal else None
            if a is not None:
                choices[s] = a
            continue
        if own is not None and s == own[0]:
            req = battle.request(s)
            a = own[1](battle, s) if req.kind not in ("wait", "end") and req.actions else None
        elif opp is not None and s == opp[0]:
            a = opponent_action(battle, s, opp[1], rng, cheap=cheap)
        elif base is not None:
            a = base(battle, s, cheap)
        else:
            a = base_action(battle, s, mode, rng, moves_only=cheap)
        if a is not None and str(a) not in {str(x) for x in battle.legal_actions(s)}:
            # a policy can pick an action the engine does not allow in this state (e.g. a trap the bridge's view
            # could not see): play a legal one instead of raising in the middle of a rollout
            COUNTS["illegal"] += 1
            legal = battle.legal_actions(s)
            a = rng.choice(legal) if legal else None
        if a is not None:
            choices[s] = a
    COUNTS["step"] += 1
    battle.step(choices)


def play_out(battle: Battle, me: int, action: Action, opp_action: Action | None, seed: int, cfg: SearchConfig,
             own_policy: Policy | None = None, inplace: bool = False,
             opp_cfg: SearchConfig | None = None) -> Battle:
    """The position after ``action`` (opponent: ``opp_action``) and ``cfg.depth`` more steps: the opponent plays the
    modeled opponent of ``opp_cfg`` (default: ``cfg``), we play ``own_policy`` (default: Greedy). With
    rollout_switches = "forced", the steps after the first skip voluntary switches. ``inplace``: play on ``battle``
    itself (only for a throwaway copy)."""
    c = battle if inplace else battle.clone()
    c.rng = BattleRNG(seed)
    if hasattr(c, "log_enabled"):
        c.log_enabled = False
    rng = random.Random(seed)
    fixed = {me: action}
    if opp_action is not None:
        fixed[1 - me] = opp_action
    own = (me, own_policy) if own_policy is not None else None
    opp = (1 - me, opp_cfg if opp_cfg is not None else cfg)
    cheap = cfg.rollout_switches == "forced"
    base = rollout_base(cfg.rollout_policy, cfg.base_mode, rng) if cfg.rollout_policy else None
    _step(c, cfg.base_mode, rng, fixed, opp=opp, base=base)
    steps = 0
    while not c.ended and (cfg.depth <= 0 or steps < cfg.depth or _in_endgame(c, cfg, steps)):
        _step(c, cfg.base_mode, rng, own=own, opp=opp, cheap=cheap, base=base)
        steps += 1
    return c


def _alive(side) -> int:
    return sum(1 for p in side.team if not p.fainted)


def _in_endgame(battle: Battle, cfg: SearchConfig, steps: int) -> bool:
    """L4: past the normal depth, keep playing while both sides have at most ``cfg.endgame`` Pokemon left (and for at most
    ``cfg.endgame_cap`` extra steps). Always False with endgame = 0."""
    return (cfg.endgame > 0 and steps < cfg.depth + cfg.endgame_cap
            and _alive(battle.sides[0]) <= cfg.endgame and _alive(battle.sides[1]) <= cfg.endgame)

def rollout(battle: Battle, me: int, action: Action, opp_action: Action | None, seed: int,
            cfg: SearchConfig, own_policy: Policy | None = None, inplace: bool = False) -> float:
    """Score of one copy (``play_out``, then the HP rule)."""
    return leaf_value(play_out(battle, me, action, opp_action, seed, cfg, own_policy, inplace), me)


def softmax(values: list[float], temperature: float) -> list[float]:
    t = max(1e-6, float(temperature))
    m = max(values)
    e = [math.exp((v - m) / t) for v in values]
    z = sum(e)
    return [x / z for x in e]


def search(battle: Battle, me: int, cfg: SearchConfig, seed: int,
           own_policy: Policy | None = None,
           opp_cfgs: list[SearchConfig] | None = None, hits: dict | None = None) -> SearchResult | None:
    """Rollout values of ``me``'s candidate actions. None when there is no real choice (0 or 1 legal action) or the
    game is past ``cfg.max_turn``.

    Candidates: Greedy's top ``cfg.candidates`` actions. ``own_policy`` (optional): its choice becomes the default move
    (added as a candidate if new) and it plays our side in the rollouts. ``opp_cfgs`` (optional, one per world):
    the opponent model of each guessed world; default: ``cfg`` in every world. ``cfg.infer_path``: the guessed worlds
    draw revealed Pokemon's unknown moves and items from the set-inference model (one call per decision)."""
    req = battle.request(me)
    if req.kind in ("wait", "end") or len(req.actions) < 2:
        return None
    if cfg.max_turn and battle.turn >= cfg.max_turn:
        return None                                      # stalled game: no more search, the base policy plays
    window = search_window(cfg.search_off)               # N3: no search inside the window, the base policy plays
    if window is not None and window[0] <= battle.turn <= window[1]:
        return None
    obs = observe(battle, me)
    scored = score_legal_actions(obs, req, battle.dex, mode=cfg.base_mode, rules=battle.rules)
    COUNTS["greedy"] += 1
    order = sorted(range(len(scored)), key=lambda i: -scored[i][1])          # stable: ties keep request order
    if cfg.candidates > 0:
        order = order[: cfg.candidates]
    cands = [scored[i][0] for i in order]
    default = cands[0]
    if cfg.own_top > 0:                                  # L2: the learned model's picks for our side join the candidates
        cands += [a for a in own_model_actions(battle, me, cfg, seed) if a not in cands]
    if cfg.prior_top > 0:                                # I1: the Kakuna-taught prior's top actions for our side join the candidates
        # a student encodes the whole battle: it reads a guessed world, never the real foe's hidden sets
        seen = battle if not cfg.fair else determinize(battle, me, random.Random(seed ^ 0x51ED))
        dist = prior_policy(cfg.prior).option_distribution(seen, me)
        cands += [a for a in sorted(dist, key=lambda a: -dist[a])[:cfg.prior_top] if a not in cands]
    if own_policy is not None:
        mine = own_policy(battle, me)
        if mine is not None:
            if mine not in cands:
                cands.append(mine)
            default = mine
    rollout = own_policy                                 # who plays our side in the rollouts (the default is set above)
    if rollout is None and cfg.prior and cfg.prior_rollout:
        rollout = prior_policy(cfg.prior)                # I1: the prior plays our side in the rollouts; Greedy stays the default
    seed_rng = random.Random(seed)
    seeds = [seed_rng.randrange(2 ** 31) for _ in range(max(1, cfg.rollouts))]
    if opp_cfgs is not None and len(opp_cfgs) != len(seeds):
        raise ValueError(f"opp_cfgs: {len(opp_cfgs)} opponent models for {len(seeds)} worlds")
    beliefs = infer_beliefs(battle, me, cfg.infer_path) if cfg.fair else None

    def part(a: int, b: int) -> list[SearchConfig] | None:
        return opp_cfgs[a:b] if opp_cfgs is not None else None

    d = cands.index(default)
    sc = sorted((s for _, s in scored), reverse=True)
    if cfg.skip_gap > 0 and default == scored[order[0]][0] and sc[0] - sc[1] >= cfg.skip_gap:
        k = max(1, cfg.skip_rollouts)
        vals = _values(battle, me, [default], seeds[:k], cfg, rollout, part(0, k), beliefs, hits=hits)[0]
        v = sum(vals) / len(vals)
        return SearchResult(actions=[default], q=[v], probs=[1.0], se=[0.0], value=v, best=default, default=default,
                            rollouts=len(vals), skipped=True)
    values: list[list[float]] = [[] for _ in cands]
    games: list | None = [] if cfg.root_game == "nash" else None
    step = max(1, cfg.batch) if cfg.stop_z > 0 else len(seeds)
    for start in range(0, len(seeds), step):
        for i, vs in enumerate(_values(battle, me, cands, seeds[start:start + step], cfg, rollout,
                                       part(start, start + step), beliefs, game_mats=games, hits=hits)):
            values[i] += vs
        n = len(values[0])
        if n >= len(seeds) or cfg.stop_z <= 0:
            continue
        hopeless = True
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
    top = root_top(values, q, cfg.root_agg, cfg.root_z)
    if games is not None:                                # N5: the equilibrium root replaces the aggregation
        top = nash_top(games, q)
    bar = max(cfg.min_gap, cfg.min_z * se[top]) if cfg.min_z > 0 else cfg.min_gap
    pick_i = top if q[top] - q[d] >= bar else d
    return SearchResult(actions=cands, q=q, probs=probs, se=se, value=q[pick_i], best=cands[pick_i], default=default,
                        rollouts=n)


def _ply(battle: Battle, me: int, action: Action, opp_action: Action | None, seed: int, cfg: SearchConfig,
         opp_cfg: SearchConfig | None = None) -> Battle:
    """The position after one step only: our ``action`` and the opponent's ``opp_action`` (the first ply of ``play_out``,
    without the continuation). Used by the joint search (idea 3) to reach the position where we choose our next move."""
    c = battle.clone()
    c.rng = BattleRNG(seed)
    if hasattr(c, "log_enabled"):
        c.log_enabled = False
    rng = random.Random(seed)
    fixed = {me: action}
    if opp_action is not None:
        fixed[1 - me] = opp_action
    base = rollout_base(cfg.rollout_policy, cfg.base_mode, rng) if cfg.rollout_policy else None
    _step(c, cfg.base_mode, rng, fixed, opp=(1 - me, opp_cfg if opp_cfg is not None else cfg), base=base)
    return c


def _own_options(battle: Battle, me: int, cfg: SearchConfig) -> list[Action]:
    """Our k best legal actions at this position by the base score (none when there is no real choice)."""
    req = battle.request(me)
    if req.kind in ("wait", "end") or len(req.actions) < 2 or cfg.joint_k <= 0:
        return []
    scored = score_legal_actions(observe(battle, me), req, battle.dex, mode=cfg.base_mode, rules=battle.rules)
    order = sorted(range(len(scored)), key=lambda i: -scored[i][1])
    return [scored[i][0] for i in order[: cfg.joint_k]]


def _joint_expand(battle: Battle, me: int, cands: list[Action], seeds: list[int], cfg: SearchConfig,
                  own_policy: Policy | None, worlds: list, ocfgs: list, reply_sets: list, vq: Any) -> list[list[float]]:
    """idea 3: scores ``[candidate][seed]`` for the joint search. For each world, root action and opponent reply: play
    the reply's first ply, then score each of our k best next moves against a sampled opponent reply (its continuation
    is the usual play-out) and keep the best, as expectiminimax over our two moves and the opponent's reply. Seeds are
    shared by every candidate (common random numbers), so the candidates are compared on the same draws."""
    out = [[0.0] * len(seeds) for _ in cands]
    items: list[tuple[int, int, int, float, list[int]]] = []     # (candidate, world, reply, weight, end indices)
    ends: list[Battle] = []
    for j, (s, w, ocfg, rs) in enumerate(zip(seeds, worlds, ocfgs, reply_sets)):
        for i, a in enumerate(cands):
            for r, (o, wt) in enumerate(rs):
                child = _ply(w, me, a, o, s, cfg, opp_cfg=ocfg)
                if child.ended:
                    out[i][j] += wt * leaf_value(child, me)
                    continue
                options = _own_options(child, me, cfg)
                if not options:                              # no real choice next: the ordinary play-out
                    idx = [len(ends)]
                    ends.append(play_out(w, me, a, o, s, cfg, own_policy, opp_cfg=ocfg))
                    items.append((i, j, r, wt, idx))
                    continue
                idx = []
                for k, c in enumerate(options):
                    seed2 = (s * 1_000_003 + r * 7_919 + k * 104_729) % (2 ** 31 - 1)     # shared across candidates
                    d = opponent_action(child, 1 - me, ocfg, random.Random(seed2))
                    idx.append(len(ends))
                    ends.append(play_out(child, me, c, d, seed2, cfg, own_policy, opp_cfg=ocfg))
                items.append((i, j, r, wt, idx))
    values = [0.0] * len(ends)
    pending = []
    for n, end in enumerate(ends):
        if vq is None or end.ended:
            values[n] = leaf_value(end, me)
        else:
            pending.append(n)
    if pending:
        for n, v in zip(pending, vq.values([(ends[n], me) for n in pending])):
            values[n] = float(v)
    for i, j, _r, wt, idx in items:
        out[i][j] += wt * max(values[n] for n in idx)
    return out


def _values(battle: Battle, me: int, cands: list[Action], seeds: list[int], cfg: SearchConfig,
            own_policy: Policy | None, opp_cfgs: list[SearchConfig] | None = None,
            beliefs: dict | None = None, game_mats: list | None = None,
            hits: dict | None = None) -> list[list[float]]:
    """Rollout scores ``[candidate][seed]``: one world per seed shared by every candidate (common random numbers); the
    last candidate plays on the world itself (one copy fewer). With a V network, every non-terminal end position of
    this call is scored in one batch. The opponent in world j is the modeled opponent of ``opp_cfgs[j]`` (default:
    ``cfg``); every world's first reply is computed before any candidate is played (learned models: batched).
    ``beliefs``: the set-inference model's beliefs, used by every world's draw. ``game_mats`` (N5): if a list, one
    un-weighted matrix ``[candidate][reply]`` per world is appended to it, in seed order."""
    vq = vq_for(cfg)
    out = [[0.0] * len(seeds) for _ in cands]
    worlds, ocfgs = [], []
    for j, s in enumerate(seeds):
        ocfgs.append(opp_cfgs[j] if opp_cfgs is not None else cfg)
        if cfg.fair:
            worlds.append(determinize(battle, me, random.Random(s), keep=cfg.reveal, beliefs=beliefs,
                                      hits=hits if cfg.hit_filter else None, hit_tries=cfg.hit_tries,
                                      library=cfg.team_library))
            COUNTS["world"] += 1
        else:
            worlds.append(battle)
    if cfg.reply_k > 1:                                  # L3: weighted top-k replies; a world's value is their average
        reply_sets = _root_reply_sets(worlds, me, ocfgs, seeds, cfg.reply_k)
    else:
        reply_sets = [[(o, 1.0)] for o in _root_replies(worlds, me, ocfgs, seeds)]
    if cfg.joint_k > 0:                                  # idea 3: the joint search over our next move (see _joint_expand)
        if game_mats is not None:
            raise ValueError("joint_k and root_game=nash cannot be combined")
        return _joint_expand(battle, me, cands, seeds, cfg, own_policy, worlds, ocfgs, reply_sets, vq)
    mats = [[[0.0] * len(rs) for _ in cands] for rs in reply_sets] if game_mats is not None else None
    pending, where = [], []
    for j, (s, w, ocfg, rs) in enumerate(zip(seeds, worlds, ocfgs, reply_sets)):
        for i, a in enumerate(cands):
            for r, (o, wt) in enumerate(rs):
                last = (w is not battle) and i == len(cands) - 1 and r == len(rs) - 1
                end = play_out(w, me, a, o, s, cfg, own_policy, inplace=last, opp_cfg=ocfg)
                if vq is None or end.ended:
                    v = leaf_value(end, me)
                    out[i][j] += wt * v
                    if mats is not None:
                        mats[j][i][r] = v
                else:
                    pending.append((end, me))
                    where.append((i, j, r, wt))
    if pending:
        for (i, j, r, wt), v in zip(where, vq.values(pending)):
            out[i][j] += wt * float(v)
            if mats is not None:
                mats[j][i][r] = float(v)
    if game_mats is not None:
        game_mats.extend(mats)
    return out


def solve_row_mix(matrix: list[list[float]], iters: int = 400) -> list[float]:
    """N5: an approximate equilibrium mix of the row player (us, maximising) in the zero-sum game ``matrix[row][col]``
    (the column player minimises), by fictitious play: each side best-responds to the other's empirical mix. Ties go
    to the lower index, so the result is deterministic. The column player starts from a uniform prior (one pseudo-count
    per column), so with one column the answer is exact: the best row of that column."""
    k, m = len(matrix), len(matrix[0])
    rows, cols = [0] * k, [1] * m
    for _ in range(max(1, iters)):
        i = max(range(k), key=lambda a: (sum(cols[c] * matrix[a][c] for c in range(m)), -a))
        rows[i] += 1
        c = min(range(m), key=lambda b: (sum(rows[a] * matrix[a][b] for a in range(k)), b))
        cols[c] += 1
    total = float(sum(rows))
    return [x / total for x in rows]


def nash_top(games: list[list[list[float]]], q: list[float]) -> int:
    """N5: the candidate with the largest equilibrium weight, averaged over the guessed worlds (each world's game is
    solved by solve_row_mix). Ties go to the higher mean ``q``, then the earlier candidate. Only used with
    ``root_game="nash"``; the caller still applies the default-action bar to ``q``."""
    k = len(q)
    avg = [0.0] * k
    for mat in games:
        for i, x in enumerate(solve_row_mix(mat)):
            avg[i] += x / len(games)
    return max(range(k), key=lambda i: (round(avg[i], 9), q[i], -i))

def root_top(values: list[list[float]], q: list[float], agg: str = "mean", z: float = 1.0) -> int:
    """N1: the candidate the root prefers, from the rollout values ``values[candidate][world]`` and their means ``q``.
    "mean": the best mean (the default; ties to the earlier candidate). "vote": the candidate that is best in the most
    worlds (ties to the higher mean). "median": the best median over worlds. "lcb": the best mean minus ``z`` standard
    errors (the worst case the data allows). The caller still applies the default-action bar to the mean."""
    n = len(values[0])
    k = len(values)
    if agg == "mean":
        return max(range(k), key=lambda i: (q[i], -i))
    if agg == "vote":
        votes = [0] * k
        for j in range(n):
            votes[max(range(k), key=lambda i: (values[i][j], -i))] += 1
        return max(range(k), key=lambda i: (votes[i], q[i], -i))
    if agg == "median":
        return max(range(k), key=lambda i: (_median(values[i]), -i))
    if agg == "lcb":
        return max(range(k), key=lambda i: (q[i] - z * _sd(values[i]) / math.sqrt(max(1, n)), -i))
    raise ValueError(f"root_agg {agg!r}: choose one of {ROOT_AGGS}")


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def _sd(xs: list[float]) -> float:
    """Sample standard deviation (0 for fewer than two values)."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def _diff_se(vs: list[float], base: list[float]) -> float:
    """Standard error of mean(vs - base): the rollouts are paired (shared worlds), so difference them first."""
    n = len(vs)
    if n < 2:
        return 0.0
    diffs = [a - b for a, b in zip(vs, base)]
    m = sum(diffs) / n
    return math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1) / n)

def search_action(battle: Battle, me: int, cfg: SearchConfig, seed: int, rng: random.Random | None = None,
                  own_policy: Policy | None = None,
                  opp_cfgs: list[SearchConfig] | None = None,
                  hits: dict | None = None) -> tuple[Action, SearchResult | None]:
    """The searched action for ``me`` (the base policy's when there is no real choice). ``hits``: the hit log of the
    game (battle_bot.hit_log), used only when ``cfg.hit_filter``."""
    res = search(battle, me, cfg, seed, own_policy, opp_cfgs, hits=hits)
    if res is not None:
        return res.best, res
    return base_action(battle, me, cfg.base_mode, rng or random.Random(seed)), None