"""Behaviour policies for the RL training games (random rule sets): who plays each side.

A policy has the search's signature, ``policy(battle, side) -> Action | None`` (None: nothing to decide), and decides
from ``observe(battle, side)`` alone - except the search policies, which copy the battle to play out guessed worlds
like the search bot, and still use only what their side has seen. Policies are named by short specs, stored in every
game record:

    greedy          GreedyBot
    greedy_r<R>     a rating-R player (heuristics.predict: softmax over Greedy's scores plus random clicks; ~1800 is
                    close to Greedy, lower ratings explore more), e.g. greedy_r1600
    eps<P>          Greedy, but a uniformly random legal action P% of the time, e.g. eps25
    maxdamage       MaxDamageBot
    random          a uniformly random legal action
    style<N>        generated playing style N (style_params): a softmax over a blend of Greedy's and MaxDamage's
                    move rankings, with its own temperature, switch and status-move tendencies and random clicks
    search_fast     the fast rollout search (4 guessed worlds x 2 steps): the improved policy, for policy iteration
    search:<spec>   any fair search by its spec (search.config_from_spec), e.g. search:sharp (the HP rule) or
                    search:sharp:checkpoints/vq100k.pt (the trained search bot): the RL stage's on-policy games

Why a mix: the value network must judge positions and moves Greedy itself would not reach or choose (the search's
whole point is to leave Greedy's move), so the data needs exploration and opponents other than Greedy.
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any, Callable

from engine import Battle, Dex, observe
from engine.actions import Action, Request
from heuristics.bots import GreedyBot, MaxDamageBot
from heuristics.predict import sample_action
from heuristics.score import score_legal_actions

from .search import config_from_spec, make_config, search_action

Policy = Callable[[Battle, int], "Action | None"]

# family -> weight; each side of each game draws its policy independently from this mix
DEFAULT_MIX: dict[str, float] = {"greedy": 25.0, "greedy_r": 30.0, "eps": 15.0, "maxdamage": 10.0, "random": 5.0,
                                 "search_fast": 15.0}
RATINGS = (1300, 1400, 1500, 1600, 1700, 1800)
EPS = (10, 25)
_SPEC_HELP = "greedy, greedy_r<R>, eps<P>, maxdamage, random, style<N>, search_fast, search:<spec>"


def spec_family(spec: str) -> str:
    """The mix family of a spec: greedy_r1600 -> greedy_r, eps25 -> eps, style7 -> style, search:<spec> -> search."""
    if spec.startswith("greedy_r"):
        return "greedy_r"
    if re.fullmatch(r"eps\d+", spec):
        return "eps"
    if re.fullmatch(r"style\d+", spec):
        return "style"
    if spec.startswith("search:"):
        return "search"
    return spec


def sample_spec(rng: random.Random, mix: dict[str, float] | None = None) -> str:
    """Draw one side's policy spec from ``mix`` (default ``DEFAULT_MIX``)."""
    mix = mix or DEFAULT_MIX
    families = sorted(mix)
    r, acc, fam = rng.random() * sum(mix.values()), 0.0, families[-1]
    for f in families:
        acc += mix[f]
        if acc >= r:
            fam = f
            break
    if fam == "greedy_r":
        return f"greedy_r{rng.choice(RATINGS)}"
    if fam == "eps":
        return f"eps{rng.choice(EPS)}"
    return fam


def pick_weighted(rng: random.Random, weights: dict[str, float]) -> str:
    """One key of ``weights``, drawn with probability proportional to its weight (keys taken in sorted order)."""
    keys = sorted(weights)
    r, acc = rng.random() * sum(weights.values()), 0.0
    for k in keys:
        acc += weights[k]
        if acc >= r:
            return k
    return keys[-1]


def check_spec(spec: str) -> None:
    """Raise ValueError for a spec ``make_policy`` would reject, a privileged search, or a missing checkpoint."""
    if spec in ("greedy", "greedy_lt", "maxdamage", "random", "search_fast") or re.fullmatch(r"greedy_r\d+|eps\d+|style\d+", spec):
        return
    if spec.startswith("search:"):
        cfg = config_from_spec(spec[len("search:"):])
        if not getattr(cfg, "fair", True):
            raise ValueError(f"behaviour spec {spec!r}: a privileged search reads hidden information")
        path = getattr(cfg, "vq_path", "") or ""
        if path and not Path(path).exists():
            raise ValueError(f"behaviour spec {spec!r}: checkpoint {path} not found")
        return
    raise ValueError(f"unknown behaviour spec {spec!r} ({_SPEC_HELP})")


def _from_request(choose: Callable[[dict, Request], Action]) -> Policy:
    """A policy from a choose(observation, request) function (None when there is nothing to decide)."""
    def policy(battle: Battle, side: int) -> Action | None:
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        return choose(observe(battle, side), req)
    return policy


def _greedy(dex: Dex, rules: Any, seed: int, mode: str = "greedy") -> GreedyBot:
    bot = GreedyBot(seed=seed)
    bot.mode = mode                                      # "greedy_lt": A1's long-term terms (heuristics/score.py)
    bot.dex, bot.rules = dex, rules                      # what team() sets; the bot's own team is not needed
    return bot


def _search_policy(cfg: Any, rng: random.Random, on_search: Callable | None = None) -> Policy:
    """A searching policy: one search per decision, seeded from the policy's own random stream. ``on_search(battle,
    side, result)`` (optional) sees every SearchResult (None when there was no real choice). It only reads, so a
    recorded game is exactly the game that would have been played without recording."""
    def search_policy(battle: Battle, side: int) -> Action | None:
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        action, res = search_action(battle, side, cfg, seed=rng.randrange(2 ** 31), rng=rng)
        if on_search is not None:
            on_search(battle, side, res)
        return action
    return search_policy


# ---------------------------------------------------------------- generated playing styles
def style_params(k: int) -> dict[str, float]:
    """The parameters of generated style k (deterministic in k):
    w        weight of Greedy's ranking against MaxDamage's (1 = pure Greedy ranking)
    tau      softmax temperature over the blended ranking (low = nearly deterministic)
    switch   added to every switch's ranking (negative: stays in, positive: switches a lot)
    status   added to every status move's ranking (setup / status lover or hater)
    eps      chance of a uniformly random legal action"""
    r = random.Random(f"style-{k}")
    return {"w": r.random(), "tau": math.exp(r.uniform(math.log(0.03), math.log(0.5))),
            "switch": r.uniform(-0.5, 0.3), "status": r.uniform(-0.3, 0.3), "eps": r.uniform(0.0, 0.1)}


def _ranks(scored: list) -> dict:
    """{action: rank in [0, 1]} (1 = best; ties share their mean rank)."""
    n = len(scored)
    if n == 1:
        return {scored[0][0]: 1.0}
    order = sorted(range(n), key=lambda i: scored[i][1])
    out, i = {}, 0
    while i < n:
        j = i
        while j + 1 < n and scored[order[j + 1]][1] == scored[order[i]][1]:
            j += 1
        r = (i + j) / 2 / (n - 1)
        for t in range(i, j + 1):
            out[scored[order[t]][0]] = r
        i = j + 1
    return out


def _style_policy(p: dict[str, float], rng: random.Random) -> Policy:
    def policy(battle: Battle, side: int) -> Action | None:
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        acts = list(req.actions)
        if len(acts) == 1:
            return acts[0]
        if rng.random() < p["eps"]:
            return rng.choice(acts)
        obs = observe(battle, side)
        rg = _ranks(score_legal_actions(obs, req, battle.dex, mode="greedy", rules=battle.rules))
        rm = _ranks(score_legal_actions(obs, req, battle.dex, mode="maxdamage", rules=battle.rules))
        active = battle.sides[side].active
        logits = []
        for a in acts:
            x = p["w"] * rg.get(a, 0.0) + (1.0 - p["w"]) * rm.get(a, 0.0)
            if a.kind == "switch":
                x += p["switch"]
            elif a.kind == "move" and active is not None and 0 <= a.index < len(active.moves):
                mv = battle.dex.moves.get(active.moves[a.index].id)
                if mv is not None and mv.category == "Status":
                    x += p["status"]
            logits.append(x / p["tau"])
        m = max(logits)
        weights = [math.exp(v - m) for v in logits]
        r, acc = rng.random() * sum(weights), 0.0
        for a, w in zip(acts, weights):
            acc += w
            if r < acc:
                return a
        return acts[-1]
    return policy


def make_policy(spec: str, dex: Dex, rules: Any, seed: int, on_search: Callable | None = None) -> Policy:
    """The policy of a spec for one game under ``rules`` (call once per game). ``on_search``: see ``_search_policy``
    (used only by the search specs)."""
    rng = random.Random(seed)
    if spec == "greedy":
        return _from_request(_greedy(dex, rules, seed).choose)
    if spec == "greedy_lt":
        return _from_request(_greedy(dex, rules, seed, mode="greedy_lt").choose)
    if spec == "maxdamage":
        bot = MaxDamageBot(seed=seed)
        bot.dex, bot.rules = dex, rules
        return _from_request(bot.choose)
    m = re.fullmatch(r"greedy_r(\d+)", spec)
    if m:
        rating = float(m.group(1))
        return _from_request(lambda obs, req: sample_action(obs, req, dex, rng, rules, rating))
    m = re.fullmatch(r"eps(\d+)", spec)
    if m:
        eps, bot = int(m.group(1)) / 100.0, _greedy(dex, rules, seed)

        def eps_choose(obs: dict, req: Request) -> Action:
            if rng.random() < eps:
                return rng.choice(list(req.actions))
            return bot.choose(obs, req)
        return _from_request(eps_choose)
    m = re.fullmatch(r"style(\d+)", spec)
    if m:
        return _style_policy(style_params(int(m.group(1))), rng)
    if spec == "random":
        return _from_request(lambda obs, req: rng.choice(list(req.actions)))
    if spec == "search_fast":
        return _search_policy(make_config("fast"), rng, on_search)
    if spec.startswith("search:"):
        check_spec(spec)
        return _search_policy(config_from_spec(spec[len("search:"):]), rng, on_search)
    raise ValueError(f"unknown behaviour spec {spec!r} ({_SPEC_HELP})")