"""Behaviour policies for the RL training games (random rule sets): who plays each side.

A policy has the search's signature, ``policy(battle, side) -> Action | None`` (None: nothing to decide), and decides
from ``observe(battle, side)`` alone - except ``search_fast``, which copies the battle to play out guessed worlds, like
the search bot, and still uses only what its side has seen. Policies are named by short specs, stored in every game
record:

    greedy          GreedyBot
    greedy_r<R>     a rating-R player (heuristics.predict: softmax over Greedy's scores plus random clicks; ~1800 is
                    close to Greedy, lower ratings explore more), e.g. greedy_r1600
    eps<P>          Greedy, but a uniformly random legal action P% of the time, e.g. eps25
    maxdamage       MaxDamageBot
    random          a uniformly random legal action
    search_fast     the fast rollout search (4 guessed worlds x 2 steps): the improved policy, for policy iteration

Why a mix: the value network must judge positions and moves Greedy itself would not reach or choose (the search's
whole point is to leave Greedy's move), so the data needs exploration and opponents other than Greedy.
"""

from __future__ import annotations

import random
import re
from typing import Any, Callable

from engine import Battle, Dex, observe
from engine.actions import Action, Request
from heuristics.bots import GreedyBot, MaxDamageBot
from heuristics.predict import sample_action

from .search import make_config, search_action

Policy = Callable[[Battle, int], "Action | None"]

# family -> weight; each side of each game draws its policy independently from this mix
DEFAULT_MIX: dict[str, float] = {"greedy": 25.0, "greedy_r": 30.0, "eps": 15.0, "maxdamage": 10.0, "random": 5.0,
                                 "search_fast": 15.0}
RATINGS = (1300, 1400, 1500, 1600, 1700, 1800)
EPS = (10, 25)


def spec_family(spec: str) -> str:
    """The mix family of a spec: greedy_r1600 -> greedy_r, eps25 -> eps, the rest as is."""
    if spec.startswith("greedy_r"):
        return "greedy_r"
    if re.fullmatch(r"eps\d+", spec):
        return "eps"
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


def _from_request(choose: Callable[[dict, Request], Action]) -> Policy:
    """A policy from a choose(observation, request) function (None when there is nothing to decide)."""
    def policy(battle: Battle, side: int) -> Action | None:
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        return choose(observe(battle, side), req)
    return policy


def _greedy(dex: Dex, rules: Any, seed: int) -> GreedyBot:
    bot = GreedyBot(seed=seed)
    bot.dex, bot.rules = dex, rules                      # what team() sets; the bot's own team is not needed
    return bot


def make_policy(spec: str, dex: Dex, rules: Any, seed: int) -> Policy:
    """The policy of a spec for one game under ``rules`` (call once per game)."""
    rng = random.Random(seed)
    if spec == "greedy":
        return _from_request(_greedy(dex, rules, seed).choose)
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
    if spec == "random":
        return _from_request(lambda obs, req: rng.choice(list(req.actions)))
    if spec == "search_fast":
        cfg = make_config("fast")

        def search_policy(battle: Battle, side: int) -> Action | None:
            req = battle.request(side)
            if req.kind in ("wait", "end") or not req.actions:
                return None
            action, _ = search_action(battle, side, cfg, seed=rng.randrange(2 ** 31), rng=rng)
            return action
        return search_policy
    raise ValueError(f"unknown behaviour spec {spec!r} (greedy, greedy_r<R>, eps<P>, maxdamage, random, search_fast)")