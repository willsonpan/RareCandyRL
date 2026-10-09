"""Step 8 - win rates of the learned bot against the heuristic bots.

Always report wins / losses / draws and a 95% interval, and use the same seeds for every checkpoint so
numbers are comparable. Reference points: Greedy beats Max Damage ~66% and Random ~90% (gen 3 OU).
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

from engine.dex import Dex
from engine.rules import Rules
from heuristics.bots import GreedyBot

from .agent import LearnedBot
from .features import MAX_MOVES, MAX_TEAM, ActionIndexer
from .rollout import bot_policy_fn, dex_for, play_episode
from .rulesets import sampled_rules

GREEDY_SEED = 1              # the opponent's seed is fixed so every checkpoint meets the same teams
RANDOM_RULES_SEED = 12345    # same sequence of sampled rule sets for every checkpoint


def evaluate_matchup(dex: Dex, bot_a: Any, bot_b: Any, n_games: int,
                     rules_sampler: Callable[[], Rules],
                     indexer: ActionIndexer,
                     *, seed: int = 0) -> dict[str, float]:
    """Play ``n_games`` between two bots (sides swapped every game) and return bot_a's record.

    Each game uses the dex of its own rules (``dex`` when they match), so sampled gen 1-2 rule sets work.
    ``ci95`` is the half-width of the 95% interval of the win rate (normal approximation).
    """
    if n_games <= 0:
        raise ValueError("n_games must be positive")
    wins = losses = draws = 0
    for i in range(n_games):
        rules = rules_sampler()
        game_dex = dex if (rules.gen, rules.chart) == (dex.gen, dex.chart) else dex_for(rules)
        a = i % 2
        bots = {a: bot_a, 1 - a: bot_b}
        teams: list = [None, None]
        for side, bot in bots.items():
            teams[side] = bot.team(game_dex, rules)
        policies = {side: bot_policy_fn(bot) for side, bot in bots.items()}
        battle, _ = play_episode(game_dex, rules, policies, indexer, seed=seed + i, record=(), teams=tuple(teams))
        if battle.winner is None:
            draws += 1
        elif battle.winner == a:
            wins += 1
        else:
            losses += 1
    p = wins / n_games
    return {"win_rate": p, "wins": wins, "losses": losses, "draws": draws, "n": n_games,
            "ci95": 1.96 * math.sqrt(p * (1 - p) / n_games)}


def evaluate_vs_greedy(dex: Dex, learned: LearnedBot, n_games: int = 500,
                       *, preset: str = "gen3_ou") -> dict[str, float]:
    """``evaluate_matchup`` against a fixed-seed GreedyBot on one preset."""
    rules = Rules(preset=preset)
    game_dex = dex if (rules.gen, rules.chart) == (dex.gen, dex.chart) else dex_for(rules)
    return evaluate_matchup(game_dex, learned, GreedyBot(seed=GREEDY_SEED), n_games,
                            lambda: Rules(preset=preset), ActionIndexer(game_dex))


def evaluate_random_rules(dex: Dex, learned: LearnedBot, n_games: int = 500,
                          ) -> dict[str, float]:
    """Against a fixed-seed GreedyBot with a new sampled rule set each game (the same sequence every call; bag items
    off unless the network's layout has item slots, as in its training data - see rulesets.py)."""
    rng = random.Random(RANDOM_RULES_SEED)
    bag = _bag_kinds(learned)
    return evaluate_matchup(dex, learned, GreedyBot(seed=GREEDY_SEED), n_games,
                            lambda: sampled_rules(rng, bag), ActionIndexer(dex))


def _bag_kinds(bot: Any) -> int | None:
    """Bag-item kinds in a trained bot's action layout (None for heuristic bots or a layout without item slots)."""
    net = getattr(bot, "net", None)
    if net is None:
        return None
    base = ActionIndexer(Dex.load(), max_moves=MAX_MOVES, max_team=MAX_TEAM).n_actions
    return (net.config["n_actions"] - base) // MAX_TEAM or None


# ------------------------------------------------------------------------------------------------ parallel evaluation
# ``evaluate_matchup`` plays its games one after another and the bots' random streams depend on the order. The functions
# below give every game its own deterministic seeds (teams, tie-breaks, rule sets), so a win rate is identical whatever the
# number of worker processes, and games can be spread over all cores (8 workers ~ 7x faster).

_BOT_CACHE: dict[str, Any] = {}          # per process: loaded networks (loading a checkpoint is slow, playing is not)
_DEX_CACHE: dict[tuple, Dex] = {}


def _bot(spec: str, seed: int, sample: bool) -> Any:
    """Bot from a spec: ``greedy`` | ``maxdamage`` | ``random`` | ``ckpt:<path>`` (a trained network)."""
    if spec == "greedy":
        return GreedyBot(seed=seed)
    if spec == "maxdamage":
        from heuristics.bots import MaxDamageBot
        return MaxDamageBot(seed=seed)
    if spec == "random":
        from web.bots import RandomBot
        return RandomBot(seed=seed)
    if spec.startswith("ckpt:"):
        key = f"{spec}|{sample}"
        if key not in _BOT_CACHE:
            import torch
            torch.set_num_threads(1)                       # one thread per worker process
            _BOT_CACHE[key] = LearnedBot(spec[5:], seed=seed, deterministic=not sample)
        bot = _BOT_CACHE[key]
        bot.rng = random.Random(seed)                      # team drawing restarts for every game
        return bot
    raise ValueError(f"unknown bot spec {spec!r} (greedy | maxdamage | random | ckpt:<path>)")


def _play_one(task: tuple) -> int:
    """One game; returns 1 if bot A won, -1 if it lost, 0 for a draw. Side of A alternates with the game number."""
    spec_a, spec_b, rules_name, i, seed, sample = task
    a_side = i % 2
    bots = {a_side: _bot(spec_a, seed * 7919 + i * 2, sample), 1 - a_side: _bot(spec_b, seed * 7919 + i * 2 + 1, sample)}
    if rules_name == "random":
        # item slots only if every network in the game has them (the heuristic bots can use items either way)
        kinds = [_bag_kinds(b) for b in bots.values() if getattr(b, "net", None) is not None]
        bag = min(kinds) if kinds and all(kinds) else None
        rules = sampled_rules(random.Random(RANDOM_RULES_SEED + i), bag)
    else:
        rules = Rules(preset=rules_name)
    key = (rules.gen, rules.chart)
    if key not in _DEX_CACHE:
        _DEX_CACHE[key] = dex_for(rules)
    dex = _DEX_CACHE[key]
    teams: list = [None, None]
    for side, bot in bots.items():
        teams[side] = bot.team(dex, rules)
    policies = {side: bot_policy_fn(bot) for side, bot in bots.items()}
    battle, _ = play_episode(dex, rules, policies, ActionIndexer(dex), seed=seed + i, record=(), teams=tuple(teams))
    if battle.winner is None:
        return 0
    return 1 if battle.winner == a_side else -1


def evaluate_parallel(spec_a: str, spec_b: str, n_games: int, *, rules: str = "gen3_ou", workers: int = 1,
                      seed: int = 0, sample: bool = False, progress: bool = False) -> dict[str, float]:
    """Bot A (spec) against bot B (spec) over ``n_games`` games on ``workers`` processes; the same record as
    ``evaluate_matchup`` (win_rate, wins, losses, draws, n, ci95) plus ``seconds``. Deterministic for any ``workers``."""
    import multiprocessing as mp
    import time
    from concurrent.futures import ProcessPoolExecutor
    if n_games <= 0:
        raise ValueError("n_games must be positive")
    tasks = [(spec_a, spec_b, rules, i, seed, sample) for i in range(n_games)]
    t0 = time.time()
    results: list[int] = []
    if workers <= 1:
        for t in tasks:
            results.append(_play_one(t))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for k, r in enumerate(ex.map(_play_one, tasks, chunksize=max(1, min(8, n_games // (4 * workers) or 1))), 1):
                results.append(r)
                if progress and k % max(1, n_games // 5) == 0:
                    print(f"  {k}/{n_games} games, {time.time() - t0:.0f}s", flush=True)
    wins, losses, draws = results.count(1), results.count(-1), results.count(0)
    p = wins / n_games
    return {"win_rate": p, "wins": wins, "losses": losses, "draws": draws, "n": n_games,
            "ci95": 1.96 * math.sqrt(p * (1 - p) / n_games), "seconds": time.time() - t0}
