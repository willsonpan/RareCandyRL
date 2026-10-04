"""Step 8 - win-rate evaluation of the learned bot against the heuristic bots.

Report wins / losses / draws and a 95% interval (n games: +-1.96 * sqrt(p(1-p)/n)); use the same seeds for every
checkpoint so results are comparable. Reference points: Greedy beats Max Damage ~66% and Random ~90%.
"""

from __future__ import annotations

from typing import Any, Callable

from engine.dex import Dex
from engine.rules import Rules

from .agent import LearnedBot
from .features import ActionIndexer
from .rollout import bot_policy_fn, play_episode


def evaluate_matchup(dex: Dex, bot_a: Any, bot_b: Any, n_games: int,
                     rules_sampler: Callable[[], Rules],
                     indexer: ActionIndexer,
                     *, seed: int = 0) -> dict[str, float]:
    """Play ``n_games`` between two bots, swapping sides every game; return bot_a's results.

    Pseudo-code:
        wins = losses = draws = 0
        for i in range(n_games):
            rules = rules_sampler()
            a_side = i % 2
            bots = {a_side: bot_a, 1 - a_side: bot_b}
            teams = [None, None]
            for side, bot in bots.items():
                teams[side] = bot.team(dex, rules)
            policies = {side: bot_policy_fn(bot) for side, bot in bots.items()}
            battle, _ = play_episode(dex, rules, policies, indexer, seed=seed + i, record=(), teams=tuple(teams))
            if battle.winner is None: draws += 1
            elif battle.winner == a_side: wins += 1
            else: losses += 1
        p = wins / n_games
        return {"win_rate": p, "wins": wins, "losses": losses, "draws": draws, "n": n_games,
                "ci95": 1.96 * (p * (1 - p) / n_games) ** 0.5}

    Names:
        inputs    bot_a, bot_b (bot protocol), rules_sampler, indexer, seed
        uses      rollout.play_episode, rollout.bot_policy_fn, bot.team
        produces  results dict
    """
    raise NotImplementedError("evaluate_matchup")


def evaluate_vs_greedy(dex: Dex, learned: LearnedBot, n_games: int = 500,
                       *, preset: str = "gen3_ou") -> dict[str, float]:
    """Head-to-head against ``GreedyBot`` on one preset.

    Pseudo-code:
        return evaluate_matchup(dex, learned, GreedyBot(seed=1), n_games,
                                rules_sampler=lambda: Rules(preset=preset), indexer=ActionIndexer(dex))

    Names:
        uses      heuristics.bots.GreedyBot, evaluate_matchup
    """
    raise NotImplementedError("evaluate_vs_greedy")


def evaluate_random_rules(dex: Dex, learned: LearnedBot, n_games: int = 500,
                          ) -> dict[str, float]:
    """Against ``GreedyBot`` under a freshly sampled rule set each game (generalisation check).

    Pseudo-code:
        rng = random.Random(12345)
        return evaluate_matchup(dex, learned, GreedyBot(seed=1), n_games,
                                rules_sampler=lambda: Rules.sample(rng), indexer=ActionIndexer(dex))
        (each sampled rule set may need its own dex: Dex.load(rules.gen, rules.chart))

    Names:
        uses      Rules.sample, heuristics.bots.GreedyBot, evaluate_matchup
    """
    raise NotImplementedError("evaluate_random_rules")
