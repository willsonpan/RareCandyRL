"""Search vs an opponent on paired games: Greedy by default, any behaviour policy, or another search.
No PyTorch needed unless --vq.

    python -m battle_bot.search_eval --search-preset sharp --games 800 --workers 10 --seed 7600000 --json runs/x.json
    python -m battle_bot.search_eval --search-preset sharp --random-rules-share 1.0 --games 800 --seed 7600000 --json runs/y.json
    python -m battle_bot.search_eval --search-preset sharp_d1 --vq checkpoints/vq100k.pt ...     # V scores rollout ends
    python -m battle_bot.search_eval --search-preset sharp --opponent maxdamage ...               # greedy_r1500, eps25, random
    python -m battle_bot.search_eval --search-preset sharp --vq CKPT --opponent search:sharp ...  # head to head

Each team pair is played twice, with the search on each side, so team luck cancels out. Every game is recorded
(``per_game``): runs with the same --seed, --games and --opponent can be compared game by game (paired.py).
``--privileged`` searches the real battle (knows the opponent's hidden team): for comparison only.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from engine import Battle, Dex, Rules, observe
from heuristics.bots import GreedyBot

from . import rulesets
from .behavior import make_policy
from .search import Policy, SearchConfig, add_search_arguments, config_from_args, config_from_spec, search_action


def game_rules(preset: str, random_share: float, seed: int, attempt: int = 0) -> Rules:
    """The rules of one game (rulesets.py), keyed on the game seed alone (both sides of a team pair share them)."""
    return rulesets.game_rules(preset, random_share, seed * 1_000_003, None, attempt)


def setup_game(preset: str, random_share: float, seed: int) -> tuple[Rules, Dex, list]:
    """(rules, dex, both teams) of the game with this seed."""
    return rulesets.setup_game(preset, random_share, seed * 1_000_003, seed)


def make_opponent(spec: str, dex: Dex, rules: Rules, seed: int) -> Policy:
    """The other side: "greedy" (the baseline GreedyBot), a behaviour spec (behavior.py: maxdamage,
    greedy_r1500, eps25, random ...) or "search:<search spec>" (search.config_from_spec) for head-to-head games."""
    if spec == "greedy":
        bot = GreedyBot(seed=seed + 1)
        bot.team(dex, rules)                             # sets the bot up (and advances its stream)
        return lambda battle, side: bot.choose(observe(battle, side), battle.request(side))
    if spec.startswith("search:"):
        cfg = config_from_spec(spec[len("search:"):])
        rng = random.Random(seed + 3)

        def searched(battle: Battle, side: int):
            return search_action(battle, side, cfg, seed=rng.randrange(2 ** 31), rng=rng)[0]
        return searched
    return make_policy(spec, dex, rules, seed + 1)


def play_game(spec: tuple) -> tuple[int | None, int, int]:
    """(winner, search side, searched decisions) of one game.
    ``spec`` = (seed, search side, SearchConfig values, preset[, random-rules share[, opponent spec]])."""
    seed, search_side, cfg_values, preset, *rest = spec
    random_share = float(rest[0]) if rest and rest[0] is not None else 0.0
    opponent = rest[1] if len(rest) > 1 and rest[1] else "greedy"
    rules, dex, teams = setup_game(preset, random_share, seed)
    battle = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    battle.start()
    opp = make_opponent(opponent, dex, rules, seed)
    cfg = SearchConfig(**cfg_values)
    srng = random.Random(seed + 2)
    searched = 0
    while not battle.ended:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind in ("wait", "end"):
                continue
            if side == search_side:
                action, res = search_action(battle, side, cfg, seed=srng.randrange(2 ** 31), rng=srng)
                searched += res is not None
            else:
                action = opp(battle, side)
            choices[side] = action
        battle.step(choices)
    return battle.winner, search_side, searched


def run(games: int, cfg: SearchConfig, workers: int, seed: int, preset: str, random_rules_share: float = 0.0,
        opponent: str = "greedy") -> dict[str, Any]:
    specs = []
    for i in range((games + 1) // 2):
        for side in (0, 1):                              # same teams, rules and seed, search on each side in turn
            specs.append((seed + i, side, asdict(cfg), preset, random_rules_share, opponent))
    specs = specs[:games]
    wins = losses = ties = searched = 0
    per_game: list[dict[str, Any]] = []
    t0 = time.time()

    def record(result: tuple[int | None, int, int], done: int) -> None:
        nonlocal wins, losses, ties, searched
        winner, side, n = result
        searched += n
        if winner is None:
            ties += 1
            score = 0.5
        elif winner == side:
            wins += 1
            score = 1.0
        else:
            losses += 1
            score = 0.0
        per_game.append({"seed": specs[done - 1][0], "side": side, "score": score})
        if done % 10 == 0 or done == len(specs):
            rate = wins / done
            print(f"{done}/{len(specs)} games: search wins {rate:.1%} +- {1.96 * math.sqrt(rate * (1 - rate) / done):.1%} "
                  f"({wins}-{losses}-{ties}), {time.time() - t0:.0f}s", flush=True)

    if workers <= 1:
        for k, spec in enumerate(specs, 1):
            record(play_game(spec), k)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for k, result in enumerate(ex.map(play_game, specs, chunksize=1), 1):
                record(result, k)
    n = max(1, len(specs))
    return {"win_rate": wins / n, "wins": wins, "losses": losses, "ties": ties, "games": n,
            "searched_decisions": searched, "seconds": time.time() - t0, "seed": seed,
            "random_rules_share": random_rules_share, "opponent": opponent, "per_game": per_game}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rollout search vs an opponent on paired games")
    p.add_argument("--games", type=int, default=200, help="games (even: each team pair is played from both sides)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    add_search_arguments(p)
    p.add_argument("--privileged", action="store_true",
                   help="search the real battle (sees the opponent's hidden team and move): for comparison only")
    p.add_argument("--opponent", default="greedy",
                   help="greedy, a behaviour spec (maxdamage, greedy_r1500, eps25, random) or search:<spec>")
    p.add_argument("--preset", type=str, default="gen3_ou")
    p.add_argument("--random-rules-share", type=float, default=0.0,
                   help="share of games played under a freshly sampled rule set (rulesets.py); 1.0 = all random")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--json", type=str, default=None, help="also write the result (games, config) to this file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = config_from_args(a, fair=not a.privileged)
    if a.opponent.startswith("search:"):
        config_from_spec(a.opponent[len("search:"):])     # fail early on a typo
    leaf = cfg.vq_path or "HP rule"
    print(f"{'privileged' if a.privileged else 'fair'} search ({cfg.rollouts} rollouts x {cfg.depth} steps after the "
          f"move, top {cfg.candidates} actions, min gap {cfg.min_gap}, min z {cfg.min_z}, rollout ends scored by "
          f"{leaf}) vs {a.opponent}, {a.games} games, {a.workers} workers, "
          f"{f'{a.random_rules_share:.0%} random rules / ' if a.random_rules_share else ''}{a.preset}", flush=True)
    res = run(a.games, cfg, a.workers, a.seed, a.preset, a.random_rules_share, a.opponent)
    rate, n = res["win_rate"], res["games"]
    print(f"result: search wins {rate:.1%} +- {1.96 * math.sqrt(rate * (1 - rate) / n):.1%} against {a.opponent} "
          f"({res['wins']}-{res['losses']}-{res['ties']}), {res['searched_decisions']} searched decisions, "
          f"{res['seconds'] / 60:.1f} min")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({**res, "ci95": 1.96 * math.sqrt(rate * (1 - rate) / n), "config": asdict(cfg),
                                            "vq": cfg.vq_path}, indent=2))


if __name__ == "__main__":
    main()