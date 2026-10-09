"""Go / no-go test for search-based training: does rollout search (search.py) beat Greedy? No PyTorch needed.

    python -m battle_bot.search_eval --games 200 --workers 8
    python -m battle_bot.search_eval --games 200 --workers 8 --rollouts 8 --depth 8 --candidates 4
    python -m battle_bot.search_eval --search-preset sharp --games 400 --random-rules-share 1.0   # random rule sets

Each team pair is played twice with the search on each side (team luck cancels out). Prints the search side's win
rate against Greedy with a 95% interval. The default (fair) search sees only what our side has seen, so its win rate
is the honest ceiling of what its labels can teach. ``--privileged`` searches the real battle instead (for
comparison only: it knows the opponent's next move).
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Any

from engine import Battle, Dex, Rules, observe
from heuristics.bots import GreedyBot

from . import rulesets
from .search import SearchConfig, add_search_arguments, config_from_args, search_action


def _own_policy(checkpoint: str | None, dex: Dex, rules: Rules, seed: int) -> Any:
    """The trained network as our side's policy inside the search, set up for this game's rules (the network itself
    is loaded once per worker; needs PyTorch)."""
    if not checkpoint:
        return None
    from .collect_search import own_policy_from
    return own_policy_from(checkpoint, dex, rules, seed)


def game_rules(preset: str, random_share: float, seed: int, attempt: int = 0) -> Rules:
    """The rules of one game (rulesets.py): ``preset``, or with probability ``random_share`` a sampled rule set.

    Keyed on the game seed alone, so both sides of a team pair get the same rules and the paired comparison still
    cancels the matchup. Bag items are off in sampled rule sets, as in every network's training and evaluation data.
    """
    return rulesets.game_rules(preset, random_share, seed * 1_000_003, None, attempt)


def setup_game(preset: str, random_share: float, seed: int) -> tuple[Rules, Dex, list]:
    """(rules, dex, both teams) of the game with this seed; a sampled rule set that can not fill two teams is re-drawn."""
    return rulesets.setup_game(preset, random_share, seed * 1_000_003, seed)


def play_game(spec: tuple[int, int, dict[str, Any], str]) -> tuple[int | None, int, int]:
    """(winner, search side, searched decisions) of one game: search on ``search_side``, Greedy on the other.
    ``spec`` = (seed, search side, SearchConfig values, preset[, checkpoint of our policy inside the search]
    [, share of games played under sampled rules])."""
    seed, search_side, cfg_values, preset, *rest = spec
    checkpoint = rest[0] if rest else None
    random_share = float(rest[1]) if len(rest) > 1 and rest[1] is not None else 0.0
    rules, dex, teams = setup_game(preset, random_share, seed)
    battle = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    battle.start()
    greedy = GreedyBot(seed=seed + 1)
    greedy.team(dex, rules)                              # sets up the bot; its own team is not used
    cfg = SearchConfig(**cfg_values)
    srng = random.Random(seed + 2)
    own = _own_policy(checkpoint, dex, rules, seed)
    searched = 0
    while not battle.ended:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind in ("wait", "end"):
                continue
            if side == search_side:
                action, res = search_action(battle, side, cfg, seed=srng.randrange(2 ** 31), rng=srng,
                                            own_policy=own)
                searched += res is not None
            else:
                action = greedy.choose(observe(battle, side), req)
            choices[side] = action
        battle.step(choices)
    return battle.winner, search_side, searched


def run(games: int, cfg: SearchConfig, workers: int, seed: int, preset: str,
        checkpoint: str | None = None, random_rules_share: float = 0.0) -> dict[str, float]:
    specs = []
    for i in range((games + 1) // 2):
        for side in (0, 1):                              # same teams, rules and seed, search on each side in turn
            specs.append((seed + i, side, asdict(cfg), preset, checkpoint, random_rules_share))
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
            "random_rules_share": random_rules_share, "per_game": per_game}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rollout search vs Greedy (go / no-go test for search-based training)")
    p.add_argument("--games", type=int, default=200, help="games (even: each team pair is played from both sides)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    add_search_arguments(p)
    p.add_argument("--value", type=str, default="",
                   help="learned position value (train_value.py) to score rollout ends; default: the HP rule")
    p.add_argument("--privileged", action="store_true",
                   help="search the real battle (sees the opponent's hidden team and move): not learnable, for comparison")
    p.add_argument("--policy-checkpoint", type=str, default=None,
                   help="trained network used as our policy inside the search (default move, candidate, rollouts)")
    p.add_argument("--preset", type=str, default="gen3_ou")
    p.add_argument("--random-rules-share", type=float, default=0.0,
                   help="share of games played under a freshly sampled rule set (Rules.sample) instead of --preset; "
                        "1.0 = all random, 0.3 = 70%% preset / 30%% random")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--json", type=str, default=None, help="also write the result (win rate, interval, config) to this file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = config_from_args(a, fair=not a.privileged, value_path=a.value)
    print(f"{'privileged' if a.privileged else 'fair'} search ({cfg.rollouts} rollouts x {cfg.depth} steps, top "
          f"{cfg.candidates} actions, min gap {cfg.min_gap}, min z {cfg.min_z}, "
          f"rollout ends scored by {a.value or 'HP rule'}) vs Greedy, "
          f"{a.games} games, {a.workers} workers, "
          f"{f'{a.random_rules_share:.0%} random rules / ' if a.random_rules_share else ''}{a.preset}",
          flush=True)
    if a.policy_checkpoint:
        print(f"our policy inside the search: {a.policy_checkpoint}", flush=True)
    res = run(a.games, cfg, a.workers, a.seed, a.preset, a.policy_checkpoint, a.random_rules_share)
    rate, n = res["win_rate"], res["games"]
    print(f"result: search wins {rate:.1%} +- {1.96 * math.sqrt(rate * (1 - rate) / n):.1%} against Greedy "
          f"({res['wins']}-{res['losses']}-{res['ties']}), {res['searched_decisions']} searched decisions, "
          f"{res['seconds'] / 60:.1f} min")
    if a.json:
        import json
        from pathlib import Path
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({**res, "ci95": 1.96 * math.sqrt(rate * (1 - rate) / n), "config": asdict(cfg),
                                            "value": a.value, "policy_checkpoint": a.policy_checkpoint}, indent=2))


if __name__ == "__main__":
    main()
