"""Command line: generate behaviour-cloning data (GreedyBot vs GreedyBot, every decision recorded) to disk.

    python -m battle_bot.collect_bc --games 10000 --workers 8 --out data/bc/gen3ou
    python -m battle_bot.collect_bc --games 10000 --workers 8 --random-rules-share 1.0 --out data/bc/random

Writes ``shard-XXXXX.npz`` files (``--shard-games`` games each) plus ``meta.json``; see battle_bot/data.py for
the format. Resumable: shards that already exist are skipped, so re-running the same command continues.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

from engine import Dex, Rules

from battle_bot import rulesets
from battle_bot.data import save_shard
from battle_bot.features import OBS_DIM, ActionIndexer
from battle_bot.rollout import collect_teacher_transitions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect GreedyBot teacher games for behaviour cloning")
    p.add_argument("--games", type=int, default=10_000, help="total games (both sides are recorded)")
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1), help="worker processes")
    p.add_argument("--out", type=str, default="data/bc/gen3ou")
    p.add_argument("--preset", type=str, default="gen3_ou")
    p.add_argument("--shard-games", type=int, default=250, help="games per shard file")
    p.add_argument("--maxdamage-share", type=float, default=0.0,
                   help="share of games with a MaxDamageBot on one side (only the Greedy side is recorded)")
    p.add_argument("--random-rules-share", type=float, default=0.0,
                   help="share of games played under a freshly sampled rule set (Rules.sample) instead of --preset; "
                        "1.0 = all random, 0.3 = 70%% preset / 30%% random")
    p.add_argument("--bag-item-kinds", type=int, default=None,
                   help="ActionIndexer max_bag_item_kinds; must match the net you will train (default: none)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def game_rules(preset: str, random_share: float, bag: int | None, seed: int, game: int) -> Rules:
    """The rules of one game: the preset, or (with probability ``random_share``) a sampled rule set.

    Sampled rule sets have bag items switched off unless the action layout has bag-item slots (``bag``):
    otherwise the teacher's item decisions could not be recorded and the data would be biased.
    """
    return rulesets.game_rules(preset, random_share, seed * 1_000_003 + game, bag)


def _work(job: tuple) -> tuple[int, int, int]:
    """Play one shard's games in a worker process and save it; returns (shard, games, decisions)."""
    shard, first_game, n_games, out, preset, share, bag, seed, random_share = job
    dex = Dex.load(Rules(preset=preset).gen, Rules(preset=preset).chart)
    indexer = ActionIndexer(dex, max_bag_item_kinds=bag)    # the layout does not depend on the pool
    transitions, game_ids = [], []
    for g in range(first_game, first_game + n_games):
        rules = game_rules(preset, random_share, bag, seed, g)
        got = collect_teacher_transitions(dex, 1, indexer, rules_sampler=lambda: rules,
                                          seed=seed * 1_000_003 + g, maxdamage_share=share)
        transitions += got
        game_ids += [g] * len(got)
    n = save_shard(Path(out) / f"shard-{shard:05d}.npz", transitions, game_ids)
    return shard, n_games, n


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rules = Rules(preset=args.preset)
    indexer = ActionIndexer(Dex.load(rules.gen, rules.chart), max_bag_item_kinds=args.bag_item_kinds)
    meta = {"preset": args.preset, "obs_dim": OBS_DIM, "rules_dim": Rules.vector_size(),
            "n_actions": indexer.n_actions, "bag_item_kinds": args.bag_item_kinds, "games": args.games,
            "shard_games": args.shard_games, "maxdamage_share": args.maxdamage_share, "seed": args.seed,
            "random_rules_share": args.random_rules_share,
            "teacher": "GreedyBot"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    jobs = []
    for shard, first in enumerate(range(0, args.games, args.shard_games)):
        if (out / f"shard-{shard:05d}.npz").exists():
            continue                                       # resume: already done
        jobs.append((shard, first, min(args.shard_games, args.games - first), str(out), args.preset,
                     args.maxdamage_share, args.bag_item_kinds, args.seed, args.random_rules_share))
    total_games = sum(j[2] for j in jobs)
    print(f"{len(jobs)} shards / {total_games} games to play with {args.workers} workers -> {out}", flush=True)
    t0, games, decisions = time.time(), 0, 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        for shard, g, n in pool.imap_unordered(_work, jobs):
            games, decisions = games + g, decisions + n
            rate = games / max(1e-9, time.time() - t0)
            eta = (total_games - games) / max(rate, 1e-9)
            print(f"shard {shard:5d}: {games}/{total_games} games, {decisions} decisions, "
                  f"{rate:.2f} games/s, ETA {eta / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
