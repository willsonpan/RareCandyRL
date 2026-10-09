"""How noisy are the search's labels? The ceiling on what any network can learn from them.

    python -m battle_bot.label_noise --search-preset sharp --games 48 --repeats 4

Distilling the search into a network (collect_search -> train_bc) only works if the search's choice at a position is a
property of the position, not of the rollout seeds. This searches every decision of real games ``--repeats`` times
with different seeds and reports:

  * self-agreement   - how often two searches of the same position pick the same move;
  * leaves Greedy    - how often one search picks something other than Greedy's move (the share of labels that
                       could teach anything beyond Greedy);
  * deviation repeat - when one search leaves Greedy, how often another picks the same move;
  * learnable ceiling - leave one out: predict each search's choice from the most common choice of the others (ties go
                       to Greedy's move). That is about the best a network could do on single labels, next to the
                       accuracy of always predicting Greedy's move. If the two are close, the search's departures
                       from Greedy are mostly rollout luck and labels of this kind can not teach a network to beat Greedy.

Our side plays Greedy's move (``--play greedy``, the positions a Greedy-like network reaches, as in the DAgger labels)
or the first search's choice (``--play search``).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Any

from engine import Battle, observe
from heuristics.bots import GreedyBot

from .search import SearchConfig, add_search_arguments, base_action, config_from_args, search
from .search_eval import setup_game

KEYS = ("decisions", "pairs", "pair_agree", "labels", "leave_greedy", "dev_pairs", "dev_repeat", "loo_right",
        "greedy_right")


def _plurality(choices: list[Any], default: Any) -> Any:
    """The most common choice; ties go to the default (Greedy's move), then to the earliest."""
    counts = Counter(choices)
    top = max(counts.values())
    tied = [c for c in choices if counts[c] == top]
    return default if default in tied else tied[0]


def score_decision(c: dict[str, float], bests: list[Any], default: Any) -> None:
    """Add one decision's repeated searches (``bests``: each search's choice) to the counters."""
    k = len(bests)
    c["decisions"] += 1
    for i in range(k):
        c["labels"] += 1
        c["leave_greedy"] += bests[i] != default
        c["greedy_right"] += bests[i] == default
        others = bests[:i] + bests[i + 1:]
        c["loo_right"] += _plurality(others, default) == bests[i]
        for j in range(i + 1, k):
            c["pairs"] += 1
            c["pair_agree"] += bests[i] == bests[j]
            if bests[i] != default:                          # one left Greedy: does the other pick the same move?
                c["dev_pairs"] += 1
                c["dev_repeat"] += bests[j] == bests[i]
            if bests[j] != default:
                c["dev_pairs"] += 1
                c["dev_repeat"] += bests[i] == bests[j]


def play_game(spec: tuple) -> dict[str, float]:
    seed, search_side, cfg_values, preset, repeats, play, random_share = spec
    rules, dex, teams = setup_game(preset, random_share, seed)
    battle = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    battle.start()
    greedy = GreedyBot(seed=seed + 1)
    greedy.team(dex, rules)
    cfg = SearchConfig(**cfg_values)
    srng = random.Random(seed + 2)
    c = dict.fromkeys(KEYS, 0.0)
    while not battle.ended:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind in ("wait", "end"):
                continue
            if side != search_side:
                choices[side] = greedy.choose(observe(battle, side), req)
                continue
            results = [search(battle, side, cfg, seed=srng.randrange(2 ** 31)) for _ in range(repeats)]
            if results[0] is None:                           # no real choice, or past the turn cap
                choices[side] = base_action(battle, side, cfg.base_mode, srng)
                continue
            score_decision(c, [r.best for r in results], results[0].default)
            choices[side] = results[0].default if play == "greedy" else results[0].best
        battle.step(choices)
    return c


def run(games: int, cfg: SearchConfig, workers: int, seed: int, preset: str, repeats: int, play: str,
        random_share: float = 0.0) -> dict[str, float]:
    specs = [(seed + i // 2, i % 2, asdict(cfg), preset, repeats, play, random_share) for i in range(games)]
    total = dict.fromkeys(KEYS, 0.0)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn")) as ex:
        for k, c in enumerate(ex.map(play_game, specs, chunksize=1), 1):
            for key, v in c.items():
                total[key] += v
            if k % 12 == 0 or k == len(specs):
                print(f"{k}/{len(specs)} games, {int(total['decisions'])} decisions, {time.time() - t0:.0f}s", flush=True)
    total["games"], total["seconds"] = len(specs), time.time() - t0
    return total


def describe(t: dict[str, float], repeats: int) -> str:
    lab, pairs = max(1.0, t["labels"]), max(1.0, t["pairs"])
    return "\n".join([
        f"{int(t['games'])} games, {int(t['decisions'])} searched decisions x {repeats} searches",
        f"  self-agreement:    two searches of the same position pick the same move {t['pair_agree'] / pairs:.1%}",
        f"  leaves Greedy:     a search picks something other than Greedy's move {t['leave_greedy'] / lab:.1%}",
        f"  deviation repeat:  when one search leaves Greedy, another picks the same move "
        f"{t['dev_repeat'] / max(1.0, t['dev_pairs']):.1%}",
        f"  learnable ceiling: predicting a search from the others' most common choice is right "
        f"{t['loo_right'] / lab:.1%}; always predicting Greedy's move is right {t['greedy_right'] / lab:.1%}",
    ])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="How noisy are the search's labels?")
    p.add_argument("--games", type=int, default=48, help="games (even: each team pair is played from both sides)")
    p.add_argument("--repeats", type=int, default=4, help="searches of every decision, each with its own seeds")
    p.add_argument("--play", choices=["greedy", "search"], default="greedy",
                   help="our side plays Greedy's move (the positions of the DAgger labels) or the first search's")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() or 1))
    add_search_arguments(p)
    p.add_argument("--preset", default="gen3_ou")
    p.add_argument("--random-rules-share", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=8_000_000, help="not a training, evaluation or gate seed span")
    p.add_argument("--json", default=None, help="also write the counters to this file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    if a.repeats < 2:
        raise SystemExit("--repeats must be at least 2")
    cfg = config_from_args(a)
    print(f"{a.repeats} searches per decision ({cfg.rollouts} rollouts x {cfg.depth} steps, top {cfg.candidates}), "
          f"{a.games} games, our side plays {a.play}, {a.workers} workers", flush=True)
    t = run(a.games, cfg, a.workers, a.seed, a.preset, a.repeats, a.play, a.random_rules_share)
    print(describe(t, a.repeats))
    print(f"{t['seconds'] / 60:.1f} min")
    if a.json:
        import json
        from pathlib import Path
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({**t, "repeats": a.repeats, "play": a.play, "config": asdict(cfg)}, indent=2))


if __name__ == "__main__":
    main()
