"""Paired comparison of two search evaluations played on the same games (same seeds, teams and sides).

    python -m battle_bot.paired runs/main/results/gate_best.json runs/main/results/gate_hp.json

Two ``search_eval --json`` results with the same ``--seed`` and ``--games`` replay the same team pairs, battle seeds
and sides; only the search's choices differ. Comparing them game by game removes most of the team-matchup luck, so the
difference between two judges is measured far more precisely than by subtracting two independent win rates.
Each game scores 1 (win), 0.5 (tie) or 0 (loss) for the search side.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def game_scores(result: dict[str, Any]) -> dict[tuple[int, int], float]:
    """(seed, side) -> score of every game recorded in a ``search_eval`` result."""
    return {(int(g["seed"]), int(g["side"])): float(g["score"]) for g in result.get("per_game") or []}


def verdict(diff: float, ci95: float) -> str:
    if diff - ci95 > 0:
        return "better"
    if diff + ci95 < 0:
        return "worse"
    return "no clear difference"


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any] | None:
    """A minus B on the games both played; None when they share no recorded game."""
    sa, sb = game_scores(a), game_scores(b)
    keys = sorted(set(sa) & set(sb))
    if not keys:
        return None
    d = [sa[k] - sb[k] for k in keys]
    n = len(d)
    mean = sum(d) / n
    # the two sides of one seed share its teams, so the seed (not the game) is the independent unit
    by_seed: dict[int, list[float]] = {}
    for k, x in zip(keys, d):
        by_seed.setdefault(k[0], []).append(x)
    u = [sum(v) / len(v) for v in by_seed.values()]
    m, ns = sum(u) / len(u), len(u)
    var = sum((x - m) ** 2 for x in u) / (ns - 1) if ns > 1 else 0.0
    ci = 1.96 * math.sqrt(var / ns)
    pa = sum(sa[k] for k in keys) / n
    pb = sum(sb[k] for k in keys) / n
    unpaired = 1.96 * math.sqrt((pa * (1 - pa) + pb * (1 - pb)) / n)
    return {"games": n, "a_score": pa, "b_score": pb, "diff": mean, "ci95": ci, "unpaired_ci95": unpaired,
            "a_better_games": sum(1 for x in d if x > 0), "b_better_games": sum(1 for x in d if x < 0),
            "verdict": verdict(mean, ci)}


def describe(cmp: dict[str, Any] | None, a_name: str = "A", b_name: str = "B") -> str:
    if cmp is None:
        return f"{a_name} vs {b_name}: no shared games (run both with the same --seed and --games)"
    return (f"{a_name} - {b_name}: {cmp['diff']:+.1%} +- {cmp['ci95']:.1%} over {cmp['games']} paired games "
            f"({cmp['a_score']:.1%} vs {cmp['b_score']:.1%}; unpaired interval would be +- {cmp['unpaired_ci95']:.1%}; "
            f"{a_name} did better in {cmp['a_better_games']} games, {b_name} in {cmp['b_better_games']}) -> "
            f"{a_name} is {cmp['verdict'] if cmp['verdict'] != 'no clear difference' else 'not clearly different'}")

def _load(arg: str) -> dict[str, Any]:
    """One search_eval result, or several comma-separated ones (blocks of the same arm on different seeds) merged."""
    per_game: list = []
    for f in arg.split(","):
        per_game += json.loads(Path(f).read_text()).get("per_game") or []
    return {"per_game": per_game}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Paired comparison of two search_eval results played on the same games")
    p.add_argument("a", help="search_eval --json result A (or several, comma-separated, merged)")
    p.add_argument("b", help="search_eval --json result B (same --seed and --games blocks)")
    p.add_argument("--a-name", default="", help="label for A (default: its first file name)")
    p.add_argument("--b-name", default="", help="label for B")
    args = p.parse_args(argv)
    a, b = _load(args.a), _load(args.b)
    print(describe(compare(a, b), args.a_name or Path(args.a.split(",")[0]).stem,
                   args.b_name or Path(args.b.split(",")[0]).stem))

if __name__ == "__main__": 
    main()