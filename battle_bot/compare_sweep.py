"""Paired table of several search_eval results against one baseline (for sweeps over a search setting).

    python -m battle_bot.compare_sweep --dir runs/phase1_quick/results --baseline gate_hp

``paired.py`` compares two results; this lines up many of them. Every arm must have been run with the same ``--seed``
and ``--games`` as the baseline, so the comparison is game by game and the team-matchup luck cancels (see paired.py).
Arms are sorted by their paired difference from the baseline, best first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .paired import compare


def load(directory: Path, names: list[str] | None) -> dict[str, dict[str, Any]]:
    """Name -> search_eval result, for every result in ``directory`` that recorded its games."""
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(directory.glob("*.json")):
        if names is not None and p.stem not in names:
            continue
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if r.get("per_game"):
            out[p.stem] = r
    return out


def rows(results: dict[str, dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    """One row per arm: its own win rate, and its paired difference from the baseline."""
    base = results[baseline]
    out = []
    for name, r in results.items():
        cmp = compare(r, base) if name != baseline else None
        cfg = r.get("config") or {}
        out.append({
            "name": name,
            "win_rate": r.get("win_rate", 0.0),
            "games": r.get("games", 0),
            "judge": "learned" if r.get("value") else "HP rule",
            "min_z": cfg.get("min_z", 0.0),
            "min_gap": cfg.get("min_gap", 0.0),
            "rollouts": cfg.get("rollouts", 0),
            "candidates": cfg.get("candidates", 0),
            "depth": cfg.get("depth", 0),
            "skip_gap": cfg.get("skip_gap", 0.0),
            "max_turn": cfg.get("max_turn", 0),
            "diff": None if cmp is None else cmp["diff"],
            "ci95": None if cmp is None else cmp["ci95"],
            "paired_games": None if cmp is None else cmp["games"],
            "verdict": None if cmp is None else cmp["verdict"],
        })
    out.sort(key=lambda r: (r["diff"] is None, -(r["diff"] or 0.0)))
    return out


def describe(table: list[dict[str, Any]], baseline: str) -> str:
    w = max([19] + [len(r["name"]) for r in table])
    head = (f"{'arm':<{w}} {'judge':<8} {'cand':>4} {'gap':>5} {'z':>4} {'roll':>5} {'depth':>6} {'skip':>5} {'cap':>5} "
            f"{'win rate':>9} {'vs ' + baseline:>20}  verdict")
    lines = [head, "-" * len(head)]
    for r in table:
        vs = "baseline" if r["diff"] is None else f"{r['diff']:+.1%} +- {r['ci95']:.1%}"
        cand = "all" if r["candidates"] == 0 else str(r["candidates"])
        lines.append(f"{r['name']:<{w}} {r['judge']:<8} {cand:>4} {r['min_gap']:>5.2f} {r['min_z']:>4.1f} "
                     f"{r['rollouts']:>5} {r['depth']:>6} {r['skip_gap']:>5.0f} {r['max_turn']:>5} "
                     f"{r['win_rate']:>8.1%} {vs:>20}  {r['verdict'] or ''}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Paired table of several search_eval results against one baseline")
    p.add_argument("--dir", default="runs/phase1_quick/results", help="directory of search_eval --json results")
    p.add_argument("--baseline", default="gate_hp", help="result every arm is compared against (file stem)")
    p.add_argument("--only", default="", help="comma-separated file stems to include (default: all with games recorded)")
    a = p.parse_args(argv)
    directory = Path(a.dir)
    names = [s.strip() for s in a.only.split(",") if s.strip()] or None
    if names is not None and a.baseline not in names:
        names.append(a.baseline)
    results = load(directory, names)
    if a.baseline not in results:
        raise SystemExit(f"baseline {a.baseline!r} not found in {directory} "
                         f"(have: {', '.join(sorted(results)) or 'none'})")
    print(describe(rows(results, a.baseline), a.baseline))


if __name__ == "__main__":
    main()
