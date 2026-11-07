"""N3: where do we lose? Groups the joined decision files (scripts/l7_join.py output) by game and reports our win rate
against game features: how often we left Greedy's default move, how long the game was, how often the V leaf scored
the decisions, and which opponent type the belief settled on. Every rate is a game-level proportion with a 95%
normal interval over games (games are the independent unit, as in scripts/paired_compare.py).

    python scripts/loss_mining.py runs/phase2/joined_p2data1_t*.npz [--json out.json]

A "departure" is a decision where our move differs from Greedy's default, counted only where the default is recorded
(default >= 0). scripts/l7_join.py's ``chosen_differs_from_default`` counts the unrecorded defaults (about 5% of
decisions) as departures, so its figure is slightly higher.

The deviation comparison is correlational: lost games are longer, and longer games have more decisions.

Nothing here changes play. It reads the logs only, so it can run any time.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

TYPES = ("greedy", "maxdamage", "human")
TURN_BUCKETS = ((0, 9), (10, 19), (20, 39), (40, 10_000))


def load(paths: list[str]) -> dict[str, np.ndarray]:
    """Concatenate the joined files. Each file has one row per decision; a game is (k, pair, swap)."""
    parts: dict[str, list] = defaultdict(list)
    for p in paths:
        z = np.load(p, allow_pickle=True)
        for key in ("k", "pair", "swap", "outcome", "turn", "searched", "use_v", "chosen", "default", "belief"):
            parts[key].append(z[key])
    return {key: np.concatenate(vs, axis=0) for key, vs in parts.items()}


def games(d: dict[str, np.ndarray]) -> list[dict]:
    """One record per game: outcome, length, the share of decisions that left Greedy's default, the V-leaf share,
    the belief at the end of the game, and the deviations per turn bucket."""
    gid = np.array([f"{k}|{int(p)}|{int(s)}" for k, p, s in zip(d["k"], d["pair"], d["swap"])])
    differs = (d["default"] >= 0) & (d["chosen"] != d["default"])
    out: dict[str, dict] = {}
    for g in np.unique(gid):
        idx = np.nonzero(gid == g)[0]
        turns = d["turn"][idx]
        belief = d["belief"][idx[int(np.argmax(turns))]]    # the belief at the game's last decision (by turn)
        rec = {
            "outcome": float(d["outcome"][idx[0]]),          # the game result: the same on every row
            "decisions": int(len(idx)),
            "departed": float(differs[idx].mean()),
            "v_share": float(d["use_v"][idx].mean()),
            "searched_share": float(d["searched"][idx].mean()),
            "last_turn": int(turns.max()),
            "opp_type": TYPES[int(np.argmax(belief))] if belief.shape[0] == len(TYPES) else "unknown",
            "dev_by_bucket": {},
        }
        for lo, hi in TURN_BUCKETS:
            m = (turns >= lo) & (turns <= hi)
            rec["dev_by_bucket"][f"{lo}-{hi if hi < 10_000 else ''}"] = int(differs[idx][m].sum())
        out[str(g)] = rec
    return list(out.values())


def proportion(xs: list[float]) -> tuple[float, float, int]:
    """Mean of 0/1 outcomes with a 95% normal interval (half-width), and the count."""
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    p = sum(xs) / n
    return p, 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n), n


def quartile_groups(values: list[float], games_: list[dict], key: str) -> list[tuple[str, list[dict]]]:
    """Split games into quartiles of ``key`` (ties kept together)."""
    qs = np.quantile(values, [0.25, 0.5, 0.75])
    edges = [-np.inf, *qs, np.inf]
    names = ["lowest quarter", "second quarter", "third quarter", "highest quarter"]
    groups = []
    for i, name in enumerate(names):
        lo, hi = edges[i], edges[i + 1]
        sel = [g for g in games_ if lo < g[key] <= hi or (i == 0 and g[key] <= hi)]
        groups.append((f"{name} ({lo:.3f} to {hi:.3f})" if np.isfinite(lo) else f"{name} (up to {hi:.3f})", sel))
    return groups


def report(gs: list[dict]) -> dict:
    result: dict = {}
    wins = [g["outcome"] for g in gs]
    p, ci, n = proportion(wins)
    result["overall"] = {"games": n, "win_rate": p, "ci95": ci}

    def row(name: str, sel: list[dict]) -> dict:
        p_, ci_, n_ = proportion([g["outcome"] for g in sel])
        return {"group": name, "games": n_, "win_rate": p_, "ci95": ci_}

    result["by_departure"] = [row(name, sel) for name, sel in
                              quartile_groups([g["departed"] for g in gs], gs, "departed")]
    result["by_length"] = [row(name, sel) for name, sel in
                           quartile_groups([g["decisions"] for g in gs], gs, "decisions")]
    result["by_v_share"] = [row("no decision used the V leaf", [g for g in gs if g["v_share"] == 0]),
                            row("some decision used the V leaf", [g for g in gs if g["v_share"] > 0])]
    result["by_opponent_type"] = [row(t, [g for g in gs if g["opp_type"] == t]) for t in (*TYPES, "unknown")
                                  if any(g["opp_type"] == t for g in gs)]

    # Deviations from Greedy's default, by turn bucket: deviations per game in won vs lost games.
    buckets = {}
    for lo, hi in TURN_BUCKETS:
        key = f"{lo}-{hi if hi < 10_000 else ''}"
        won = [g["dev_by_bucket"][key] for g in gs if g["outcome"] == 1.0]
        lost = [g["dev_by_bucket"][key] for g in gs if g["outcome"] == 0.0]
        buckets[key] = {
            "deviations_per_game_won": float(np.mean(won)) if won else float("nan"),
            "deviations_per_game_lost": float(np.mean(lost)) if lost else float("nan"),
            "games_won": len(won), "games_lost": len(lost),
        }
    result["deviations_by_turn_bucket"] = buckets
    return result


def print_report(r: dict) -> None:
    o = r["overall"]
    print(f"games {o['games']}: our win rate {100 * o['win_rate']:.1f}% ± {100 * o['ci95']:.1f}")
    for title, key in (("left Greedy's default (share of decisions)", "by_departure"),
                       ("game length (decisions)", "by_length"),
                       ("V-leaf share (share of decisions)", "by_v_share"),
                       ("opponent type of the final belief", "by_opponent_type")):
        print(f"\n{title}:")
        for row in r[key]:
            print(f"  {row['group']:<48} {row['games']:>5} games   {100 * row['win_rate']:5.1f}% "
                  f"± {100 * row['ci95']:4.1f}")
    print("\ndeviations from Greedy's default per game, by turn bucket (won vs lost):")
    for key, b in r["deviations_by_turn_bucket"].items():
        print(f"  turns {key:<8} won {b['deviations_per_game_won']:5.2f} ({b['games_won']} games)   "
              f"lost {b['deviations_per_game_lost']:5.2f} ({b['games_lost']} games)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="joined decision files (.npz)")
    ap.add_argument("--json", default=None, help="also write the report as JSON")
    a = ap.parse_args()
    for f in a.files:
        if not Path(f).exists():
            raise SystemExit(f"missing {f}")
    d = load(a.files)
    gs = games(d)
    r = report(gs)
    print_report(r)
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
