"""Join the L7 decision logs with a run's results: one training row per decision, labelled with the game's outcome.

The AdaptiveBot (battle_bot/adaptive.py) writes, for every decision, the encoded state, the legal-move mask, what it
played, what Greedy would have played, its search value and its belief over opponent types, together with the game's
(k, pair, swap). The shard runner writes, for every finished game, who won. This script pairs the two:

    python scripts/l7_join.py --decisions DIR --results RESULTS.jsonl [--results ...] --out joined.npz

Each decision is labelled with the outcome from the point of view of the side that made it (1 win, 0.5 tie, 0 loss), so the
rows are ready for a value head (state -> outcome) or for a policy target (state -> chosen action, weighted by the outcome).

Pairing is by (k, pair, swap), not by room id: room ids repeat across server processes. A game that was played twice (a
resumed shard) is kept once: the decision group whose last turn is closest to the result's turn count.

The ``--decisions`` directory holds the ``decisions.<pid>.rec`` shards (battle_bot/rowlog.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from battle_bot import rowlog                                   # noqa: E402
from battle_bot.adaptive import DECISION_LOG                    # noqa: E402

KEY = ("k", "pair", "swap")


def game_key(ctx: dict):
    """(k, pair, swap) of a decision's game, or None when the host gave no assignment."""
    if not ctx or any(name not in ctx for name in KEY):
        return None
    return (str(ctx["k"]), int(ctx["pair"]), int(ctx["swap"]))


def load_results(paths) -> dict:
    """{(k, pair, swap): result row} over every results file (a later file overrides an earlier one)."""
    out = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = game_key(row.get("assignment") or {})
                if key is not None:
                    out[key] = row
    return out


def outcome(result: dict, side: int) -> float:
    """1 / 0.5 / 0 for the seat ``side`` (0 = p1, 1 = p2) of the game in ``result``."""
    winner = result.get("winner")
    if winner is None:
        return 0.5
    return 1.0 if winner == result.get("p1" if side == 0 else "p2") else 0.0


def join(rows: list[dict], results: dict) -> tuple[list[dict], dict]:
    """Decision rows (each gets ``outcome``) and counts. Rows without a result, and surplus duplicates, are dropped."""
    games = defaultdict(lambda: defaultdict(list))                # key -> game id -> rows
    stats = {"decisions": len(rows), "no_context": 0, "no_result": 0, "duplicate_games": 0, "joined": 0}
    for row in rows:
        key = game_key(row.get("ctx") or {})
        if key is None:
            stats["no_context"] += 1
        elif key not in results:
            stats["no_result"] += 1
        else:
            games[key][row["game"]].append(row)
    out = []
    for key, by_game in games.items():
        result = results[key]
        want = int(result.get("turns") or 0)
        best = min(by_game.values(), key=lambda g: abs(max(r["turn"] for r in g) - want))
        stats["duplicate_games"] += len(by_game) - 1
        for r in best:
            out.append({**r, "outcome": outcome(result, r["side"])})
    stats["joined"], stats["games"] = len(out), len(games)
    return out, stats


def arrays(rows: list[dict]) -> dict:
    """Stack joined rows into numpy arrays (slot -1 where a decision had no slot, e.g. a bag item)."""
    if not rows:
        return {}
    slot = lambda x: -1 if x is None else int(x)                # noqa: E731
    n_types = max(len(r["w"]) for r in rows)
    w = np.zeros((len(rows), n_types), dtype=np.float32)
    for i, r in enumerate(rows):
        w[i, :len(r["w"])] = r["w"]
    return {
        "num": np.stack([r["num"] for r in rows]), "ids": np.stack([r["ids"] for r in rows]),
        "glob": np.stack([r["glob"] for r in rows]), "mask": np.stack([r["mask"] for r in rows]),
        "chosen": np.array([slot(r["chosen"]) for r in rows], dtype=np.int16),
        "default": np.array([slot(r["default"]) for r in rows], dtype=np.int16),
        "value": np.array([np.nan if r["value"] is None else r["value"] for r in rows], dtype=np.float32),
        "searched": np.array([r["searched"] for r in rows], dtype=bool),
        "use_v": np.array([r["use_v"] for r in rows], dtype=bool),
        "outcome": np.array([r["outcome"] for r in rows], dtype=np.float32),
        "turn": np.array([r["turn"] for r in rows], dtype=np.int16),
        "side": np.array([r["side"] for r in rows], dtype=np.int8),
        "pair": np.array([int(r["ctx"]["pair"]) for r in rows], dtype=np.int32),
        "swap": np.array([int(r["ctx"]["swap"]) for r in rows], dtype=np.int8),
        "k": np.array([str(r["ctx"]["k"]) for r in rows]),
        "belief": w,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", required=True, help="directory with the decisions.*.rec shards")
    ap.add_argument("--results", required=True, nargs="+", help="results jsonl file(s) of the same run")
    ap.add_argument("--out", required=True, help="output .npz (a .json with the counts is written beside it)")
    a = ap.parse_args(argv)
    rows = list(rowlog.read_dir(a.decisions, DECISION_LOG))
    joined, stats = join(rows, load_results(a.results))
    data = arrays(joined)
    if data:
        np.savez_compressed(a.out, **data)
        stats["wins"] = float(data["outcome"].mean())
        stats["searched"] = float(data["searched"].mean())
        stats["chosen_differs_from_default"] = float(np.mean(data["chosen"] != data["default"]))
    Path(a.out).with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0 if data else 1


if __name__ == "__main__":
    raise SystemExit(main())
