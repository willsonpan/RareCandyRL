"""Heuristic vs Model analyzer on fresh Greedy games: how often the top predicted item is the hidden item, and how
many hidden moves the top predictions find, graded against the opponent's true sets at the same positions.

    python scripts/eval_analyzers.py --games 300 --json runs/5_inference/analyzers.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battle_bot.h2h import new_game  # noqa: E402
from battle_bot.search import base_action  # noqa: E402
from engine import observe  # noqa: E402
from heuristics.analysis import HeuristicAnalyzer, ModelAnalyzer  # noqa: E402


def grade(out: dict, battle, me: int, acc: dict) -> None:
    """Add one analysis's hits to ``acc``: the top item (hidden items only) and the hidden moves its top guesses find."""
    truth = {p.position: p for p in battle.sides[1 - me].team}
    for e in out.get("team") or []:
        if not e.get("revealed") or e.get("fainted"):
            continue
        p = truth.get(e.get("position"))
        if p is None:
            continue
        item = e.get("item") or {}
        if battle.rules["held_items"] and p.set.item and not item.get("known") \
                and not (p.revealed_item or p.item_consumed):
            cands = item.get("candidates") or []
            acc["items"] += 1
            acc["item_hits"] += int(bool(cands) and cands[0]["id"] == p.set.item)
        moves = e.get("moves") or []
        known = {m["id"] for m in moves if m.get("known")}
        hidden = {m for m in p.set.moves if m not in known}
        if hidden:
            guesses = sorted((m for m in moves if not m.get("known")), key=lambda m: -m["prob"])[:len(hidden)]
            acc["moves"] += len(hidden)
            acc["move_hits"] += len({m["id"] for m in guesses} & hidden)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7_699_000)
    ap.add_argument("--random-rules-share", type=float, default=0.5)
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--every", type=int, default=4, help="grade the positions of every N-th step")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    analyzers = {"heuristic": HeuristicAnalyzer()}
    if ModelAnalyzer.available:
        analyzers["model"] = ModelAnalyzer()
    else:
        print("Model analyzer unavailable (PyTorch or checkpoints/infer_v1.pt missing): heuristic only")
    acc = {n: {"items": 0, "item_hits": 0, "moves": 0, "move_hits": 0, "positions": 0, "fallbacks": 0}
           for n in analyzers}
    t0 = time.time()
    for g in range(a.games):
        b, _, _ = new_game(a.preset, a.random_rules_share, a.seed + g)
        rng = random.Random(a.seed + g)
        step = 0
        while not b.ended and step < 300:
            if step % a.every == a.every - 1:
                for me in (0, 1):
                    obs = observe(b, me)
                    for name, an in analyzers.items():
                        out = an.analyze(obs, b.dex, b.rules)
                        acc[name]["positions"] += 1
                        acc[name]["fallbacks"] += int(any("heuristic beliefs" in s for s in out.get("advice") or []))
                        grade(out, b, me, acc[name])
            b.step({x: act for x in (0, 1) if (act := base_action(b, x, "greedy", rng)) is not None})
            step += 1
        if (g + 1) % 50 == 0:
            print(f"{g + 1}/{a.games} games, {time.time() - t0:.0f}s", flush=True)
    print(f"{a.games} games (random-rules share {a.random_rules_share}); positions every {a.every} steps, both sides")
    print(f"{'analyzer':10} {'hidden item: top guess right':>30} {'hidden moves found':>24} {'fallbacks':>10}")
    for n, r in acc.items():
        item, mv = r["item_hits"] / max(1, r["items"]), r["move_hits"] / max(1, r["moves"])
        print(f"{n:10} {100 * item:22.1f}% of {r['items']:<6} {100 * mv:15.1f}% of {r['moves']:<6} {r['fallbacks']:>10}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"args": vars(a), "results": acc}, indent=1))


if __name__ == "__main__":
    main()