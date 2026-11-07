"""Measure the opponent analyzer against the real hidden sets: baseline for model C.

The analyzer only ever reads ``observe(battle, side)``. This script grades its
beliefs afterwards against the opponent's actual team, which is exactly how the
learned belief tracker will be scored, so the numbers are comparable.

Reported per number of moves the opponent has already shown (0-4), because that
is the axis a learned tracker has to beat: with four moves seen everything is
known, and the interesting case is 0-2.

    move recall     of the opponent's real moves, how many the analyzer lists
                    (known moves count, they are free)
    move precision  of the moves the analyzer predicts, how many are real
    ability top-1   the most likely ability is the real one, counted only where
                    there was something to guess (2+ legal abilities, not yet seen)
    item top-1      the most likely item is the real one, counted only where the
                    item has not been revealed

Usage (from the RareCandyRL folder):

    python scripts/eval_analysis.py                     # 150 games, gen3_ou
    python scripts/eval_analysis.py -n 200 --random-rules
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import Battle, Rules, observe  # noqa: E402
from engine.team import TeamValidationError  # noqa: E402
from eval_bots import MAX_TURNS, _dex  # noqa: E402
from heuristics.analysis import analyze  # noqa: E402
from web.bots import BOTS  # noqa: E402


class Tally:
    def __init__(self):
        self.move_hit = defaultdict(float)
        self.move_real = defaultdict(float)
        self.move_pred = defaultdict(float)
        self.move_pred_hit = defaultdict(float)
        self.ability_ok = defaultdict(int)
        self.ability_n = defaultdict(int)
        self.item_ok = defaultdict(int)
        self.item_n = defaultdict(int)
        self.samples = defaultdict(int)

    def add(self, entry: dict, real, dex, rules) -> None:
        seen = sum(1 for m in entry["moves"] if m["known"])
        bucket = min(4, seen)
        self.samples[bucket] += 1
        real_moves = set(real.moves)
        listed = {m["id"] for m in entry["moves"]}
        predicted = {m["id"] for m in entry["moves"] if not m["known"]}
        self.move_hit[bucket] += len(real_moves & listed)
        self.move_real[bucket] += len(real_moves)
        self.move_pred[bucket] += len(predicted)
        self.move_pred_hit[bucket] += len(predicted & real_moves)
        # Only score real guesses: a revealed ability, or a species with one
        # legal ability, is not a prediction.
        ab = entry["ability"]
        if rules["abilities"] and not ab["known"] and len(ab["candidates"]) > 1:
            self.ability_n[bucket] += 1
            self.ability_ok[bucket] += int(ab["candidates"][0]["id"] == real.ability)
        it = entry["item"]
        if rules["held_items"] and real.item and not it["known"] and it["candidates"]:
            self.item_n[bucket] += 1
            self.item_ok[bucket] += int(it["candidates"][0]["id"] == real.item)

    def report(self) -> list[dict]:
        rows = []
        for b in sorted(self.samples):
            rows.append({
                "movesSeen": b, "samples": self.samples[b],
                "moveRecall": self.move_hit[b] / self.move_real[b] if self.move_real[b] else 0.0,
                "movePrecision": self.move_pred_hit[b] / self.move_pred[b] if self.move_pred[b] else 0.0,
                "abilityTop1": self.ability_ok[b] / self.ability_n[b] if self.ability_n[b] else None,
                "itemTop1": self.item_ok[b] / self.item_n[b] if self.item_n[b] else None,
            })
        return rows


def run(n: int, bot_id: str, preset: str, random_rules: bool, seed: int, sample_every: int) -> dict:
    tally = Tally()
    g = attempts = 0
    t0 = time.time()
    while g < n and attempts < n * 8:
        attempts += 1
        gs = seed * 100_000 + attempts
        rules = Rules.sample(random.Random(gs)) if random_rules else Rules(preset=preset)
        try:
            dex = _dex(rules)
            bots = [BOTS[bot_id](seed=gs), BOTS[bot_id](seed=gs + 1)]
            teams = [bots[0].team(dex, rules), bots[1].team(dex, rules)]
            b = Battle(dex, teams[0], teams[1], seed=gs, rules=rules)
            b.start()
        except (TeamValidationError, ValueError, KeyError):
            continue
        g += 1
        by_species = {p.species: p for p in teams[1]}
        steps = 0
        while not b.ended and steps < MAX_TURNS:
            if steps % sample_every == 0:
                out = analyze(observe(b, 0), dex, rules)
                for entry in out["team"]:
                    if entry.get("revealed") and entry.get("species") in by_species:
                        tally.add(entry, by_species[entry["species"]], dex, rules)
            choices = {}
            for side in (0, 1):
                req = b.request(side)
                if req.kind not in ("wait", "end"):
                    choices[side] = bots[side].choose(observe(b, side), req)
            b.step(choices)
            steps += 1
    return {"games": g, "seconds": round(time.time() - t0, 1), "rows": tally.report()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--games", type=int, default=150)
    ap.add_argument("--bot", default="greedy", choices=[k for k, v in BOTS.items() if getattr(v, "available", True)])
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--random-rules", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=3, help="sample the analyzer every N decision steps")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    label = "random rules / game" if args.random_rules else Rules(preset=args.preset).summary()
    print(f"{label}  |  {args.games} games of {args.bot} vs {args.bot}, seed {args.seed}\n")
    out = run(args.games, args.bot, args.preset, args.random_rules, args.seed, max(1, args.every))
    print(f"{'moves seen':>11}{'samples':>9}{'move recall':>13}{'move prec.':>12}{'ability top1':>14}{'item top1':>11}")
    for r in out["rows"]:
        ab = "-" if r["abilityTop1"] is None else f"{100 * r['abilityTop1']:.1f}%"
        it = "-" if r["itemTop1"] is None else f"{100 * r['itemTop1']:.1f}%"
        print(f"{r['movesSeen']:>11}{r['samples']:>9}{100 * r['moveRecall']:>12.1f}%{100 * r['movePrecision']:>11.1f}%{ab:>14}{it:>11}")
    print(f"\n{out['games']} games in {out['seconds']}s")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
