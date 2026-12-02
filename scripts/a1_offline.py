#!/usr/bin/env python3
"""A1, offline (README section 16): does Greedy's long-term mode (greedy_lt) choose the long-term moves in the
right positions, without changing the rest?

Decision level: play Greedy-vs-Greedy games (fixed rules and v2 random rules). At every decision, score the same
public state with plain Greedy and with greedy_lt (same tie-break seed), and count, for each long-term move, how often
it was legal, how often plain Greedy picked it and how often greedy_lt did. Both policies see only observe(battle, side).

    python scripts/a1_offline.py --games 300 --json runs/recheck/a1_decisions.json

Game level (win rates) is a separate, ordinary head-to-head: battle_bot.h2h with greedy_lt against greedy, maxdamage and
random (see archive/cleanup_2026-11-29/pace/a1_offline.slurm and scripts/recheck.py). Pre-registered criteria, read off those numbers:
    1. greedy_lt does not lose to maxdamage by more than 2 points against plain Greedy's score;
    2. greedy_lt scores at least 95% against random;
    3. the long-term moves are picked in their own positions (Spikes when the foe has living bench, not at max layers),
       and the decisions where greedy_lt differs from Greedy are mostly those positions.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from battle_bot.h2h import new_game  # noqa: E402
from engine import observe  # noqa: E402
from heuristics.score import pick  # noqa: E402

LONG_TERM = ["spikes", "rapidspin", "substitute", "curse", "bellydrum", "leechseed", "explosion", "selfdestruct",
             "protect", "recover", "roar", "whirlwind", "encore", "toxic", "thunderwave"]


def run(games: int, seed: int, max_steps: int = 1000) -> dict:
    legal, greedy_pick, lt_pick = Counter(), Counter(), Counter()
    decisions = differ = 0
    per_setting = {}
    for g in range(games):
        v2 = g % 2 == 1                                   # alternate fixed rules and v2 random rules
        share = 1.0 if v2 else 0.0
        battle, rules, dex = new_game("gen3_ou", share, seed + g, v2=v2)
        tiebreak = random.Random(seed + g)
        steps = 0
        while not battle.ended and steps < max_steps:
            choices = {}
            for side in (0, 1):
                req = battle.request(side)
                if req.kind in ("wait", "end") or not req.actions:
                    continue
                obs = observe(battle, side)
                s = tiebreak.randrange(2 ** 31)
                a = pick(obs, req, dex, mode="greedy", rules=rules, rng=random.Random(s))
                b = pick(obs, req, dex, mode="greedy_lt", rules=rules, rng=random.Random(s))
                decisions += 1
                differ += a != b
                for act in req.actions:
                    if act.kind == "move" and act.move_id in LONG_TERM:
                        legal[act.move_id] += 1
                if a.kind == "move" and a.move_id in LONG_TERM:
                    greedy_pick[a.move_id] += 1
                if b.kind == "move" and b.move_id in LONG_TERM:
                    lt_pick[b.move_id] += 1
                choices[side] = a                         # the game itself is played by plain Greedy
            battle.step(choices)
            steps += 1
        key = "random_rules" if v2 else "fixed_rules"
        per_setting[key] = per_setting.get(key, 0) + 1
    return {
        "games": games, "games_by_setting": per_setting, "decisions": decisions, "differ": differ,
        "differ_rate": differ / max(1, decisions),
        "moves": {m: {"legal": legal[m], "greedy": greedy_pick[m], "greedy_lt": lt_pick[m]}
                  for m in LONG_TERM if legal[m] or greedy_pick[m] or lt_pick[m]},
    }


def summary(result: dict) -> list[str]:
    out = [f"{result['decisions']} decisions over {result['games']} games; greedy_lt differs on "
           f"{result['differ']} ({100 * result['differ_rate']:.2f}%)"]
    for m, row in sorted(result["moves"].items(), key=lambda kv: -kv[1]["legal"]):
        out.append(f"  {m:12s} legal {row['legal']:7d}   greedy picks {row['greedy']:6d}   "
                   f"greedy_lt picks {row['greedy_lt']:6d}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=9_300_000)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    result = run(a.games, a.seed)
    print("\n".join(summary(result)))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
