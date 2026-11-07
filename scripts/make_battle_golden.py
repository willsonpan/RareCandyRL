"""Record seeded engine battles (Greedy vs MaxDamage, half of them under sampled rules) so tests can prove that engine
changes leave every default behaviour byte-identical.

    python scripts/make_battle_golden.py                # writes tests/fixtures/battle_golden.json

For each seed it stores the winner, the turn count, the step count and every Pokemon's remaining HP at the end.
``tests/test_battle_golden.py`` replays the same seeds and compares. Run it only on the reference tree (the engine
whose behaviour must be kept, e.g. tag ``phase1-base``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from battle_bot.h2h import MAX_STEPS, make_bot, new_game      # noqa: E402

SEEDS = 80
SHARE = 0.5
PRESET = "gen3_ou"
BOTS = ("greedy", "maxdamage")


def play(seed: int, bots=BOTS, preset: str = PRESET, share: float = SHARE) -> dict:
    """One seeded game; the record every field of which must stay identical across behaviour-preserving changes."""
    battle, rules, dex = new_game(preset, share, seed)
    policies = [make_bot(bots[s], dex, rules, 2 * seed + s) for s in (0, 1)]
    step = 0
    while not battle.ended and step < MAX_STEPS:
        choices = {}
        for s in (0, 1):
            action = policies[s](battle, s, step)
            if action is not None:
                choices[s] = action
        battle.step(choices)
        step += 1
    return {"winner": getattr(battle, "winner", None), "ended": bool(battle.ended), "turn": battle.turn, "steps": step,
            "hp": [[p.hp for p in battle.sides[s].team] for s in (0, 1)]}


def build(seeds: int = SEEDS) -> dict:
    return {"bots": list(BOTS), "preset": PRESET, "share": SHARE, "games": {str(s): play(s) for s in range(seeds)}}


def main() -> None:
    # The golden pins engine behaviour, so it keeps the legacy team draw (no learnset filter); see engine/team.py.
    os.environ["RARECANDY_SHOWDOWN_LEARNSETS"] = "0"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join("tests", "fixtures", "battle_golden.json"))
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data = build(args.seeds)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, separators=(",", ":"))
    print(f"wrote {args.out}: {len(data['games'])} games")


if __name__ == "__main__":
    main()
