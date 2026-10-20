"""Phase A signal check: how often does an opponent's move match Greedy's and MaxDamage's choice in the same state?

Plays engine games (fixed rules, the RuleSweep block) between our side (Greedy, fast) and an opponent bot, and at every
decision of the opponent's side records whether its actual move equals Greedy's choice and MaxDamage's choice in that
exact state. Per game it reports the two agreement rates. If the opponent types separate on these rates, a per-game
classifier can choose which opponent model the search uses.

    python scripts/opp_signal.py --opponents greedy,maxdamage,eps25 --games 100 --out runs/phaseA/opp_signal.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battle_bot.behavior import make_policy            # noqa: E402
from bridge.rule_sweep import RuleSweep                 # noqa: E402

MAX_STEPS = 400


def play(seed: int, opponent: str) -> dict:
    battle, _ = RuleSweep("0").build(0, 0, battle_seed=seed, max_turns=1000)
    ours = make_policy("greedy", battle.dex, battle.rules, 2 * seed)
    theirs = make_policy(opponent, battle.dex, battle.rules, 2 * seed + 1)
    greedy_ref = make_policy("greedy", battle.dex, battle.rules, 2 * seed + 1)
    maxdmg_ref = make_policy("maxdamage", battle.dex, battle.rules, 2 * seed + 1)
    agree_g = agree_m = total = 0
    step = 0
    while not battle.ended and step < MAX_STEPS:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind in ("wait", "end") or not req.actions:
                continue
            if side == 0:
                choices[0] = ours(battle, 0)
                continue
            action = theirs(battle, 1)
            choices[1] = action
            total += 1
            agree_g += int(action == greedy_ref(battle, 1))
            agree_m += int(action == maxdmg_ref(battle, 1))
        battle.step({k: v for k, v in choices.items() if v is not None})
        step += 1
    return {"seed": seed, "decisions": total, "greedy": agree_g / total if total else None,
            "maxdamage": agree_m / total if total else None, "ended": bool(battle.ended)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opponents", default="greedy,maxdamage,eps25")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7770000)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    summary = {}
    for opp in a.opponents.split(","):
        rows = [play(a.seed + i, opp) for i in range(a.games)]
        rows = [r for r in rows if r["decisions"] > 0]
        g = [r["greedy"] for r in rows]
        m = [r["maxdamage"] for r in rows]
        summary[opp] = {"games": len(rows),
                        "greedy_agree_mean": sum(g) / len(g), "greedy_agree_min": min(g), "greedy_agree_max": max(g),
                        "maxdamage_agree_mean": sum(m) / len(m), "maxdamage_agree_min": min(m),
                        "maxdamage_agree_max": max(m)}
        s = summary[opp]
        print(f"{opp:10s} games {s['games']:4d}  matches Greedy {100 * s['greedy_agree_mean']:5.1f}% "
              f"(range {100 * s['greedy_agree_min']:.0f}-{100 * s['greedy_agree_max']:.0f})   "
              f"matches MaxDamage {100 * s['maxdamage_agree_mean']:5.1f}% "
              f"(range {100 * s['maxdamage_agree_min']:.0f}-{100 * s['maxdamage_agree_max']:.0f})")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
