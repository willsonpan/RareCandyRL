"""Item B offline check (README section 16): does the replay-trained prior predict Kakuna's actual moves better than
the learned opponent model opp_v2, on the engine states of our bench games?

Input: the records of `kakuna_shards.py --spec "record@source=kakuna,opp=checkpoints/opp_v2.pt,prior=checkpoints/replay_prior_v2.pt,out=DIR:<frozen spec>"`
(battle_bot/opp_record.py). Each row is one Kakuna decision with both models' log-probabilities over the 12 action slots.

    python scripts/item_b_offline.py runs/itemb_records

Statistic: per decision, d = log p_prior(Kakuna's move) - log p_opp(Kakuna's move). Decisions within a game share the
game, so the interval is over games: mean of the per-game means, +- 1.96 standard errors of those.
Pre-registered bar: the replay prior is better only if the lower bound of d is above 0. The opponent model is better if the
upper bound is below 0. Top-1 agreement is reported alongside.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def scored(rows) -> list[dict]:
    """The decisions both models scored on Kakuna's actual slot (NaN = that model does not score the slot)."""
    out = []
    for r in rows:
        lab = r["label"]
        o, p = r["opp_logp"][lab], r["prior_logp"][lab]
        if math.isnan(o) or math.isnan(p):
            continue
        top_o = max((s for s in range(len(r["opp_logp"])) if not math.isnan(r["opp_logp"][s])),
                    key=lambda s: r["opp_logp"][s])
        top_p = max((s for s in range(len(r["prior_logp"])) if not math.isnan(r["prior_logp"][s])),
                    key=lambda s: r["prior_logp"][s])
        out.append({"game": r["game"], "ll_opp": o, "ll_prior": p, "top_opp": top_o == lab, "top_prior": top_p == lab})
    return out


def summarize(decisions: list[dict]) -> dict:
    by_game: dict[str, list[dict]] = defaultdict(list)
    for d in decisions:
        by_game[d["game"]].append(d)
    game_d = [sum(x["ll_prior"] - x["ll_opp"] for x in v) / len(v) for v in by_game.values()]
    n = len(game_d)
    mean = sum(game_d) / n if n else float("nan")
    se = math.sqrt(sum((g - mean) ** 2 for g in game_d) / (n - 1) / n) if n > 1 else float("nan")
    m = len(decisions)
    return {
        "decisions": m, "games": n,
        "ll_opp": sum(d["ll_opp"] for d in decisions) / m if m else float("nan"),
        "ll_prior": sum(d["ll_prior"] for d in decisions) / m if m else float("nan"),
        "top1_opp": sum(d["top_opp"] for d in decisions) / m if m else float("nan"),
        "top1_prior": sum(d["top_prior"] for d in decisions) / m if m else float("nan"),
        "d": mean, "d_ci": 1.96 * se,
    }


def verdict(s: dict) -> str:
    if not s["games"] > 1:
        return "NOT ENOUGH DATA"
    lo, hi = s["d"] - s["d_ci"], s["d"] + s["d_ci"]
    if lo > 0:
        return "REPLAY PRIOR PREDICTS KAKUNA BETTER (lower bound above 0): item B passes the offline gate"
    if hi < 0:
        return "OPPONENT MODEL PREDICTS KAKUNA BETTER: item B fails the offline gate"
    return "NO DIFFERENCE PROVEN: item B does not pass the offline gate"


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    from battle_bot.opp_record import read_dir
    decisions = scored(read_dir(argv[0]))
    if not decisions:
        print("no decision scored by both models: check the records (opp_logp / prior_logp)")
        return 1
    s = summarize(decisions)
    print(f"decisions {s['decisions']} over {s['games']} games (both models scored each)")
    print(f"mean log p of Kakuna's move: opp_v2 {s['ll_opp']:.3f}, replay prior {s['ll_prior']:.3f}")
    print(f"top-1 agreement with Kakuna's move: opp_v2 {100 * s['top1_opp']:.1f}%, replay prior {100 * s['top1_prior']:.1f}%")
    print(f"d = prior - opp_v2 (per game): {s['d']:+.3f} +- {s['d_ci']:.3f}")
    print("verdict:", verdict(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
