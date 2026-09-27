"""Measure the counterfactual metagame (J): predicted-usage teams vs random teams.

Both sides play the same battle policy, so the only difference is who built the
team. Fitness from finished games is mixed into later samples in the same run.

    python scripts/eval_meta.py -n 200 --random-rules
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine import Battle, Dex, Rules, observe, random_team  # noqa: E402
from engine.team import TeamValidationError  # noqa: E402
from eval_bots import MAX_TURNS, _dex  # noqa: E402
from heuristics.meta import clear_fitness, predicted_weights, record_fitness, sample_team  # noqa: E402
from web.bots import BOTS  # noqa: E402


def _play(dex, rules, teams, bot_id: str, seed: int):
    bots = [BOTS[bot_id](seed=seed), BOTS[bot_id](seed=seed + 1)]
    b = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    b.start()
    steps = 0
    while not b.ended and steps < MAX_TURNS:
        choices = {}
        for side in (0, 1):
            req = b.request(side)
            if req.kind not in ("wait", "end"):
                bots[side].dex, bots[side].rules = dex, rules
                choices[side] = bots[side].choose(observe(b, side), req)
        b.step(choices)
        steps += 1
    return b.winner


def leftovers_drop(dex: Dex | None = None) -> float:
    dex = dex or Dex.load()
    on = predicted_weights(dex, Rules(preset="gen3_ou"))
    off = predicted_weights(dex, Rules(values={"held_items": False}))
    tot_on, tot_off = sum(on.values()) or 1.0, sum(off.values()) or 1.0
    return on.get("blissey", 0.0) / tot_on - off.get("blissey", 0.0) / tot_off


def ranking_score(dex: Dex | None = None) -> dict:
    """Battle-free score: rules should visibly reshuffle usage vs the OU prior.

    Rewards (1) Leftovers walls dropping when items are off, (2) Dark/Steel
    share dropping under the gen-1 chart, (3) sleep-move specialists dropping
    when Sleep Moves Clause is on. These are the knobs ``W_ITEMS_OFF`` /
    ``W_CHART`` / ``W_LEGAL_MOVES`` are meant to pull.
    """
    dex = dex or Dex.load()
    ou = Rules(preset="gen3_ou")
    base = predicted_weights(dex, ou)
    tot = sum(base.values()) or 1.0

    def share(w, sid, z=None):
        z = z or (sum(w.values()) or 1.0)
        return w.get(sid, 0.0) / z

    off = predicted_weights(dex, Rules(values={"held_items": False}))
    drop_items = share(base, "blissey", tot) - share(off, "blissey")

    sleep = predicted_weights(dex, Rules(values={"sleep_moves_clause": True}))
    # Breloom / Vileplume lean on Spore; OU prior may still list them.
    drop_sleep = 0.0
    for sid in ("breloom", "vileplume", "parasect"):
        drop_sleep += max(0.0, share(base, sid, tot) - share(sleep, sid))

    chart_dex = Dex.load(3, "gen1")
    chart_w = predicted_weights(chart_dex, Rules(values={"type_chart": "gen1", "species_pool": "gen3"}))
    # Umbreon / Registeel must be gone; Tyranitar should lose share if retyped.
    gone = 1.0 if ("umbreon" not in chart_w and "registeel" not in chart_w) else 0.0
    ttar_drop = max(0.0, share(base, "tyranitar", tot) - share(chart_w, "tyranitar"))

    score = (
        0.45 * max(0.0, min(1.0, drop_items * 40.0))
        + 0.25 * max(0.0, min(1.0, drop_sleep * 80.0))
        + 0.20 * gone
        + 0.10 * max(0.0, min(1.0, ttar_drop * 20.0))
    )
    return {
        "leftoversDrop": drop_items, "sleepDrop": drop_sleep,
        "chartGone": gone, "tyranitarDrop": ttar_drop, "score": score,
    }


def evaluate(n: int, bot_id: str, preset: str, random_rules: bool, seed: int,
             *, record: bool = True) -> dict:
    if record:
        clear_fitness()
    wins = {"meta": 0, "random": 0}
    ties = 0
    g = attempts = 0
    t0 = time.time()
    while g < n and attempts < n * 8:
        attempts += 1
        gs = seed * 100_000 + attempts
        rules = Rules.sample(random.Random(gs)) if random_rules else Rules(preset=preset)
        try:
            dex = _dex(rules)
            first_meta = g % 2 == 0
            meta_team = sample_team(dex, rules, random.Random(gs))
            rand_team = random_team(dex, rng=random.Random(gs + 7), rules=rules)
            teams = [meta_team, rand_team] if first_meta else [rand_team, meta_team]
            winner = _play(dex, rules, teams, bot_id, gs)
        except (TeamValidationError, ValueError, KeyError):
            continue
        g += 1
        if winner is None:
            ties += 1
            meta_won = False
            rand_won = False
        else:
            meta_side = 0 if first_meta else 1
            meta_won = winner == meta_side
            rand_won = not meta_won
            wins["meta" if meta_won else "random"] += 1
        if record:
            for p in meta_team:
                record_fitness(rules, p.species, meta_won)
            for p in rand_team:
                record_fitness(rules, p.species, rand_won)
    drop = leftovers_drop()
    rank = ranking_score()
    wr = wins["meta"] / g if g else 0.0
    # Prefer ranking quality (rules actually reshuffle the prior). Live win rate
    # against usage-random teams is near a coin flip and mainly adds noise.
    score = 0.70 * rank["score"] + 0.30 * wr
    return {
        "a": "meta", "b": "random", "bot": bot_id, "games": g,
        "wins_a": wins["meta"], "wins_b": wins["random"], "ties": ties,
        "winrate_a": wr, "leftoversDrop": drop, "ranking": rank,
        "score": score,
        "seconds": round(time.time() - t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--games", type=int, default=200)
    ap.add_argument("--bot", default="greedy",
                    choices=[k for k, v in BOTS.items() if getattr(v, "available", True)])
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--random-rules", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    label = "random rules / game" if args.random_rules else Rules(preset=args.preset).summary()
    print(f"{label}  |  both sides play {args.bot}  |  {args.games} games, seed {args.seed}\n")
    r = evaluate(args.games, args.bot, args.preset, args.random_rules, args.seed)
    print(f"{'builder A':<12}{'builder B':<12}{'A wins':>8}{'B wins':>8}{'ties':>6}{'A win%':>9}{'sec':>7}")
    print(f"{r['a']:<12}{r['b']:<12}{r['wins_a']:>8}{r['wins_b']:>8}{r['ties']:>6}"
          f"{100 * r['winrate_a']:>8.1f}%{r['seconds']:>7}")
    print(f"  leftovers drop (items off) {r['leftoversDrop']:.4f}  score {r['score']:.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
