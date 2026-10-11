"""Mirrored head-to-head between two bots.

Each game seed is played twice with the same teams in the same seats: once with bot A in seat 0 and
bot B in seat 1, once with the bots swapped. Team strength and seat cancel inside each pair, so the
pair score (A's mean over its two games) varies less than single games. Bot seeds follow the seat,
not the bot, so two identical bots play the same game twice and score exactly 50% on every pair,
which is the built-in check that the pairing works.

Bots: "greedy", or "search:<spec>" with any search spec, for example "search:sharp",
"search:sharp:checkpoints/vq100k.pt" or "search:sharp_d1@min_gap=0.01:checkpoints/vq100k.pt".

    python -m battle_bot.h2h --a "search:sharp:checkpoints/vq100k.pt" --b "search:sharp" --pairs 400 --random-rules-share 1.0 --workers 10 --seed 7691000 --json runs/phaseC/h2h_rr.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool

MAX_STEPS = 1000            # safety cap; a game that reaches it counts as a tie and as unfinished
SEED_MOD = 2_147_483_647    # keeps derived seeds inside 32 bits for any RNG downstream


def _worker_init() -> None:
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def check_bot(spec: str) -> None:
    """Fail early, in the parent process, on a malformed bot or a missing checkpoint."""
    if spec == "greedy":
        return
    if not spec.startswith("search:"):
        raise SystemExit(f"bot {spec!r}: use 'greedy' or 'search:<spec>'")
    from battle_bot.search import config_from_spec
    cfg = config_from_spec(spec[len("search:"):])
    path = getattr(cfg, "vq_path", None)
    if path and not os.path.exists(path):
        raise SystemExit(f"bot {spec!r}: checkpoint {path} not found")


def new_game(preset: str, share: float, seed: int):
    """The started battle for one game seed, with its rules and dex."""
    from engine.battle import Battle
    from battle_bot.rulesets import setup_game
    rules, dex, teams = setup_game(preset, share, (seed * 1_000_003) % SEED_MOD, seed)
    battle = Battle(dex, teams[0], teams[1], seed=seed, rules=rules, log=False)
    battle.start()
    return battle, rules, dex


def make_bot(spec: str, dex, rules, seed: int):
    """policy(battle, side, step) -> action, or None when this side has nothing to choose this step."""
    from battle_bot.behavior import make_policy
    greedy = make_policy("greedy", dex, rules, seed)
    if spec == "greedy":
        return lambda battle, side, step: greedy(battle, side)
    if not spec.startswith("search:"):
        raise ValueError(f"bot {spec!r}: use 'greedy' or 'search:<spec>'")
    from battle_bot.search import config_from_spec, search_action
    cfg = config_from_spec(spec[len("search:"):])

    def policy(battle, side, step):
        if greedy(battle, side) is None:            # no decision for this side this step
            return None
        action, _ = search_action(battle, side, cfg, seed=(seed * 7919 + step) % SEED_MOD)
        return action

    return policy


def play_game(preset: str, share: float, seed: int, bots: tuple[str, str]) -> dict:
    """One game with bots[i] in seat i; returns seat 0's score (1 win, 0.5 tie, 0 loss)."""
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
    winner = getattr(battle, "winner", None)
    if battle.ended and winner in (0, 1):
        score = 1.0 if winner == 0 else 0.0
    else:
        lost = [all(p.fainted for p in battle.sides[s].team) for s in (0, 1)]
        score = 0.5 if lost[0] == lost[1] else (0.0 if lost[0] else 1.0)
    return {"score0": score, "steps": step, "ended": bool(battle.ended)}


def _pair_job(job: tuple) -> dict:
    """Both games of one seed: A in seat 0, then A in seat 1; scores are A's."""
    preset, share, seed, a, b = job
    t0 = time.perf_counter()
    g1 = play_game(preset, share, seed, (a, b))
    g2 = play_game(preset, share, seed, (b, a))
    return {"seed": seed, "a_seat0": g1["score0"], "a_seat1": 1.0 - g2["score0"],
            "steps": [g1["steps"], g2["steps"]],
            "unfinished": int(not g1["ended"]) + int(not g2["ended"]),
            "seconds": round(time.perf_counter() - t0, 2)}


def summarize(pairs: list[dict]) -> dict:
    """A's mean pair score with a 95% interval, plus seat and agreement breakdowns."""
    if not pairs:
        raise ValueError("no pairs to summarize")
    n = len(pairs)
    x = [(p["a_seat0"] + p["a_seat1"]) / 2 for p in pairs]
    games = [v for p in pairs for v in (p["a_seat0"], p["a_seat1"])]

    def mean_ci(v: list[float]) -> tuple[float, float]:
        m = sum(v) / len(v)
        if len(v) < 2:
            return m, 0.0
        sd = math.sqrt(sum((u - m) ** 2 for u in v) / (len(v) - 1))
        return m, 1.96 * sd / math.sqrt(len(v))

    score, ci = mean_ci(x)
    _, unpaired = mean_ci(games)
    return {"pairs": n, "games": 2 * n, "score": score, "ci": ci, "unpaired_ci": unpaired,
            "a_seat0": sum(p["a_seat0"] for p in pairs) / n,
            "a_seat1": sum(p["a_seat1"] for p in pairs) / n,
            "both_a": sum(1 for v in x if v == 1.0), "both_b": sum(1 for v in x if v == 0.0),
            "unfinished": sum(p["unfinished"] for p in pairs),
            "steps_per_game": sum(sum(p["steps"]) for p in pairs) / (2 * n)}


def describe(a: str, b: str, s: dict) -> str:
    d = s["score"] - 0.5
    verdict = "A is stronger" if d > s["ci"] else "B is stronger" if -d > s["ci"] else "not clearly different"
    return (f"{a} vs {b}: A scores {s['score']:.1%} +- {s['ci']:.1%} over {s['pairs']} mirrored pairs "
            f"({s['games']} games; unpaired interval would be +- {s['unpaired_ci']:.1%}); "
            f"A won both games of {s['both_a']} pairs, B {s['both_b']}; A in seat 0 {s['a_seat0']:.1%}, "
            f"seat 1 {s['a_seat1']:.1%}; {s['unfinished']} unfinished -> {verdict}")


def run(a: str, b: str, pairs: int, preset: str, share: float, seed: int, workers: int) -> list[dict]:
    jobs = [(preset, share, seed + i, a, b) for i in range(pairs)]
    out: list[dict] = []
    t0 = time.perf_counter()
    every = max(1, pairs // 20)

    def progress(k: int) -> None:
        if k % every == 0 or k == pairs:
            s = summarize(out)
            print(f"{k}/{pairs} pairs: A scores {s['score']:.1%} +- {s['ci']:.1%}, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

    if workers <= 1:                                  # single process: real tracebacks for debugging
        _worker_init()
        for k, job in enumerate(jobs, 1):
            out.append(_pair_job(job))
            progress(k)
    else:
        with Pool(workers, initializer=_worker_init) as pool:
            for k, r in enumerate(pool.imap_unordered(_pair_job, jobs, chunksize=1), 1):
                out.append(r)
                progress(k)
    return sorted(out, key=lambda r: r["seed"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help='bot A: "greedy" or "search:<spec>"')
    ap.add_argument("--b", required=True, help="bot B, same forms")
    ap.add_argument("--pairs", type=int, default=100, help="game seeds; each is played twice")
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--random-rules-share", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7691000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json")
    a = ap.parse_args()

    check_bot(a.a)
    check_bot(a.b)
    print(f"mirrored head-to-head: A = {a.a}, B = {a.b}; {a.pairs} pairs ({2 * a.pairs} games), "
          f"{a.random_rules_share:.0%} random rules / {a.preset}, seeds {a.seed}..{a.seed + a.pairs - 1}, "
          f"{a.workers} workers", flush=True)
    t0 = time.perf_counter()
    pairs = run(a.a, a.b, a.pairs, a.preset, a.random_rules_share, a.seed, a.workers)
    s = summarize(pairs)
    print(describe(a.a, a.b, s))
    print(f"{s['steps_per_game']:.1f} steps per game, {(time.perf_counter() - t0) / 60:.1f} min")
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as f:
            json.dump({"a": a.a, "b": a.b, "preset": a.preset, "random_rules_share": a.random_rules_share,
                       "seed": a.seed, "summary": s, "pairs": pairs}, f, indent=1)


if __name__ == "__main__":
    main()