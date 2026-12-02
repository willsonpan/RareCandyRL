"""I3, small test: self-play games of the frozen search with search-distillation rows for both seats.

    python scripts/selfplay_collect.py --games 2000 --workers 4 --out runs/selfplay

Each game is the frozen bot against itself, on fixed rules (Gen 3 OU), with the same engine loop as battle_bot/h2h.py.
Every decision of both seats is recorded as a target row (battle_bot/selfplay.py). Output: one .rec file per worker.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FROZEN = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"
PRESET = "gen3_ou"


def play(seed: int, out_path: str) -> dict:
    from battle_bot.h2h import make_bot, new_game, MAX_STEPS
    from battle_bot.selfplay import SearchTeacherRecorder
    battle, rules, dex = new_game(PRESET, 0.0, seed)
    recorders = [SearchTeacherRecorder(make_bot(FROZEN, dex, rules, 2 * seed + s), out_path, 2 * seed + s)
                 for s in (0, 1)]
    step = 0
    while not battle.ended and step < MAX_STEPS:
        choices = {}
        for s in (0, 1):
            action = recorders[s](battle, s, step)
            if action is not None:
                choices[s] = action
        battle.step(choices)
        step += 1
    return {"seed": seed, "ended": bool(battle.ended), "steps": step,
            "errors": sum(r.errors for r in recorders)}


def _worker(job: tuple) -> list[dict]:
    seeds, out_dir = job
    out_path = os.path.join(out_dir, f"selfplay.{os.getpid()}.rec")
    return [play(s, out_path) for s in seeds]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=9_700_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="runs/selfplay")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [a.seed_base + i for i in range(a.games)]
    chunks = [seeds[i::a.workers] for i in range(a.workers)]
    jobs = [(c, str(out)) for c in chunks if c]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        results = [r for part in pool.map(_worker, jobs) for r in part]
    ended = sum(r["ended"] for r in results)
    errors = sum(r["errors"] for r in results)
    print(f"games {len(results)}, ended {ended}, recording errors {errors}, out {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
