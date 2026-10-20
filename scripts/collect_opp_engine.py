"""Step 3, engine side: record opponent decisions (battle_bot/opp_record.py) against many playing styles.

Every game: the recording house in seat 0 (Greedy on 3 pairs out of 4, the fast search on the 4th), the source
opponent in seat 1; both games of a pair swap the teams. Rules alternate by pair: Gen 3 OU (k = 0) and fully random
rules (k = all). Seeds are a training block (rules 8,100,000, battles 8,190,000), never the benchmark's.

Sources:
    heuristics      greedy, maxdamage, eps10, eps25, greedy_r1300/1500/1700, random   (--heuristic-pairs each)
    style0..N-1     generated styles for training                                     (--styles, --style-pairs)
    heldout_style*  styles 1000.. for testing only: never train on them               (--heldout-styles)

    python scripts/collect_opp_engine.py --out-dir ~/probe/step3/rec --workers 10
    python scripts/report_opp_data.py ~/probe/step3/rec
"""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RULES_SEED = 8_100_000
BATTLE_SEED = 8_190_000
HEURISTICS = ["greedy", "maxdamage", "eps10", "eps25", "greedy_r1300", "greedy_r1500", "greedy_r1700", "random"]
MAX_STEPS = 3000
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def sources(a) -> list[tuple[str, str, int]]:
    """(source name, opponent spec, pairs)."""
    out = [(h, h, a.heuristic_pairs) for h in HEURISTICS]
    out += [(f"style{k}", f"style{k}", a.style_pairs) for k in range(a.styles)]
    out += [(f"heldout_style{k}", f"style{k}", a.style_pairs) for k in range(1000, 1000 + a.heldout_styles)]
    return [s for s in out if s[2] > 0]


def make_jobs(a) -> list[tuple]:
    jobs, pair = [], a.first_pair
    for name, spec, n in sources(a):
        for _ in range(n):
            flips = "0" if pair % 2 == 0 else "all"
            house = "search_fast" if pair % 4 == 3 else "greedy"
            jobs.append((name, spec, house, flips, pair))
            pair += 1
    return jobs


def _init(out_dir: str) -> None:
    os.environ["RARECANDY_OPP_LOG"] = out_dir
    for v in THREAD_VARS:
        os.environ[v] = "1"


def _job(job: tuple) -> tuple:
    from battle_bot.h2h import make_bot
    from bridge.rule_sweep import RuleSweep
    name, spec, house, flips, pair = job
    t0, games, errors = time.perf_counter(), 0, 0
    sweep = RuleSweep(flips, RULES_SEED)
    for swap in (0, 1):
        seed = BATTLE_SEED + 2 * pair + swap
        try:
            battle, _ = sweep.build(pair, swap, seed, max_turns=1000)
            bots = [make_bot(f"record@source={name}:{house}", battle.dex, battle.rules, 2 * seed),
                    make_bot(spec, battle.dex, battle.rules, 2 * seed + 1)]
            step = 0
            while not battle.ended and step < MAX_STEPS:
                choice = {}
                for s in (0, 1):
                    act = bots[s](battle, s, step)
                    if act is not None:
                        choice[s] = act
                battle.step(choice)
                step += 1
            games += 1
        except Exception as exc:
            errors += 1
            print(f"pair {pair} swap {swap} ({name}): {type(exc).__name__}: {exc}"[:300], flush=True)
    return name, games, errors, time.perf_counter() - t0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="where the .rec files go (best on the Linux side, e.g. ~/probe)")
    ap.add_argument("--heuristic-pairs", type=int, default=50)
    ap.add_argument("--styles", type=int, default=200)
    ap.add_argument("--style-pairs", type=int, default=4)
    ap.add_argument("--heldout-styles", type=int, default=20)
    ap.add_argument("--first-pair", type=int, default=0, help="start of the pair numbering (a second batch: new pairs)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--append", action="store_true", help="allow an output folder that already has .rec files")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    out = os.path.abspath(os.path.expanduser(a.out_dir))
    os.makedirs(out, exist_ok=True)
    if glob.glob(os.path.join(glob.escape(out), "*.rec")) and not a.append:
        raise SystemExit(f"{out} already has .rec files: use a new folder, or --append with a new --first-pair")
    jobs = make_jobs(a)
    print(f"{len(jobs)} pairs ({2 * len(jobs)} games) from {len(sources(a))} sources, {a.workers} workers -> {out}",
          flush=True)
    done, games, errors = Counter(), 0, 0
    t0, every = time.time(), max(1, len(jobs) // 25)
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(out,)) as pool:
        for n, (name, g, e, _sec) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            done[name] += g
            games += g
            errors += e
            if n % every == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"{n}/{len(jobs)} pairs, {games} games, {errors} errors, {el / 60:.1f} min, "
                      f"ETA {el / n * (len(jobs) - n) / 60:.1f} min", flush=True)
    print(f"finished: {games} games, {errors} errors. Check: python scripts/report_opp_data.py {out}")


if __name__ == "__main__":
    main()