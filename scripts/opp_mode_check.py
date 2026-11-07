"""Paired engine runs on the benchmark block: an opponent bot in seat p1 against each arm in seat p2, as mirrored
pairs, on the same games as `python -m bridge.rule_sweep local` (rules seed 7,770,000, battle seed 7,790,000).

    --flips 0 (default)   Gen 3 OU, the fixed-rules block (k = 0)
    --flips all           fully random rule sets: the same rule sets and teams as the Kakuna sweep's kall block

    python scripts/opp_mode_check.py --pairs 200 --workers 10                       # step 1's two arms vs MaxDamage
    python scripts/opp_mode_check.py --flips all --opponent greedy --opponent-name Greedy --arms "a=<spec>" ...
    python scripts/opp_mode_check.py --report [--flips all]                         # results only

Results go to <out-dir>/<arm>.jsonl, one row per game in bridge.rule_sweep's format (plus arm, spec, seconds).
Arms run pair by pair (pair 0 of every arm, then pair 1, ...), so a run stopped early is still paired. A run is
resumable: complete pairs are kept, incomplete or failed ones are played again. --extra name=path adds an existing
results file to the report (it must be from the same block and rule setting); "identical games" checks that it really
played the same games as an arm with the same spec.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RULES_SEED = 7_770_000
BATTLE_SEED = 7_790_000
DEFAULT_ARMS = ["base=search:sharp:checkpoints/vq100k.pt",
                "opp=search:sharp@opp_mode=maxdamage:checkpoints/vq100k.pt"]
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def parse_named(items: list[str], what: str) -> dict[str, str]:
    """["name=value", ...] -> {name: value}; the value may contain '=' (search overrides)."""
    out: dict[str, str] = {}
    for item in items:
        name, sep, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name or not value:
            raise SystemExit(f"{what} {item!r}: use name=value")
        if name in out:
            raise SystemExit(f"{what}: {name!r} given twice")
        out[name] = value
    return out


def _init_worker() -> None:
    """One thread per worker: the processes already use every core."""
    for v in THREAD_VARS:
        os.environ[v] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _job(job: tuple) -> tuple[str, int, list[dict], float]:
    """Both games of one pair for one arm (seat p1: the opponent, seat p2: the arm)."""
    from bridge.rule_sweep import play_pair
    arm, spec, opp_spec, opp_name, pair, flips, rules_seed, battle_seed = job
    t0 = time.perf_counter()
    rows = play_pair({"flips": flips, "seed": rules_seed, "pair": pair, "battle_seed": battle_seed,
                      "bots": (opp_spec, spec), "names": (opp_name, arm)})
    seconds = time.perf_counter() - t0
    for r in rows:
        r["arm"], r["spec"], r["seconds"] = arm, spec, round(seconds / max(1, len(rows)), 2)
    return arm, pair, rows, seconds

def load_pairs(path: Path, k: str = "0") -> dict[int, list[dict]]:
    """{pair: [game swap 0, game swap 1]} of the complete, error-free pairs of rule setting k in a results file."""
    if not path.exists():
        return {}
    by: dict[int, dict[int, dict]] = defaultdict(dict)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:                                    # a line cut by a crash
                continue
            a = r.get("assignment") or {}
            if "pair" not in a or r.get("error") or str(a.get("k", "0")) != k:
                continue
            by[int(a["pair"])][int(a["swap"])] = r
    return {p: [g[0], g[1]] for p, g in by.items() if 0 in g and 1 in g}


def _rewrite(path: Path, pairs: dict[int, list[dict]]) -> None:
    """Keep only the complete pairs in the file (incomplete ones are played again)."""
    if not path.exists():
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for p in sorted(pairs):
            for r in pairs[p]:
                f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def game_score(r: dict) -> float:
    """Seat p2's score: 1 win, 0.5 tie or unfinished, 0 loss."""
    return 0.5 if r.get("winner") is None else float(r["winner"] == r["p2"])


def pair_score(games: list[dict]) -> float:
    return (game_score(games[0]) + game_score(games[1])) / 2


def mean_ci(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    m = sum(values) / n
    if n < 2:
        return m, math.nan
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def run(arms: dict[str, str], paths: dict[str, Path], a: argparse.Namespace, k: str) -> None:
    done = {}
    for name, path in paths.items():
        done[name] = load_pairs(path, k)
        _rewrite(path, done[name])
        jobs = [(name, spec, a.opponent, a.opponent_name, p, a.flips, a.rules_seed, a.battle_seed)
            for p in range(a.pairs) for name, spec in arms.items() if p not in done[name]]
    have = ", ".join(f"{n} {len(v)}" for n, v in done.items())
    if not jobs:
        print(f"nothing to play: every arm has {a.pairs} pairs ({have})")
        return
    print(f"{len(jobs)} pair jobs ({2 * len(jobs)} games) with {a.workers} workers, opponent {a.opponent}, "
          f"rules k={k}; already done: {have}", flush=True)
    for v in THREAD_VARS:                                         # inherited by the spawned workers
        os.environ[v] = "1"
    files = {name: path.open("a", encoding="utf-8") for name, path in paths.items()}
    busy, games = defaultdict(float), defaultdict(int)
    t0, n, every, last = time.time(), 0, max(1, len(jobs) // 25), 0.0
    try:
        with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:
            for name, _pair, rows, seconds in pool.imap_unordered(_job, jobs, chunksize=1):
                for r in rows:
                    files[name].write(json.dumps(r) + "\n")
                files[name].flush()
                n += 1
                busy[name] += seconds
                games[name] += len(rows)
                now = time.time()
                if n % every == 0 or n == len(jobs) or now - last > 120:
                    last = now
                    eta = (now - t0) / n * (len(jobs) - n)
                    per = ", ".join(f"{x} {busy[x] / max(1, games[x]):.1f} s/game" for x in sorted(busy))
                    print(f"{n}/{len(jobs)} pair jobs, {(now - t0) / 60:.1f} min, ETA {eta / 60:.1f} min ({per})",
                          flush=True)
    except KeyboardInterrupt:
        print("stopped: finished pairs are kept; run the same command again to continue")
    finally:
        for f in files.values():
            f.close()


def report(results: dict[str, dict[int, list[dict]]], ref: str, k: str) -> None:
    print(f"\nrules k={k}")
    print(f"{'arm':14s} {'pairs':>5s} {'score vs opponent':>19s} {'s/game':>7s}")
    for name, pairs in results.items():
        m, ci = mean_ci([pair_score(g) for g in pairs.values()])
        secs = [r["seconds"] for g in pairs.values() for r in g if r.get("seconds")]
        s = f"{sum(secs) / len(secs):7.1f}" if secs else "      -"
        print(f"{name:14s} {len(pairs):5d} {100 * m:10.1f}% ± {100 * ci:4.1f} {s}")
    base = results.get(ref)
    if not base:
        print(f"\nno results for the reference {ref!r} yet")
        return
    print(f"\npaired differences against {ref} (same pairs only):")
    for name, pairs in results.items():
        if name == ref:
            continue
        common = sorted(set(pairs) & set(base))
        if not common:
            print(f"  {name} - {ref}: no common pairs")
            continue
        m, ci = mean_ci([pair_score(pairs[p]) - pair_score(base[p]) for p in common])
        same = sum(game_score(pairs[p][s]) == game_score(base[p][s]) and pairs[p][s].get("turns") ==
                   base[p][s].get("turns") for p in common for s in (0, 1))
        if math.isnan(ci):
            verdict = "too few pairs"
        else:
            verdict = "better" if m - ci > 0 else "worse" if m + ci < 0 else "no clear difference"
        print(f"  {name} - {ref}: {100 * m:+.1f} ± {100 * ci:.1f} points over {len(common)} pairs -> {verdict}; "
              f"{same}/{2 * len(common)} games identical")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, help="name=bot spec (battle_bot.h2h.make_bot)")
    ap.add_argument("--opponent", default="maxdamage", help="bot spec in seat p1")
    ap.add_argument("--opponent-name", default="MaxDamage")
    ap.add_argument("--flips", default="0", help="rules changed per pair: 0 (Gen 3 OU), 1, 2, ... or all")
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out-dir", default="runs/step1_opp_mode", help="relative to the repository root")
    ap.add_argument("--extra", nargs="*", default=[], help="name=path of an existing results file to compare")
    ap.add_argument("--ref", default=None, help="reference for the paired differences (default: the first arm)")
    ap.add_argument("--report", action="store_true", help="only print the results already on disk")
    ap.add_argument("--rules-seed", type=int, default=RULES_SEED, help="rules and teams of the block (fresh: e.g. 9100000)")
    ap.add_argument("--battle-seed", type=int, default=BATTLE_SEED, help="battle seeds of the block (fresh: e.g. 9200000)")
    a = ap.parse_args(argv)
    os.chdir(ROOT)                                                # checkpoint paths in specs are relative to it
    from bridge.rule_sweep import flips_label
    k = flips_label(a.flips)
    arms = parse_named(a.arms, "--arms")
    extras = parse_named(a.extra, "--extra")
    if set(arms) & set(extras) or a.opponent_name in arms:
        raise SystemExit("arm names must differ from the --extra names and from --opponent-name")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / f"{name}.jsonl" for name in arms}
    if not a.report:
        from battle_bot.h2h import check_bot
        for spec in (a.opponent, *arms.values()):
            check_bot(spec)                                       # bad spec or missing checkpoint: fail now
        run(arms, paths, a, k)
    results = {name: load_pairs(path, k) for name, path in paths.items()}
    for name, path in extras.items():
        p = Path(path).expanduser()
        if not p.exists():
            raise SystemExit(f"--extra {name}: {p} not found")
        results[name] = load_pairs(p, k)
    report(results, a.ref or next(iter(arms)), k)


if __name__ == "__main__":
    main()