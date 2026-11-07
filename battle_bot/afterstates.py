"""Afterstates of labelled positions: data that teaches V to rank sibling positions (the step-3 fix).

    python -m battle_bot.afterstates --records data/rl/v1 --out data/rl/v1_aft --shards 400 --workers 4

For every labelled (position, side) in the records (oracle values per action, oracle.py), each labelled action is played
1 and 2 steps ahead in the real battle on --seeds shared seeds, with Greedy for the opponent and the extra step: exactly
what qbench's hp1 / v1 and hp2 / v2 do. The resulting positions are encoded from that side's view. train_vq.py
--afterstates then trains V so that, per action, the MEAN of its values over the seeds matches the action's oracle value,
and so that the actions of a position keep the oracle's differences: the ranking that V did not learn from game results.

One ``aft-XXXXX.npz`` per record shard (same numbers, so the validation split matches rl_dataset's); resumable.
A "problem" is one labelled position at one depth; its rows are contiguous. Arrays per row:
    mon_num, mon_ids, glob   the encoded afterstate (state_features.encode_state)
    fixed    f16   the exact value if the game ended within the steps (+1 / -1 / 0), else NaN
    pos      i32   problem number within the file;  act i8 action number within the problem;  depth i8
    target   f16   oracle value of the action;  game i64 the record's seed
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np

from engine.rng import BattleRNG

from .records import action_from_list, read_shard, replay, shard_paths
from .rl_dataset import _number, check_meta
from .search import base_action, leaf_value
from .state_features import GLOB_DIM, MON_DIM, N_IDS, encode_state

KEYS = ("mon_num", "mon_ids", "glob", "fixed", "pos", "act", "depth", "target", "game")
DTYPES = {"mon_num": np.float16, "mon_ids": np.int16, "glob": np.float16, "fixed": np.float16, "pos": np.int32,
          "act": np.int8, "depth": np.int8, "target": np.float16, "game": np.int64}
SHAPES = {"mon_num": (12, MON_DIM), "mon_ids": (12, N_IDS), "glob": (GLOB_DIM,)}
MAX_ACTIONS = 16


def lookahead_seeds(seed: int, n: int) -> list[int]:
    """The shared seeds of one position (the same derivation as qbench.exact_lookahead)."""
    srng = random.Random(seed)
    return [srng.randrange(2 ** 31) for _ in range(n)]


def play_ahead(battle, side: int, action, foe, seed: int, depth: int):
    """A copy of ``battle`` after ``action`` (opponent: ``foe``) and depth - 1 more Greedy steps, on ``seed``."""
    c = battle.clone()
    c.rng = BattleRNG(seed)
    c.log_enabled = False
    rng = random.Random(seed)
    fixed = {side: action}
    if foe is not None:
        fixed[1 - side] = foe
    c.step(fixed)
    for _ in range(depth - 1):
        if c.ended:
            break
        c.step({x: act for x in (0, 1) if (act := base_action(c, x, "greedy", rng)) is not None})
    return c


def encode_problem(battle, side: int, actions: list, seeds: list[int], depth: int) -> list[tuple]:
    """[(action number, mon_num, mon_ids, glob, fixed value or NaN)] for every seed and action."""
    rows = []
    for s in seeds:
        foe = base_action(battle, 1 - side, "greedy", random.Random(s))
        for i, a in enumerate(actions):
            c = play_ahead(battle, side, a, foe, s, depth)
            num, ids, glob = encode_state(c, side)
            rows.append((i, num, ids, glob, leaf_value(c, side) if c.ended else np.nan))
    return rows


def _work(job: tuple) -> tuple[str, int, int, float]:
    src, dst, n_seeds, depths = job
    t0 = time.time()
    rows: dict[str, list] = {k: [] for k in KEYS}
    pos = 0
    for rec in read_shard(src):
        wanted = {lab["step"] for lab in rec.labels}
        positions = {}
        for step, b in replay(rec):
            if step in wanted:
                positions[step] = b.clone()
            if len(positions) == len(wanted):
                break
        for lab in rec.labels:
            b, side = positions[lab["step"]], lab["side"]
            actions = [action_from_list(x) for x in lab["actions"]]
            seeds = lookahead_seeds(rec.seed * 7919 + lab["step"] * 2 + side, n_seeds)
            for depth in depths:
                for act, num, ids, glob, fixed in encode_problem(b, side, actions, seeds, depth):
                    for k, v in (("mon_num", num), ("mon_ids", ids), ("glob", glob), ("fixed", fixed), ("pos", pos),
                                 ("act", act), ("depth", depth), ("target", lab["q"][act]), ("game", rec.seed)):
                        rows[k].append(v)
                pos += 1
    arrays = {k: (np.asarray(rows[k]).astype(DTYPES[k]) if rows[k]
                  else np.zeros((0, *SHAPES.get(k, ())), dtype=DTYPES[k])) for k in KEYS}
    tmp = Path(dst).with_name(Path(dst).name.replace(".npz", ".tmp.npz"))
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, dst)
    return Path(dst).name, len(arrays["pos"]), pos, time.time() - t0


def afs_files(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).glob("aft-*.npz") if not p.name.endswith(".tmp.npz"))


def split_files(folder: str | Path, val_every: int = 10) -> tuple[list[Path], list[Path]]:
    files = afs_files(folder)
    return [f for f in files if _number(f) % val_every != 0], [f for f in files if _number(f) % val_every == 0]


def load(files: list[Path]) -> dict[str, np.ndarray]:
    """All rows of ``files``, with problem numbers made global, ``group`` (problem x action) and problem row ranges."""
    if not files:
        raise FileNotFoundError("no afterstate files")
    parts: dict[str, list] = {k: [] for k in KEYS}
    offset = 0
    for f in files:
        with np.load(f) as z:
            for k in KEYS:
                v = z[k]
                if k == "pos":
                    v = v.astype(np.int64) + offset
                    offset = int(v.max()) + 1 if len(v) else offset
                parts[k].append(v)
    d = {k: np.concatenate(v) for k, v in parts.items()}
    d["group"] = d["pos"] * MAX_ACTIONS + d["act"].astype(np.int64)
    starts = np.flatnonzero(np.r_[True, d["pos"][1:] != d["pos"][:-1]]) if len(d["pos"]) else np.zeros(0, int)
    d["pos_start"], d["pos_end"] = starts, np.r_[starts[1:], len(d["pos"])].astype(int)
    return d


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Encode afterstates of labelled positions")
    p.add_argument("--records", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--depths", default="1,2")
    p.add_argument("--shards", type=int, default=0, help="only the first N record shards (0 = all)")
    a = p.parse_args(argv)
    depths = [int(x) for x in a.depths.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = check_meta(out)
    path = out / "meta.json"
    if path.exists():
        old = json.loads(path.read_text())
        if (old.get("seeds"), old.get("depths")) != (a.seeds, depths):
            raise SystemExit(f"{out} was built with seeds {old.get('seeds')} depths {old.get('depths')}: use a new --out")
    path.write_text(json.dumps({**meta, "records": a.records, "seeds": a.seeds, "depths": depths}, indent=2))
    sources = shard_paths(a.records)
    if a.shards:
        sources = sources[: a.shards]
    jobs = []
    for src in sources:
        dst = out / src.name.replace("shard-", "aft-").replace(".jsonl.gz", ".npz")
        if not dst.exists():
            jobs.append((str(src), str(dst), a.seeds, depths))
    print(f"{len(jobs)} shards to encode with {a.workers} workers -> {out} ({a.seeds} seeds, depths {depths})",
          flush=True)
    t0, rows, problems = time.time(), 0, 0

    def report(k: int, res: tuple) -> None:
        nonlocal rows, problems
        rows, problems = rows + res[1], problems + res[2]
        if k % 20 == 0 or k == len(jobs):
            print(f"{k}/{len(jobs)} shards, {problems} problems, {rows} rows, {time.time() - t0:.0f}s", flush=True)

    if a.workers <= 1:
        for k, job in enumerate(jobs, 1):
            report(k, _work(job))
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for k, res in enumerate(pool.imap_unordered(_work, jobs, chunksize=1), 1):
                report(k, res)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()