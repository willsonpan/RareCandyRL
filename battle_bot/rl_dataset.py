"""Encoded training data for the V/Q network: game records (records.py) replayed and encoded (state_features.py).

    python -m battle_bot.rl_dataset --records data/rl/v1 --out data/rl/v1_enc --workers 10
    python -m battle_bot.rl_dataset --records data/rl/onp_r1 --out data/rl/onp_r1_enc --sides player --workers 10

One ``enc-XXXXX.npz`` per record shard; resumable (finished files are skipped), so after extending the records folder the
same command encodes only the new shards. Rows are positions before a step, from one side's view: one random side per
step (``--sides both``: both; ``--sides player``: the seat of the policy being trained in on-policy games, so every row
is a position that policy played and ``z`` is the result it got), plus every labelled (step, side). A game's final
position is not a row.
Arrays per row:
    mon_num [12, MON_DIM] f16, mon_ids [12, N_IDS] i16, glob [GLOB_DIM] f16   (state_features.encode_state)
    z           i8    the game's result for that side (+1 / -1 / 0)
    game        i64   game key (the record's seed), step i16, side i8, steps_left i16
    legal       [12]  legal action slots of that side (all False when it has nothing to decide)
    q           [12]  f16: oracle values of the labelled actions (NaN elsewhere and on unlabelled rows)
    v_oracle    f16   oracle value of Greedy's action on labelled rows: the value of "Greedy from here" (NaN elsewhere)
    greedy_slot i8    Greedy's choice on labelled rows (-1 elsewhere): the baseline the Q head must beat
Validation split: every --val-every-th shard by number, so it stays the same when the folder grows.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .records import action_from_list, read_shard, replay, shard_paths
from .search import base_action
from .state_features import (ENC_VERSION, GLOB_DIM, MON_DIM, N_IDS, N_SLOTS, action_slot, encode_state, legal_mask,
                             vocab_sizes)

KEYS = ("mon_num", "mon_ids", "glob", "z", "game", "step", "side", "steps_left", "legal", "q", "v_oracle",
        "greedy_slot")
DTYPES = {"mon_num": np.float16, "mon_ids": np.int16, "glob": np.float16, "z": np.int8, "game": np.int64,
          "step": np.int16, "side": np.int8, "steps_left": np.int16, "legal": bool, "q": np.float16,
          "v_oracle": np.float16, "greedy_slot": np.int8}
SHAPES = {"mon_num": (12, MON_DIM), "mon_ids": (12, N_IDS), "glob": (GLOB_DIM,), "legal": (N_SLOTS,),
          "q": (N_SLOTS,)}
SIDES = ("random", "both", "player")


def encode_records(records: list, sides: str = "random") -> dict[str, np.ndarray]:
    rows: dict[str, list] = {k: [] for k in KEYS}
    for rec in records:
        labels = {(lab["step"], lab["side"]): lab for lab in rec.labels}
        rng = random.Random(rec.seed * 1_000_003 + 29)
        n = len(rec.steps)
        player = getattr(rec, "player", None)
        for step, battle in replay(rec):
            if step >= n:
                break
            if sides == "both":
                chosen = {0, 1}
            elif sides == "player" and player is not None:
                chosen = {player}
            else:
                chosen = {rng.randrange(2)}
            chosen |= {s for (st, s) in labels if st == step}
            for side in sorted(chosen):
                num, ids, glob = encode_state(battle, side)
                q = np.full(N_SLOTS, np.nan, dtype=np.float32)
                v_oracle, g_slot = np.nan, -1
                lab = labels.get((step, side))
                if lab is not None:
                    for a, val in zip(lab["actions"], lab["q"]):
                        s = action_slot(action_from_list(a))
                        if s is not None:
                            q[s] = val
                    g = base_action(battle, side, "greedy", random.Random(rec.seed + step))
                    gs = action_slot(g) if g is not None else None
                    if gs is not None and np.isfinite(q[gs]):
                        g_slot, v_oracle = gs, float(q[gs])
                winner = rec.winner
                for k, val in (("mon_num", num), ("mon_ids", ids), ("glob", glob),
                               ("z", 0 if winner is None else (1 if winner == side else -1)), ("game", rec.seed),
                               ("step", step), ("side", side), ("steps_left", n - step),
                               ("legal", legal_mask(battle, side)), ("q", q), ("v_oracle", v_oracle),
                               ("greedy_slot", g_slot)):
                    rows[k].append(val)
    out = {}
    for k in KEYS:
        if rows[k]:
            out[k] = np.asarray(rows[k]).astype(DTYPES[k])
        else:
            out[k] = np.zeros((0, *SHAPES.get(k, ())), dtype=DTYPES[k])
    return out


def _work(job: tuple) -> tuple[str, int, int, float]:
    src, dst, sides = job
    t0 = time.time()
    arrays = encode_records(list(read_shard(src)), sides)
    tmp = Path(dst).with_name(Path(dst).name.replace(".npz", ".tmp.npz"))
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, dst)
    labelled = int(np.isfinite(arrays["q"].astype(np.float32)).any(1).sum())
    return Path(dst).name, len(arrays["z"]), labelled, time.time() - t0


def enc_files(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).glob("enc-*.npz") if not p.name.endswith(".tmp.npz"))


def _number(path: Path) -> int:
    return int(path.stem.split("-")[1])


def split_files(folder: str | Path, val_every: int = 10) -> tuple[list[Path], list[Path]]:
    """(train, validation) files: every ``val_every``-th shard by number is validation (stable as the folder grows)."""
    files = enc_files(folder)
    val = [f for f in files if _number(f) % val_every == 0]
    return [f for f in files if _number(f) % val_every != 0], val


def load(files: list[Path]) -> dict[str, np.ndarray]:
    if not files:
        raise FileNotFoundError("no encoded files")
    parts: dict[str, list] = {k: [] for k in KEYS}
    for f in files:
        with np.load(f) as z:
            for k in KEYS:
                parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def check_meta(folder: Path) -> dict[str, Any]:
    meta = {"enc_version": ENC_VERSION, "mon_dim": MON_DIM, "glob_dim": GLOB_DIM, "n_ids": N_IDS, "n_slots": N_SLOTS,
            "vocab": list(vocab_sizes())}
    path = folder / "meta.json"
    if path.exists():
        old = json.loads(path.read_text())
        if {k: old.get(k) for k in meta} != meta:
            raise SystemExit(f"{folder} was encoded with another feature layout: use a new --out")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Encode game records for the V/Q network")
    p.add_argument("--records", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--sides", choices=SIDES, default="random",
                   help="random: one random side per step; both; player: the trained policy's seat (on-policy games)")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = check_meta(out)
    (out / "meta.json").write_text(json.dumps({**meta, "records": a.records, "sides": a.sides}, indent=2))
    jobs = []
    for src in shard_paths(a.records):
        dst = out / src.name.replace("shard-", "enc-").replace(".jsonl.gz", ".npz")
        if not dst.exists():
            jobs.append((str(src), str(dst), a.sides))
    print(f"{len(jobs)} shards to encode with {a.workers} workers -> {out} (sides: {a.sides})", flush=True)
    t0, rows, labelled = time.time(), 0, 0

    def report(k: int, res: tuple) -> None:
        nonlocal rows, labelled
        rows, labelled = rows + res[1], labelled + res[2]
        if k % 20 == 0 or k == len(jobs):
            print(f"{k}/{len(jobs)} shards, {rows} rows ({labelled} labelled), {time.time() - t0:.0f}s", flush=True)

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