"""Concatenate joined L7 arrays (scripts/l7_join.py --out) from several runs into one file.

    python scripts/merge_joined.py --out runs/phase2/train.npz runs/phase2/l7/t0.npz runs/phase2/l7/t1.npz

Every input must have the same arrays. A game (k, pair, swap) that appears in two inputs is an error: the same game
must not be used twice (it would be counted twice in training and in the split).
"""
from __future__ import annotations

import argparse

import numpy as np


def merge(paths: list[str], out: str) -> int:
    parts: dict[str, list] = {}
    keys: list[str] | None = None
    games: set = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if keys is None:
                keys = list(z.files)
            elif set(z.files) != set(keys):
                raise SystemExit(f"{path}: arrays {sorted(z.files)} differ from {sorted(keys)}")
            here = set(zip(z["k"].tolist(), z["pair"].tolist(), z["swap"].tolist()))
            clash = games & here
            if clash:
                raise SystemExit(f"{path}: {len(clash)} games also in an earlier input (e.g. {next(iter(clash))})")
            games |= here
            for k in keys:
                parts.setdefault(k, []).append(z[k])
    if not keys:
        raise SystemExit("no inputs")
    data = {k: np.concatenate(parts[k]) for k in keys}
    np.savez_compressed(out, **data)
    return len(data["outcome"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = merge(a.inputs, a.out)
    print(f"{rows} rows from {len(a.inputs)} inputs -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
