"""Append-only binary row logs: one zlib-compressed pickle per record, length-prefixed, safe to stop at any time.

Used by the L7 decision log (adaptive.py writes one record per decision; scripts/l7_join.py attaches each game's result).
Each process writes its own shard ``<dir>/<name>.<pid>.rec``: the façade runs several games in threads of one process
(one lock) and the sharded runs use one process per shard. A record cut by a crash at the end of a shard is skipped.
Leaf module (numpy only), so any bot can use it without importing the others.
"""
from __future__ import annotations

import glob
import os
import pickle
import struct
import threading
import zlib
from typing import Iterator

_LOCK = threading.Lock()


def shard_path(directory: str, name: str) -> str:
    """This process's shard of the log ``name`` in ``directory`` (created if needed)."""
    directory = os.path.expanduser(directory)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, f"{name}.{os.getpid()}.rec")


def write_row(path: str, row: dict) -> None:
    blob = zlib.compress(pickle.dumps(row, protocol=4), 3)
    with _LOCK:
        with open(path, "ab") as f:
            f.write(struct.pack("<I", len(blob)) + blob)


def read_rows(path: str) -> Iterator[dict]:
    """Every complete record of one shard (a record cut off at the end is skipped)."""
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    while pos + 4 <= len(data):
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if pos + n > len(data):
            break
        try:
            yield pickle.loads(zlib.decompress(data[pos:pos + n]))
        except Exception:
            break
        pos += n


def read_dir(directory, name: str) -> Iterator[dict]:
    """Every record of every shard ``<directory>/<name>.*.rec``, shards in name order."""
    pattern = os.path.join(glob.escape(os.path.expanduser(str(directory))), f"{glob.escape(name)}.*.rec")
    for f in sorted(glob.glob(pattern)):
        yield from read_rows(f)
