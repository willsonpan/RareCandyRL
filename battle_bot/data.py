"""Teacher data on disk: compressed shards of recorded decisions, and loading them back as tensors.

Format (one ``.npz`` per shard, written by ``python -m battle_bot.collect_bc``):
    obs_vec           float16 [N, OBS_DIM]       (float16 halves memory; 1e-3 precision is plenty here)
    rules_rows        float32 [R, rules_dim]     the distinct rules vectors in the shard
    rules_idx         int32   [N]                which row each decision used
    action_mask       bool    [N, n_actions]
    action_index      int16   [N]
    foe_action_index  int16   [N]                -100 when unknown (F.cross_entropy's ignore_index)
    reward            int8    [N]                +1 / -1 / 0 on a side's last decision, else 0
    done              bool    [N]
    game_id           int32   [N]                global game number (split train / validation by game)
    side              int8    [N]
``meta.json`` in the same folder records the sizes and settings the data was made with.

Reading back: ``ShardStream`` streams batches (constant RAM, for training), ``load_shards`` loads everything
(small sets, validation), ``split_files`` splits by shard (= by game) into train / validation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .rollout import IGNORE_INDEX, Transition


def transitions_to_arrays(transitions: list[Transition], game_ids: list[int]) -> dict[str, np.ndarray]:
    """Pack transitions (and the game number of each) into the shard arrays above."""
    rules = np.stack([t.features.rules_vec.numpy() for t in transitions]).astype(np.float32)
    rows, idx = np.unique(rules, axis=0, return_inverse=True)
    return {
        "obs_vec": np.stack([t.features.obs_vec.numpy() for t in transitions]).astype(np.float16),
        "rules_rows": rows,
        "rules_idx": idx.reshape(-1).astype(np.int32),
        "action_mask": np.stack([t.features.action_mask.numpy() for t in transitions]).astype(bool),
        "action_index": np.array([t.action_index for t in transitions], dtype=np.int16),
        "foe_action_index": np.array([IGNORE_INDEX if t.foe_action_index is None else t.foe_action_index
                                      for t in transitions], dtype=np.int16),
        "reward": np.array([t.reward for t in transitions], dtype=np.int8),
        "done": np.array([t.done for t in transitions], dtype=bool),
        "game_id": np.array(game_ids, dtype=np.int32),
        "side": np.array([t.obs["side"] for t in transitions], dtype=np.int8),
    }


def save_shard(path: str | Path, transitions: list[Transition], game_ids: list[int],
               extra: dict[str, np.ndarray] | None = None) -> int:
    """Write one compressed shard atomically (a crash never leaves a half-written file); return its decisions.
    ``extra``: more per-decision arrays (collect_search: ``target_probs``, ``search_value``)."""
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    arrays = transitions_to_arrays(transitions, game_ids)
    arrays.update(extra or {})
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return len(transitions)


SHARD_KEYS = ("obs_vec", "action_mask", "action_index", "foe_action_index", "reward", "done", "game_id", "side")
SEARCH_KEYS = ("target_probs", "search_value")   # only in shards written by collect_search (soft labels)
VALUE_GAMMA = 0.99           # discount for the value target (same as PPOConfig.gamma)


def discounted_outcomes(reward: np.ndarray, done: np.ndarray, gamma: float = VALUE_GAMMA) -> np.ndarray:
    """Value target of every decision: the side's final result (+1 / -1 / 0) discounted by the steps left.

    Each side's decisions are stored contiguously and end with its ``done`` row (how ``collect_bc`` writes them).
    """
    out = np.zeros(len(reward), dtype=np.float32)
    start = 0
    for end in np.flatnonzero(done):
        steps = np.arange(end - start, -1, -1, dtype=np.float32)          # steps left until the end
        out[start:end + 1] = float(reward[end]) * gamma ** steps
        start = end + 1
    return out


def shard_files(folder: str | Path) -> list[Path]:
    """All shard files of a folder, in order."""
    files = sorted(f for f in Path(folder).glob("shard-*.npz") if not f.name.endswith(".tmp.npz"))   # skip half-written
    if not files:
        raise FileNotFoundError(f"no shard-*.npz files in {folder}")
    return files


def split_files(folder: str | Path, *, val_fraction: float = 0.05, seed: int = 0) -> tuple[list[Path], list[Path]]:
    """Split shard files into (train, validation). Every shard holds whole games, so this is a split by game."""
    files = shard_files(folder)
    order = list(files)
    random.Random(seed).shuffle(order)
    n_val = max(1, round(len(order) * val_fraction)) if len(order) > 1 else 0
    return sorted(order[n_val:]), sorted(order[:n_val])


def count_decisions(files: list[Path]) -> int:
    """Number of decisions in these shards (reads only the small action_index arrays)."""
    total = 0
    for f in files:
        with np.load(f) as z:
            total += len(z["action_index"])
    return total


def _read(files: list[Path]) -> dict[str, np.ndarray]:
    """Concatenate shards, keeping the rules vectors deduplicated (rules_rows + rules_idx with offsets)."""
    parts: dict[str, list] = {k: [] for k in SHARD_KEYS}
    opt: dict[str, list] = {k: [] for k in SEARCH_KEYS}
    rows, idx, offset = [], [], 0
    for f in files:
        with np.load(f) as z:
            for k in SHARD_KEYS:
                parts[k].append(z[k])
            for k in SEARCH_KEYS:
                if k in z.files:
                    opt[k].append(z[k])
            rows.append(z["rules_rows"])
            idx.append(z["rules_idx"] + offset)
            offset += len(z["rules_rows"])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    for k, v in opt.items():
        if v:
            if len(v) != len(files):
                raise ValueError(f"some shards have {k!r} and some do not: keep search data in its own folder")
            out[k] = np.concatenate(v)
    out["return_"] = discounted_outcomes(out["reward"], out["done"])        # before any shuffling
    # one table of distinct rules vectors across all the shards (a single row for one preset)
    uniq, inverse = np.unique(np.concatenate(rows), axis=0, return_inverse=True)
    out["rules_rows"] = uniq.astype(np.float32)
    out["rules_idx"] = inverse.reshape(-1)[np.concatenate(idx)].astype(np.int32)
    return out


def _to_batch(arrays: dict[str, np.ndarray], sel: np.ndarray) -> dict[str, Any]:
    """Rows ``sel`` as a training batch: the keys of ``rollout.stack_transitions`` (obs as float32)."""
    batch = {
        "obs_vec": torch.from_numpy(arrays["obs_vec"][sel].astype(np.float32)),
        "rules_vec": torch.from_numpy(arrays["rules_rows"][arrays["rules_idx"][sel]]),
        "action_mask": torch.from_numpy(arrays["action_mask"][sel]),
        "action_index": torch.from_numpy(arrays["action_index"][sel].astype(np.int64)),
        "foe_action_index": torch.from_numpy(arrays["foe_action_index"][sel].astype(np.int64)),
        "reward": torch.from_numpy(arrays["reward"][sel].astype(np.float32)),
        "return_": torch.from_numpy(arrays["return_"][sel]),
        "done": torch.from_numpy(arrays["done"][sel]),
        "game_id": torch.from_numpy(arrays["game_id"][sel]),
        "side": torch.from_numpy(arrays["side"][sel]),
    }
    for k in SEARCH_KEYS:                                             # search labels, when the shards have them
        if k in arrays:
            batch[k] = torch.from_numpy(arrays[k][sel].astype(np.float32))
    return batch


def load_shards(folder: str | Path, *, max_decisions: int | None = None, files: list[Path] | None = None,
                expand_rules: bool = True) -> dict[str, Any]:
    """Load shards fully into memory as tensors (small datasets, tests, validation sets).

    ``expand_rules=False`` keeps the rules deduplicated - ``rules_rows`` [R, dim] + ``rules_idx`` [N] - instead of a
    full ``rules_vec`` [N, dim] (saves ~0.5 KB per decision); ``take(data, idx)`` builds batches from either form.
    ``obs_vec`` stays float16 (``take`` converts). For datasets that do not fit in RAM use ``ShardStream``.
    """
    files = list(files) if files is not None else shard_files(folder)
    arrays = _read(files)
    if max_decisions is not None:
        arrays = {k: (v if k == "rules_rows" else v[:max_decisions]) for k, v in arrays.items()}
    out = {k: torch.from_numpy(arrays[k]) for k in SHARD_KEYS + ("return_",)}
    out["action_index"] = out["action_index"].long()
    out["foe_action_index"] = out["foe_action_index"].long()
    out["reward"] = out["reward"].float()
    for k in SEARCH_KEYS:
        if k in arrays:
            out[k] = torch.from_numpy(arrays[k].astype(np.float32))
    if expand_rules:
        out["rules_vec"] = torch.from_numpy(arrays["rules_rows"][arrays["rules_idx"]])
    else:
        out["rules_rows"] = torch.from_numpy(arrays["rules_rows"])
        out["rules_idx"] = torch.from_numpy(arrays["rules_idx"].astype(np.int64))
    return out


def take(data: dict[str, Any], idx: Any) -> dict[str, Any]:
    """Rows ``idx`` of a ``load_shards`` dict as a training batch (float32 obs, expanded rules)."""
    batch = {k: v[idx] for k, v in data.items() if k not in ("rules_rows", "rules_idx")}
    batch["obs_vec"] = batch["obs_vec"].float()
    if "rules_rows" in data:
        batch["rules_vec"] = data["rules_rows"][data["rules_idx"][idx]]
    return batch


class ShardStream(torch.utils.data.IterableDataset):
    """Stream training batches from shard files without loading the whole dataset (RAM ~ a few shards).

    Each epoch: shuffle the file order, read ``buffer_shards`` files at a time (decompressing them), shuffle their
    decisions together and yield ready-made batches (dicts with the keys of ``rollout.stack_transitions``). With
    ``DataLoader(stream, batch_size=None, num_workers=k)`` the files are divided between the k workers, so
    decompression runs in parallel with training. Call ``set_epoch(e)`` before each epoch for a new order.

    RAM: about ``buffer_shards`` x 90 MB per worker for 250-game shards (float16 observations), whatever the size
    of the dataset. Shuffling mixes ``buffer_shards`` x 250 games at a time - plenty for behaviour cloning.
    """

    def __init__(self, files: list[Path], *, batch_size: int = 256, shuffle: bool = True, buffer_shards: int = 2,
                 seed: int = 0, drop_last: bool = False) -> None:
        super().__init__()
        self.files = [Path(f) for f in files]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buffer_shards = max(1, buffer_shards)
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        rng = np.random.default_rng((self.seed, self.epoch))
        files = list(self.files)
        if self.shuffle:
            rng.shuffle(files)
        mine = files[wid::nw]                                     # each worker reads its own files
        rng = np.random.default_rng((self.seed, self.epoch, wid))
        for start in range(0, len(mine), self.buffer_shards):
            arrays = _read(mine[start:start + self.buffer_shards])
            n = len(arrays["action_index"])
            if self.shuffle:                                      # reorder once; batches are then plain slices
                order = rng.permutation(n)
                arrays = {k: (v if k == "rules_rows" else v[order]) for k, v in arrays.items()}
            for b in range(0, n, self.batch_size):
                sel = slice(b, min(n, b + self.batch_size))
                if self.drop_last and sel.stop - sel.start < self.batch_size:
                    break
                yield _to_batch(arrays, sel)


def read_meta(folder: str | Path) -> dict[str, Any]:
    """The ``meta.json`` written next to the shards."""
    return json.loads((Path(folder) / "meta.json").read_text())
