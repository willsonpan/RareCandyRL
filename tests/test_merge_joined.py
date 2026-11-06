"""scripts/merge_joined.py: joined L7 arrays from several runs become one file; a game in two inputs is refused."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_joined import merge  # noqa: E402


def joined(path: Path, k: str, pairs, rows_per_game: int = 3) -> str:
    pair = np.repeat(np.asarray(pairs), rows_per_game)
    n = len(pair)
    np.savez_compressed(path, outcome=np.ones(n, dtype=np.float32), pair=pair.astype(np.int32),
                        swap=np.zeros(n, dtype=np.int8), k=np.array([k] * n), glob=np.zeros((n, 4), dtype=np.float32))
    return str(path)


def test_merge_concatenates_rows_in_order(tmp_path):
    a = joined(tmp_path / "a.npz", "kall", [0, 1])
    b = joined(tmp_path / "b.npz", "kall", [2])
    out = tmp_path / "m.npz"
    assert merge([a, b], str(out)) == 9
    with np.load(out) as z:
        assert z["pair"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_merge_refuses_a_game_that_is_in_two_inputs(tmp_path):
    a = joined(tmp_path / "a.npz", "kall", [0, 1])
    b = joined(tmp_path / "b.npz", "kall", [1, 2])
    with pytest.raises(SystemExit):
        merge([a, b], str(tmp_path / "m.npz"))


def test_merge_refuses_different_arrays(tmp_path):
    a = joined(tmp_path / "a.npz", "kall", [0])
    np.savez_compressed(tmp_path / "b.npz", outcome=np.zeros(3, dtype=np.float32))
    with pytest.raises(SystemExit):
        merge([a, str(tmp_path / "b.npz")], str(tmp_path / "m.npz"))
