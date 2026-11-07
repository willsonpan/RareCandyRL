"""Kakuna's sampler is seeded per client process (scripts/kakuna_shards.py client_seed). These tests pin the properties the
reproducibility fix relies on: the same arguments give the same seed, and no two client processes of one run share a seed
(two processes with one seed would replay the same random draws)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kakuna_shards import K_INDEX, client_seed  # noqa: E402


def test_same_arguments_same_seed():
    assert client_seed(7_900_000, "all", 200, 0) == client_seed(7_900_000, "all", 200, 0)


def test_distinct_across_shards_k_and_restarts():
    seeds = {client_seed(7_900_000, k, lo, r) for k in K_INDEX for lo in range(0, 400, 50) for r in range(4)}
    assert len(seeds) == len(K_INDEX) * 8 * 4


def test_changes_with_base():
    assert client_seed(1, "0", 0, 0) != client_seed(2, "0", 0, 0)
