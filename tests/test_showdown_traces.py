"""Showdown parity without Node: replay battles that matched Showdown at every decision.

``tests/fixtures/showdown_traces/*.json.gz`` hold cases recorded by the differential harness
(``tests/showdown_differential/run.py --record``, labeled RNG, strict comparison): the teams, every choice and a hash
of the engine's compared state at each decision, taken while the engine matched the pinned Showdown. If an engine
change moves any of these trajectories, the engine no longer reproduces a Showdown-verified battle; re-run the case
against Showdown (the failure message has the command) to see whether Showdown agrees with the new behaviour, then
re-record the traces (README of the harness).
"""

import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRACES = sorted((ROOT / "tests" / "fixtures" / "showdown_traces").glob("*.json.gz"))
sys.path.insert(0, str(ROOT / "tests" / "showdown_differential"))

from run import replay_trace  # noqa: E402


def _cases():
    for path in TRACES:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for rec in json.load(f):
                yield pytest.param(rec, id=f"{rec['format']}-{rec['id']}")


CASES = list(_cases())


def test_traces_exist():
    assert CASES, "no recorded traces in tests/fixtures/showdown_traces"


@pytest.mark.parametrize("rec", CASES)
def test_engine_reproduces_showdown_verified_battle(rec):
    where = replay_trace(rec)
    policy = "mix" if rec["policies"][0] != rec["policies"][1] else rec["policies"][0]
    assert where is None, (
        f"{rec['format']} case {rec['id']}: the engine left a Showdown-verified trajectory at {where}. Check it against "
        f"Showdown: bash scripts/parity_docker.sh diff --strict --rng {rec['rng']} --policy {policy} "
        f"--format {rec['format']} --replay {rec['id']} (add --teams-from with a recorded run's --out file for "
        f"--coverage cases)")
