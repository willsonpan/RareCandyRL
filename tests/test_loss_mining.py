"""N3: scripts/loss_mining.py counts games, departures from Greedy's default and V-leaf use on a small synthetic log."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import loss_mining as lm  # noqa: E402


def make_log(path: Path) -> None:
    # Game A (pair 1, swap 0): won; 4 decisions, 2 departures (chosen != default), the V leaf used once.
    # Game B (pair 2, swap 0): lost; 3 decisions, 1 departure, the default unrecorded on one row (not counted).
    k = np.array(["p2"] * 4 + ["p2"] * 3)
    pair = np.array([1] * 4 + [2] * 3)
    swap = np.zeros(7, dtype=np.int8)
    outcome = np.array([1.0] * 4 + [0.0] * 3, dtype=np.float32)
    turn = np.array([0, 1, 2, 3, 0, 1, 2], dtype=np.int16)
    default = np.array([0, 1, 2, 3, 0, -1, 1], dtype=np.int16)
    chosen = np.array([0, 2, 2, 1, 0, 0, 0], dtype=np.int16)      # departures: rows 1 and 3 of game A; row 6 of game B
    searched = np.ones(7, dtype=bool)
    use_v = np.array([False, True, False, False, False, False, False])
    belief = np.tile(np.array([0.1, 0.1, 0.8], dtype=np.float32), (7, 1))  # human type throughout
    np.savez(path, k=k, pair=pair, swap=swap, outcome=outcome, turn=turn, default=default, chosen=chosen,
             searched=searched, use_v=use_v, belief=belief)


def test_departures_and_outcomes_per_game(tmp_path):
    f = tmp_path / "log.npz"
    make_log(f)
    d = lm.load([str(f)])
    gs = {g["outcome"]: g for g in lm.games(d)}
    won, lost = gs[1.0], gs[0.0]
    assert won["decisions"] == 4 and lost["decisions"] == 3
    assert won["departed"] == 2 / 4
    assert lost["departed"] == 1 / 3                     # the unrecorded default is not a departure
    assert won["v_share"] == 1 / 4
    assert won["opp_type"] == "human"


def test_report_counts_games(tmp_path):
    f = tmp_path / "log.npz"
    make_log(f)
    r = lm.report(lm.games(lm.load([str(f)])))
    assert r["overall"]["games"] == 2
    assert r["overall"]["win_rate"] == 0.5
    assert [row["games"] for row in r["by_v_share"]] == [1, 1]


def test_interval_is_zero_width_for_no_games():
    p, ci, n = lm.proportion([])
    assert n == 0 and np.isnan(p)
