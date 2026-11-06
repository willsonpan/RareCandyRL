"""scripts/paired_compare.py: which seat is "ours". Kakuna runs have our bot in p2; engine files may have RareCandy in p1."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import paired_compare as pc  # noqa: E402


def _row(path, pair, swap, winner, p1, p2):
    rec = {"assignment": {"k": "0", "pair": pair, "swap": swap}, "winner": winner, "p1": p1, "p2": p2}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _engine_file(path, rc_wins):
    """RareCandy in p1; two pairs, both games of each pair decided by rc_wins(pair, swap)."""
    for pair in (0, 1):
        for swap in (0, 1):
            winner = "RareCandy" if rc_wins(pair, swap) else "Greedy"
            _row(path, pair, swap, winner, "RareCandy", "Greedy")


def test_default_seat_is_p2_and_scores_the_other_side(tmp_path):
    f = tmp_path / "kakuna.jsonl"
    for pair in (0, 1):
        for swap in (0, 1):
            _row(f, pair, swap, "RareCandy", "Kakuna", "RareCandy")  # RareCandy in p2 wins every game
    scores = pc.load(str(f))
    assert set(scores.values()) == {1.0}


def test_our_seat_p1_scores_the_p1_bot(tmp_path):
    f = tmp_path / "engine.jsonl"
    _engine_file(f, lambda pair, swap: True)  # RareCandy (p1) wins every game
    assert set(pc.load(str(f), "p1").values()) == {1.0}
    assert set(pc.load(str(f), "p2").values()) == {0.0}  # seat p2 is Greedy: it loses


def test_engine_comparison_sign_with_our_seat_p1(tmp_path):
    new, old = tmp_path / "new.jsonl", tmp_path / "old.jsonl"
    _engine_file(new, lambda pair, swap: True)                   # RareCandy wins all four games
    _engine_file(old, lambda pair, swap: (pair + swap) % 2 == 0)  # RareCandy wins half
    r = pc.compare(pc.load(str(new), "p1"), pc.load(str(old), "p1"))
    assert r["pairs"] == 2 and r["diff"] > 0      # new is better for RareCandy, as reported with --our-seat p1
    r2 = pc.compare(pc.load(str(new), "p2"), pc.load(str(old), "p2"))
    assert r2["diff"] < 0                         # the same files read as p2 (Greedy's side) go the other way
