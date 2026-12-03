"""Resuming an interrupted Kakuna shard run (scripts/kakuna_shards.py --resume): a preempted run keeps its finished games,
and the resumed shard starts at its first unfinished pair. The seeds are per absolute pair (base + 2 * pair + swap), so
a resumed shard plays the same rules, teams and seeds as the original run would have."""
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from kakuna_shards import _stop_on_term, first_missing, settings_fingerprint  # noqa: E402


def row(pair, swap, error=False):
    r = {"assignment": {"pair": pair, "swap": swap}, "winner": "p1"}
    if error:
        r["error"] = "dropped client"
    return r


def games(pairs):
    return [row(p, s) for p in pairs for s in (0, 1)]


def test_nothing_done_resumes_at_shard_start():
    assert first_missing([], 10, 20) == 10


def test_prefix_done_resumes_after_it():
    assert first_missing(games(range(10, 13)), 10, 20) == 13


def test_all_done_returns_hi():
    assert first_missing(games(range(10, 20)), 10, 20) == 20


def test_half_pair_is_not_complete():
    rows = games(range(10, 12)) + [row(12, 0)]
    assert first_missing(rows, 10, 20) == 12


def test_error_rows_do_not_count_as_done():
    rows = games(range(10, 12)) + [row(12, 0), row(12, 1, error=True)]
    assert first_missing(rows, 10, 20) == 12


def test_rows_outside_the_shard_are_ignored():
    rows = games(range(0, 10))                      # another shard's games
    assert first_missing(rows, 10, 20) == 10


def test_fingerprint_equal_for_same_arguments_and_different_for_other_spec():
    a = SimpleNamespace(agent="Kakuna", house="RareCandy", spec="adaptive:x", name="n", k="0", pairs=1500, start=0,
                        rules_seed=1, battle_seed_base=2, house_seed_base=3, kakuna_seed_base=4, rule_set="v1",
                        force_rule="")
    b = SimpleNamespace(**{**vars(a)})
    assert settings_fingerprint(a, 4) == settings_fingerprint(b, 4)
    b.spec = "other"
    assert settings_fingerprint(a, 4) != settings_fingerprint(b, 4)
    assert settings_fingerprint(a, 4) != settings_fingerprint(a, 5)     # the shard plan is part of the setup


def test_sigterm_handler_raises_keyboard_interrupt():
    with pytest.raises(KeyboardInterrupt):
        _stop_on_term(signal.SIGTERM, None)


def test_resume_flag_reaches_the_screen_job(monkeypatch):
    import recheck
    monkeypatch.setenv("RC_RESUME", "1")
    job = recheck.kakuna_job("a1screen", "a1screen_fixed", "adaptive:x", "fixed", 1500)
    assert "--resume" in job.argv
    monkeypatch.delenv("RC_RESUME")
    job = recheck.kakuna_job("a1screen", "a1screen_fixed", "adaptive:x", "fixed", 1500)
    assert "--resume" not in job.argv
