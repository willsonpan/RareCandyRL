"""Control variate for paired comparisons (battle_bot/control_variate.py; the research summary in README.md, idea 8)."""
import os

import pytest

from battle_bot.control_variate import control_variate, pregame_gap, team_strength


def test_centred_covariate_keeps_the_mean():
    diffs = [1.0, 0.0, 2.0, -1.0, 3.0, 0.5]
    xs = [0.2, -0.4, 0.9, -1.1, 1.3, 0.0]
    c = control_variate(diffs, xs)
    assert c["adj_diff"] == pytest.approx(c["diff"])


def test_strongly_related_covariate_shrinks_the_interval():
    xs = [float(i) for i in range(40)]
    diffs = [2.0 * x + ((-1) ** i) * 0.5 for i, x in enumerate(xs)]     # d = 2x + small noise
    c = control_variate(diffs, xs)
    assert c["slope"] == pytest.approx(2.0, abs=0.05)
    assert c["adj_ci95"] < c["ci95"]
    assert 0.9 < c["r2"] <= 1.0


def test_unrelated_covariate_changes_nothing():
    diffs = [1.0, -1.0, 1.0, -1.0, 2.0, -2.0]
    xs = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]                                  # constant: no variance to explain
    c = control_variate(diffs, xs)
    assert c["slope"] == 0.0
    assert c["adj_ci95"] == pytest.approx(c["ci95"])
    assert c["r2"] == pytest.approx(0.0)


def test_sign_of_covariate_does_not_matter():
    diffs = [0.3, 1.2, -0.4, 2.1, 0.8, -0.2, 1.5]
    xs = [1.0, 2.0, -1.0, 3.0, 0.5, -0.5, 2.5]
    a = control_variate(diffs, xs)
    b = control_variate(diffs, [-x for x in xs])
    assert a["adj_diff"] == pytest.approx(b["adj_diff"])
    assert a["adj_ci95"] == pytest.approx(b["adj_ci95"])


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        control_variate([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        control_variate([1.0, 2.0], [1.0, 2.0])


def test_team_gap_uses_both_teams_and_is_antisymmetric():
    from engine import Dex
    dex = Dex.load()
    t1 = ["celebi", "salamence", "suicune", "jirachi", "tyranitar", "vaporeon"]
    t2 = ["salamence", "tyranitar", "celebi", "jynx", "forretress", "entei"]
    assert team_strength(t1, dex) == pytest.approx(sum(sum(dex.species[s].base_stats.values()) for s in t1) / 6)
    rec = {"species": [t1, t2]}
    flip = {"species": [t2, t1]}
    assert pregame_gap(rec, dex) == pytest.approx(-pregame_gap(flip, dex))


BENCH = "runs/bench/kakuna_vs_b_p2v2_adaptive_kall.jsonl"


@pytest.mark.skipif(not os.path.exists(BENCH), reason="needs the local bench files")
def test_paired_compare_cv_runs_on_real_records():
    import importlib.util
    spec = importlib.util.spec_from_file_location("paired_compare", "scripts/paired_compare.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    compare_cv = pc.compare_cv
    c = compare_cv(BENCH, "runs/bench/kakuna_vs_b_p3ctl_k0.jsonl", "p2")
    # the k=all file and the k=0 file share no pairs, so the comparison refuses rather than inventing one
    assert c is None
    same = compare_cv(BENCH, BENCH, "p2")
    assert same is not None and same["diff"] == pytest.approx(0.0) and same["adj_diff"] == pytest.approx(0.0)
