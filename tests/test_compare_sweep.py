"""battle_bot.compare_sweep: the paired table of several search_eval results against one baseline."""

import json

import pytest

from battle_bot.compare_sweep import describe, load, rows


def _result(scores, value="", **cfg):
    """A search_eval-shaped result: ``scores`` is one score per game, games 0..n-1 all on side 0."""
    return {"win_rate": sum(1.0 for s in scores if s == 1.0) / len(scores), "games": len(scores), "value": value,
            "config": {"min_gap": 0.03, "min_z": 0.0, "rollouts": 4, "depth": 2, "skip_gap": 80.0, "max_turn": 100,
                       **cfg},
            "per_game": [{"seed": i, "side": 0, "score": s} for i, s in enumerate(scores)]}


def test_rows_sort_by_paired_difference_and_label_the_judge():
    results = {
        "base": _result([1.0, 1.0, 0.0, 0.0]),
        "worse": _result([0.0, 1.0, 0.0, 0.0], value="v.npz", min_z=1.5),
        "better": _result([1.0, 1.0, 1.0, 0.0], value="v.npz"),
    }
    table = rows(results, "base")
    assert [r["name"] for r in table] == ["better", "worse", "base"]        # best first, the baseline last
    assert table[0]["diff"] == pytest.approx(0.25) and table[1]["diff"] == pytest.approx(-0.25)
    assert table[-1]["diff"] is None and table[-1]["verdict"] is None      # the baseline is not compared to itself
    assert [r["judge"] for r in table] == ["learned", "learned", "HP rule"]
    assert table[1]["min_z"] == 1.5
    text = describe(table, "base")
    assert "better" in text and "baseline" in text and "+25.0%" in text


def test_load_skips_results_without_games_and_honours_the_name_filter(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(_result([1.0, 0.0])))
    (tmp_path / "b.json").write_text(json.dumps(_result([1.0, 1.0])))
    (tmp_path / "metrics.json").write_text(json.dumps({"log_loss": 0.5}))   # no per_game: not an arm
    (tmp_path / "broken.json").write_text("{not json")
    assert sorted(load(tmp_path, None)) == ["a", "b"]
    assert sorted(load(tmp_path, ["b"])) == ["b"]
