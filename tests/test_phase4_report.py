"""scripts/phase4_report.py: the held-out score counts pairs (not games), file names follow kakuna_shards, and a missing
file is reported as MISSING instead of failing the report."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("phase4_report", ROOT / "scripts" / "phase4_report.py")
rep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rep)


def _row(pair, swap, k, winner, p2="RareCandy"):
    return {"p1": "MediumILS0", "p2": p2, "winner": winner, "error": False,
            "assignment": {"pair": pair, "swap": swap, "k": k}}


def test_kakuna_path_names():
    bench = Path("runs/bench")
    assert rep.kakuna_path(bench, "fin_fixed_final", "0") == bench / "kakuna_vs_b_fin_fixed_final_k0.jsonl"
    assert rep.kakuna_path(bench, "fin_v1_final", "all") == bench / "kakuna_vs_b_fin_v1_final_kall.jsonl"
    # held-out files carry the agent name as the prefix (kakuna_shards: <agent>_vs_b_<name>_<tag>.jsonl)
    assert rep.kakuna_path(bench, "fin_ho_mediumil_v1", "all", "MediumIL") == \
        bench / "mediumil_vs_b_fin_ho_mediumil_v1_kall.jsonl"


def test_solo_averages_the_two_games_of_each_pair(tmp_path):
    # pair 0: one win, one loss -> 0.5; pair 1: two wins -> 1.0; the pair mean is 0.75 (not the game mean 0.67)
    rows = [_row(0, 0, "0", "RareCandy"), _row(0, 1, "0", "MediumILS0"),
            _row(1, 0, "0", "RareCandy"), _row(1, 1, "0", "RareCandy")]
    p = tmp_path / "solo.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    m, ci, n = rep.solo(p)
    assert n == 2
    assert abs(m - 0.75) < 1e-9
    assert ci > 0


def test_missing_files_are_reported_not_raised(tmp_path):
    assert rep.paired(tmp_path / "a.jsonl", tmp_path / "b.jsonl").startswith("MISSING")
    assert rep.engine_line(tmp_path / "e.json") == "MISSING"
