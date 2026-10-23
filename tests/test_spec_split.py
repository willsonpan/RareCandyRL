"""Bot specs with Windows paths: the drive letter's colon is part of the path, not the spec separator. And the belief
log reader takes both the merged belief.jsonl and the per-process shards belief.jsonl.<pid>."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from battle_bot.spec_split import split_spec

ROOT = Path(__file__).resolve().parents[1]


def test_split_spec_plain_specs():
    assert split_spec("sharp") == ("sharp", "", "")
    assert split_spec("sharp:checkpoints/vq100k.pt") == ("sharp", ":", "checkpoints/vq100k.pt")
    assert split_spec("sharp_d1@min_gap=0.01") == ("sharp_d1@min_gap=0.01", "", "")


@pytest.mark.parametrize("path", [r"C:\models\opp.pt", "C:/models/opp.pt"])
def test_split_spec_keeps_a_drive_letter(path):
    assert split_spec(f"sharp:{path}") == ("sharp", ":", path)
    assert split_spec(f"adaptive@model={path},model_all=1:fast") == (f"adaptive@model={path},model_all=1", ":", "fast")


def test_learned_spec_with_a_windows_path_and_a_temperature():
    pytest.importorskip("torch")
    from battle_bot.opp_model import parse_learned_spec
    assert parse_learned_spec(r"learned@temp=0:C:\models\opp.pt") == (r"C:\models\opp.pt", 0.0)
    assert parse_learned_spec("learned:checkpoints/opp.pt") == ("checkpoints/opp.pt", 1.0)


def test_record_spec_with_a_windows_house_spec():
    from battle_bot.opp_record import parse_spec
    source, opts, inner = parse_spec(r"record@source=kakuna:sharp:C:\models\vq.pt")
    assert (source, inner) == ("kakuna", r"sharp:C:\models\vq.pt")


def test_adaptive_spec_with_a_windows_model_path():
    pytest.importorskip("torch")
    from battle_bot.adaptive import parse_spec
    acfg, scfg = parse_spec(r"adaptive@model=C:\models\opp.pt,belief_worlds=2:fast")
    assert acfg.model == r"C:\models\opp.pt" and acfg.belief_worlds == 2


def _belief_report():
    spec = importlib.util.spec_from_file_location("belief_report", ROOT / "scripts" / "belief_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path: Path, games: list[int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps({"game": f"g{g}", "types": ["greedy", "maxdamage"], "w": [0.5, 0.5],
                                "decisions": 1, "v_decisions": 0}) + "\n")


def test_belief_report_reads_shards_and_the_merged_file(tmp_path):
    br = _belief_report()
    prefix = tmp_path / "belief.jsonl"
    _rows(Path(f"{prefix}.101"), [1, 2])                     # per-process shards, as RARECANDY_BELIEF_LOG writes them
    _rows(Path(f"{prefix}.102"), [3])
    assert sorted(br.load(str(prefix))) == ["g1", "g2", "g3"]
    _rows(prefix, [4])                                       # a merged file next to the shards: both are read
    assert sorted(br.load(str(prefix))) == ["g1", "g2", "g3", "g4"]
