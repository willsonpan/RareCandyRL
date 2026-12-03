"""scripts/step3.py: the opponent-model and set-inference retrain (step 3 of README section 16): the recording spec,
the seed blocks, the collection arguments, linking the records, the task order and markers, and the promotion gate."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("step3", ROOT / "scripts" / "step3.py")
step3 = importlib.util.module_from_spec(_spec)
sys.modules["step3"] = step3
_spec.loader.exec_module(step3)


def test_frozen_spec_matches_the_recheck_driver():
    rspec = importlib.util.spec_from_file_location("recheck_for_step3", ROOT / "scripts" / "recheck.py")
    recheck = importlib.util.module_from_spec(rspec)
    sys.modules["recheck_for_step3"] = recheck
    rspec.loader.exec_module(recheck)
    assert step3.FROZEN_SPEC == recheck.FROZEN_SPEC


def test_record_spec_wraps_the_frozen_bot_as_house():
    from battle_bot.opp_record import parse_spec
    source, opts, house = parse_spec(step3.record_spec(Path("data/probe/s3/rec_kakuna_k0")))
    assert source == "kakuna" and opts["out"] == "data/probe/s3/rec_kakuna_k0"
    assert house == step3.FROZEN_SPEC


def test_training_seeds_are_disjoint_from_the_benchmark_and_the_engine_block():
    kakuna = step3.SEEDS
    bench_defaults = {"rules": 7_770_000, "battle": 7_800_000, "house": 7_850_000, "kakuna": 7_900_000}
    engine_block = {"rules": 8_100_000, "battle": 8_190_000}
    for key, value in kakuna.items():
        assert value != bench_defaults[key]
    assert kakuna["rules"] != engine_block["rules"] and kakuna["battle"] != engine_block["battle"]


def test_kakuna_collection_arguments():
    (step,) = step3.collect_steps("kakuna_k0")
    a = step.argv
    assert a[a.index("--k") + 1] == "0" and a[a.index("--rule-set") + 1] == "v1"
    assert a[a.index("--pairs") + 1] == "400"
    assert a[a.index("--rules-seed") + 1] == str(step3.SEEDS["rules"])
    assert a[a.index("--bench") + 1] == str(step3.BENCH)
    assert a[a.index("--spec") + 1] == step3.record_spec(step3.REC_KAKUNA["k0"])
    (kall,) = step3.collect_steps("kakuna_kall")
    assert kall.argv[kall.argv.index("--rule-set") + 1] == "v2"


def test_engine_collection_arguments():
    (step,) = step3.collect_steps("engine")
    a = step.argv
    assert a[a.index("--heuristic-pairs") + 1] == "50" and a[a.index("--styles") + 1] == "200"
    assert a[a.index("--heldout-styles") + 1] == "20"
    assert a[a.index("--out-dir") + 1] == str(step3.REC_ENGINE)


def test_train_uses_new_output_names_and_compares_with_opp_v2():
    (step,) = step3.train_steps()
    a = step.argv
    assert a[a.index("--compare-ckpt") + 1] == str(step3.OPP_OLD)
    assert "--no-hints" in a and a[a.index("--out") + 1] == str(step3.OPP_OUT)
    assert step3.OPP_NEW != step3.OPP_OLD                       # opp_v2 is never overwritten here


def test_tasks_and_markers():
    assert len(step3.TASKS) == 4                                # the set-inference retrain is deferred
    assert [t for t in step3.TASKS if t[0] == "collect"] == [("collect", "engine"), ("collect", "kakuna_k0"),
                                                              ("collect", "kakuna_kall")]
    markers = step3.collect_markers()
    assert len(markers) == len(set(markers)) == 3
    assert not hasattr(step3, "infer_steps")


def test_training_refuses_to_run_before_collection(tmp_path):
    calls = []
    code = step3.run_task(3, root=tmp_path, runner=lambda argv, cwd: calls.append(argv) or type("R", (), {"returncode": 0})())
    assert code == 2 and calls == []


def test_completed_steps_are_skipped(tmp_path):
    (tmp_path / step3.DONE).mkdir(parents=True)
    (tmp_path / step3.DONE / "collect_engine").write_text("ok\n")
    calls = []

    class R:
        returncode = 0

    def runner(argv, cwd):
        calls.append(argv)
        return R()

    assert step3.run_task(0, root=tmp_path, runner=runner) == 0
    assert calls == []


def test_a_failed_step_stops_the_task(tmp_path):
    class R:
        returncode = 5

    code = step3.run_task(0, root=tmp_path, runner=lambda argv, cwd: R())
    assert code == 5
    assert not (tmp_path / step3.DONE / "collect_engine").exists()


def test_link_records_gathers_every_folder_with_unique_names(tmp_path):
    for folder, names in [(step3.REC_ENGINE, ["greedy.1.rec", "style3.2.rec"]),
                          (step3.REC_KAKUNA["k0"], ["kakuna.1.rec"]), (step3.REC_KAKUNA["kall"], ["kakuna.1.rec"])]:
        (tmp_path / folder).mkdir(parents=True)
        for n in names:
            (tmp_path / folder / n).write_text("x")
    assert step3.link_records(root=tmp_path) == 4
    linked = sorted(os.listdir(tmp_path / step3.REC_ALL))
    assert linked == ["engine__greedy.1.rec", "engine__style3.2.rec", "kakuna_k0__kakuna.1.rec",
                      "kakuna_kall__kakuna.1.rec"]


def test_partial_collection_is_removed_before_it_is_collected_again(tmp_path):
    folder = tmp_path / step3.REC_ENGINE
    folder.mkdir(parents=True)
    (folder / "half.1.rec").write_text("x")
    step3._clean_partial(step3.REC_ENGINE, "collect_engine", tmp_path)
    assert not folder.exists()


def test_gate_passes_only_when_both_groups_match_or_beat_opp_v2(tmp_path):
    out = tmp_path / step3.OPP_OUT
    out.mkdir(parents=True)

    def write(new_held, new_kak):
        metrics = {"groups": {"heldout_styles": {"top1": new_held, "games": 80},
                              "kakuna": {"top1": new_kak, "games": 800}},
                   "compare": {"top1": {"heldout_styles": 0.45, "kakuna": 0.45}}}
        (out / "metrics.json").write_text(json.dumps(metrics))
        return "\n".join(step3.gate_lines(root=tmp_path))

    assert "gate: PASSED" in write(0.50, 0.46)
    text = write(0.50, 0.40)
    assert "gate: FAILED" in text and "kakuna top move: new 40.0% vs opp_v2 45.0% (FAIL" in text


def test_report_says_not_trained_before_training(tmp_path):
    assert step3.gate_lines(root=tmp_path) == ["opponent model: not trained yet"]


def test_set_inference_is_reported_as_deferred(tmp_path):
    out = tmp_path / step3.OPP_OUT
    out.mkdir(parents=True)
    (out / "metrics.json").write_text(json.dumps({"groups": {}, "compare": {"top1": {}}}))
    assert any("set-inference model: deferred" in x for x in step3.gate_lines(root=tmp_path))
