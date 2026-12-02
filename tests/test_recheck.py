"""scripts/recheck.py: the re-check plan (steps 0-2 of README section 16): the two bot specs, the job arguments,
skipping complete jobs, the scores and pairing of the report, and the PACE task map."""
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("recheck", ROOT / "scripts" / "recheck.py")
recheck = importlib.util.module_from_spec(_spec)
sys.modules["recheck"] = recheck          # dataclasses look the module up by name while it is being executed
_spec.loader.exec_module(recheck)


def _rows(path: Path, pairs):
    """Bench rows for (pair, swap, winner) triples, in the shape kakuna_shards writes."""
    with path.open("w", encoding="utf-8") as f:
        for pair, swap, winner in pairs:
            f.write(json.dumps({"winner": winner, "error": False, "assignment": {"pair": pair, "swap": swap}}) + "\n")


def test_frozen_and_hp_leaf_specs_differ_only_by_the_value_network():
    from battle_bot.adaptive import parse_spec
    fa, fs = parse_spec(recheck.FROZEN_SPEC)
    ha, hs = parse_spec(recheck.HP_LEAF_SPEC)
    assert fa == ha                                              # same opponent model and belief settings
    assert fs.vq_path == "checkpoints/vq100k.pt" and hs.vq_path == ""
    assert dataclasses.replace(fs, vq_path="") == hs             # nothing else differs
    assert fs.rollout_switches == "forced"                        # the frozen search settings


def test_frozen_spec_uses_the_frozen_opponent_model():
    from battle_bot.adaptive import parse_spec
    acfg, _ = parse_spec(recheck.FROZEN_SPEC)
    assert acfg.model == "checkpoints/opp_v2.pt" and acfg.v2_path == ""


def test_kakuna_jobs_carry_the_block_rules_pairs_and_output(monkeypatch):
    monkeypatch.delenv("RC_PORT_BASE", raising=False)
    jobs = recheck.kakuna_jobs("frozen", recheck.FROZEN_SPEC, pairs=400, blocks=("fixed", "v1", "v2"))
    assert [j.name for j in jobs] == ["recheck_frozen_fixed", "recheck_frozen_v1", "recheck_frozen_v2"]
    assert [j.name for j in recheck.jobs_for("frozen")] == ["recheck_frozen_fixed", "recheck_frozen_v1"]
    fixed, v1, v2 = jobs
    assert fixed.argv[fixed.argv.index("--k") + 1] == "0"
    assert fixed.argv[fixed.argv.index("--rule-set") + 1] == "v1"
    assert v1.argv[v1.argv.index("--k") + 1] == "all" and v2.argv[v2.argv.index("--rule-set") + 1] == "v2"
    assert all(j.argv[j.argv.index("--pairs") + 1] == "400" for j in jobs)
    assert all(j.argv[j.argv.index("--spec") + 1] == recheck.FROZEN_SPEC for j in jobs)
    assert fixed.output == Path("runs/bench/kakuna_vs_b_recheck_frozen_fixed_k0.jsonl")
    assert v1.output == Path("runs/bench/kakuna_vs_b_recheck_frozen_v1_kall.jsonl")
    assert fixed.rows == 800                                     # 2 games per pair


def test_port_base_is_passed_on_pace(monkeypatch):
    monkeypatch.setenv("RC_PORT_BASE", "7300")
    (job,) = recheck.kakuna_jobs("hpleaf", recheck.HP_LEAF_SPEC, pairs=10, blocks=("fixed",))
    assert job.argv[job.argv.index("--port-base") + 1] == "7300"


def test_hp_leaf_jobs_use_the_hp_spec_and_their_own_names():
    (job,) = recheck.jobs_for("hpleaf", "fixed")
    assert job.argv[job.argv.index("--spec") + 1] == recheck.HP_LEAF_SPEC
    assert job.name == "recheck_hpleaf_fixed"
    assert job.output.name == "kakuna_vs_b_recheck_hpleaf_fixed_k0.jsonl"


def test_sanity_and_team_jobs_write_json_and_use_the_right_pilots():
    s = recheck.sanity_jobs(games=50)
    assert [j.output.name for j in s] == ["sanity_fixed.json", "sanity_random.json"]
    assert "--random-rules" in s[1].argv and "--random-rules" not in s[0].argv
    assert s[0].argv[s[0].argv.index("-n") + 1] == "50"
    t = recheck.team_jobs(games=400)
    assert [j.name for j in t] == ["team_greedy", "team_search"]
    greedy, search = t
    assert greedy.argv[greedy.argv.index("--our-policy") + 1] == "greedy"
    assert search.argv[search.argv.index("--our-policy") + 1] == recheck.SEARCH_PILOT
    assert all(j.argv[j.argv.index("--model") + 1] == recheck.TEAM_MODEL for j in t)
    assert all(j.argv[j.argv.index("--arms") + 1] == "model,random" for j in t)


def test_bad_block_for_a_step_is_rejected():
    with pytest.raises(ValueError):
        recheck.jobs_for("frozen", "greedy")
    with pytest.raises(ValueError):
        recheck.jobs_for("team", "fixed")
    with pytest.raises(ValueError):
        recheck.jobs_for("nonsense")


def test_a_complete_bench_file_is_done_and_a_short_one_is_not(tmp_path):
    (job,) = recheck.kakuna_jobs("frozen", recheck.FROZEN_SPEC, pairs=2, blocks=("fixed",))
    out = tmp_path / job.output
    out.parent.mkdir(parents=True)
    _rows(out, [(0, 0, "RareCandy"), (0, 1, "Kakuna")])
    assert not job.done(tmp_path)                                # 2 rows of 4
    _rows(out, [(0, 0, "RareCandy"), (0, 1, "Kakuna"), (1, 0, None), (1, 1, "RareCandy")])
    assert job.done(tmp_path)


def test_run_skips_complete_jobs_and_stops_at_the_first_failure(tmp_path):
    done_job, todo_job = recheck.team_jobs(games=2, pilots=("greedy", "search"))
    later = recheck.sanity_jobs(games=2)[0]
    (tmp_path / done_job.output).parent.mkdir(parents=True)
    (tmp_path / done_job.output).write_text("{}")
    calls = []

    class Result:
        def __init__(self, code):
            self.returncode = code

    def runner(argv, cwd, env=None):
        calls.append(argv)
        return Result(3)

    code = recheck.run_jobs([done_job, todo_job, later], runner=runner, root=tmp_path)
    assert code == 3
    assert len(calls) == 1 and calls[0] == list(todo_job.argv)  # the complete job was not rerun, the later one not started


def test_pair_scores_pair_both_seats_and_score_ties_and_errors(tmp_path):
    p = tmp_path / "b.jsonl"
    _rows(p, [(0, 0, "RareCandy"), (0, 1, "RareCandy"), (1, 0, None), (1, 1, "Kakuna"), (2, 0, "Kakuna")])
    with p.open("a") as f:
        f.write(json.dumps({"winner": "Kakuna", "error": True, "assignment": {"pair": 2, "swap": 1}}) + "\n")
    scores = recheck.pair_scores(p)
    assert scores == {0: 1.0, 1: 0.25}                           # pair 2 has one game only: dropped


def test_paired_difference_is_over_shared_pairs(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _rows(a, [(0, 0, "RareCandy"), (0, 1, "RareCandy"), (1, 0, "Kakuna"), (1, 1, "Kakuna")])
    _rows(b, [(0, 0, "Kakuna"), (0, 1, "Kakuna"), (1, 0, "Kakuna"), (1, 1, "Kakuna")])
    mean, ci, n = recheck.paired_difference(a, b)
    assert n == 2 and mean == pytest.approx(0.5) and ci > 0      # pair 0: 1 vs 0, pair 1: 0 vs 0


def test_mean_ci_of_one_pair_has_no_interval():
    mean, ci = recheck.mean_ci([0.5])
    assert mean == 0.5 and ci != ci                              # NaN


def test_task_map_covers_every_step_and_block_once():
    assert len(recheck.TASKS) == 7
    assert [t for t in recheck.TASKS if t[0] == "sanity"] == [("sanity", None)]
    assert sorted(t for t in recheck.TASKS if t[0] == "frozen") == [("frozen", "fixed"), ("frozen", "v1")]
    assert sorted(t for t in recheck.TASKS if t[0] == "hpleaf") == [("hpleaf", "fixed"), ("hpleaf", "v1")]
    assert sorted(t for t in recheck.TASKS if t[0] == "team") == [("team", "greedy"), ("team", "search")]
    for i in range(len(recheck.TASKS)):
        assert recheck.task_jobs(i)
    with pytest.raises(ValueError):
        recheck.task_jobs(len(recheck.TASKS))


def test_pace_array_matches_the_task_map():
    slurm = (ROOT / "pace" / "recheck.slurm").read_text(encoding="utf-8")
    assert f"#SBATCH --array=0-{len(recheck.TASKS) - 1}" in slurm
    assert 'run --task "$SLURM_ARRAY_TASK_ID"' in slurm


def test_report_says_unfinished_when_nothing_has_run(tmp_path):
    lines = recheck.report_lines(root=tmp_path)
    assert any("frozen vs Kakuna, fixed: not finished" in x for x in lines)
    assert any("team model vs random teams, greedy pilot: not finished" in x for x in lines)


def test_report_states_the_team_gap_as_points_with_both_rates(tmp_path):
    (tmp_path / "runs/recheck").mkdir(parents=True)
    summary = {"model": {"mean": 0.786}, "random": {"mean": 0.505}, "model-random": {"mean": 0.281, "ci": 0.05}}
    (tmp_path / "runs/recheck/team_greedy.json").write_text(json.dumps({"summary": summary}))
    line = next(x for x in recheck.report_lines(root=tmp_path) if "team model vs random teams, greedy pilot" in x)
    assert "gap +28.1 points" in line and "model 78.6% vs random 50.5%" in line


def test_report_shows_the_ablation_as_not_finished_even_without_the_frozen_file(tmp_path):
    lines = recheck.report_lines(root=tmp_path)
    assert any("value network ablation, fixed: HP-rule leaf not finished" in x for x in lines)


def test_ablation_jobs_are_1500_pairs_with_both_arms_and_the_hp_spec():
    frozen = recheck.ablation_jobs("frozen", "fixed")[0]
    hp = recheck.ablation_jobs("hpleaf", "fixed")[0]
    assert frozen.rows == hp.rows == 3000
    assert frozen.argv[frozen.argv.index("--pairs") + 1] == "1500"
    assert frozen.argv[frozen.argv.index("--spec") + 1] == recheck.FROZEN_SPEC
    assert hp.argv[hp.argv.index("--spec") + 1] == recheck.HP_LEAF_SPEC
    assert frozen.output.name == "kakuna_vs_b_ablation1500_frozen_fixed_k0.jsonl"
    assert recheck.ablation_jobs("frozen", "v1")[0].output.name == "kakuna_vs_b_ablation1500_frozen_v1_kall.jsonl"


def test_ablation_tasks_cover_both_arms_and_blocks_once():
    assert sorted(recheck.ABLATION_TASKS) == sorted((a, b) for a in ("frozen", "hpleaf") for b in ("fixed", "v1"))
    for i in range(len(recheck.ABLATION_TASKS)):
        assert recheck.ablation_task_jobs(i)[0].rows == 3000
    with pytest.raises(ValueError):
        recheck.ablation_task_jobs(len(recheck.ABLATION_TASKS))
    with pytest.raises(ValueError):
        recheck.ablation_jobs("nonsense", "fixed")


def test_ablation_step_defaults_to_1500_pairs_and_other_steps_to_400():
    assert len(recheck.jobs_for("ablation", "fixed", pairs=1500)) == 2
    assert recheck._pairs(type("A", (), {"pairs": None, "step": "ablation"})()) == 1500
    assert recheck._pairs(type("A", (), {"pairs": None, "step": "frozen"})()) == 400
    assert recheck._pairs(type("A", (), {"pairs": 50, "step": "ablation"})()) == 50


def test_ablation_report_is_paired_and_says_not_finished(tmp_path):
    lines = recheck.report_lines(root=tmp_path)
    assert any("ablation, 1500 pairs, fixed: not finished" in x for x in lines)
    b = tmp_path / "runs/bench"
    b.mkdir(parents=True)
    _rows(b / "kakuna_vs_b_ablation1500_frozen_fixed_k0.jsonl", [(0, 0, "RareCandy"), (0, 1, "RareCandy")])
    _rows(b / "kakuna_vs_b_ablation1500_hpleaf_fixed_k0.jsonl", [(0, 0, "Kakuna"), (0, 1, "Kakuna")])
    line = next(x for x in recheck.report_lines(root=tmp_path) if "ablation, 1500 pairs, fixed" in x)
    assert "frozen - HP-rule leaf = +100.0" in line and "over 1 pairs" in line


def test_ablation_task_runs_1500_pairs_even_without_a_step_name():
    args = type("A", (), {"pairs": None, "step": None, "ablation_task": 2})()
    assert recheck._pairs(args) == 1500
    assert recheck.ablation_task_jobs(2, recheck._pairs(args))[0].rows == 3000


def test_opp3_spec_is_the_frozen_search_with_only_the_opponent_model_changed():
    from battle_bot.adaptive import parse_spec
    _, fs = parse_spec(recheck.FROZEN_SPEC)
    _, ns = parse_spec(recheck.OPP3_SPEC)
    assert fs == ns                                              # same search and value network
    na, _ = parse_spec(recheck.OPP3_SPEC)
    assert na.model == "runs/s3/opp/opp_model.pt"


def test_opp3_tasks_run_1500_pairs_and_refuse_a_missing_model(tmp_path, monkeypatch):
    job = recheck.opp3_task_jobs(0)[0]
    assert job.name == "ablation1500_opp3_fixed" and job.rows == 3000
    assert job.argv[job.argv.index("--spec") + 1] == recheck.OPP3_SPEC
    assert recheck.opp3_task_jobs(1)[0].output.name == "kakuna_vs_b_ablation1500_opp3_v1_kall.jsonl"
    with pytest.raises(ValueError):
        recheck.opp3_task_jobs(len(recheck.OPP3_TASKS))
    monkeypatch.setattr(recheck, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        recheck.opp3_task_jobs(0)


def test_opp3_report_is_paired_against_the_frozen_ablation(tmp_path):
    b = tmp_path / "runs/bench"
    b.mkdir(parents=True)
    _rows(b / "kakuna_vs_b_ablation1500_opp3_v1_kall.jsonl", [(0, 0, "RareCandy"), (0, 1, "RareCandy")])
    _rows(b / "kakuna_vs_b_ablation1500_frozen_v1_kall.jsonl", [(0, 0, "Kakuna"), (0, 1, "Kakuna")])
    lines = recheck.report_lines(root=tmp_path)
    assert any("retrained opponent model, 1500 pairs, v1: opp_v3 - opp_v2 = +100.0" in x for x in lines)
    assert any("retrained opponent model, 1500 pairs, fixed: not finished" in x for x in lines)


def test_a1_jobs_cover_the_decision_test_and_the_head_to_heads():
    jobs = recheck.a1_jobs()
    names = [j.name for j in jobs]
    assert names == ["a1v2_decisions", "a1v2_greedy_lt_vs_maxdamage", "a1v2_greedy_lt_vs_greedy",
                     "a1v2_greedy_lt_vs_random", "a1v2_greedy_vs_maxdamage", "a1v2_greedy_vs_random"]
    h = jobs[1]
    assert h.argv[h.argv.index("--a") + 1] == "greedy_lt" and h.argv[h.argv.index("--b") + 1] == "maxdamage"
    assert h.argv[h.argv.index("--random-rules-share") + 1] == "0.5"
    assert all(j.output.suffix == ".json" for j in jobs)


def test_a1_report_applies_both_criteria(tmp_path):
    rec = tmp_path / "runs/recheck"
    rec.mkdir(parents=True)
    def h2h(name, score):
        (rec / f"{name}.json").write_text(json.dumps({"summary": {"score": score, "ci": 0.01, "pairs": 1000}}))
    h2h("a1v2_greedy_lt_vs_maxdamage", 0.70)
    h2h("a1v2_greedy_vs_maxdamage", 0.69)
    h2h("a1v2_greedy_lt_vs_random", 0.97)
    h2h("a1v2_greedy_vs_random", 0.97)
    lines = recheck.report_lines(root=tmp_path)
    assert any("criterion 1" in x and "PASS" in x for x in lines)
    assert any("criterion 2" in x and "PASS" in x for x in lines)


def test_plan_prints_the_environment_prefix(capsys):
    recheck.main(["plan", "--step", "a1screen", "--block", "fixed"])
    out = capsys.readouterr().out
    assert "kakuna_shards.py" in out and "base_mode=greedy_lt" in out


def test_a1_reports_the_plain_greedy_baseline_against_random(tmp_path):
    rec = tmp_path / "runs/recheck"
    rec.mkdir(parents=True)
    for name, score in [("a1v2_greedy_lt_vs_random", 0.931), ("a1v2_greedy_vs_random", 0.926)]:
        (rec / f"{name}.json").write_text(json.dumps({"summary": {"score": score, "ci": 0.01, "pairs": 1000}}))
    lines = recheck.report_lines(root=tmp_path)
    assert any("criterion 2" in x and "PASS" in x and "+0.5 points" in x for x in lines)


def test_a1_screen_spec_changes_only_our_base_mode():
    from battle_bot.adaptive import parse_spec
    _, f = parse_spec(recheck.FROZEN_SPEC)
    _, n = parse_spec(recheck.A1_SCREEN_SPEC)
    assert n.base_mode == "greedy_lt" and f.base_mode == "greedy"
    assert dataclasses.replace(n, base_mode="greedy") == f


def test_a1_screen_jobs_are_1500_pairs_against_the_frozen_baseline_blocks():
    fixed, v1 = recheck.a1screen_task_jobs(0)[0], recheck.a1screen_task_jobs(1)[0]
    assert fixed.name == "a1screen_fixed" and v1.name == "a1screen_v1"
    assert fixed.rows == v1.rows == 3000
    assert fixed.argv[fixed.argv.index("--spec") + 1] == recheck.A1_SCREEN_SPEC
    assert fixed.output.name == "kakuna_vs_b_a1screen_fixed_k0.jsonl"
    assert v1.output.name == "kakuna_vs_b_a1screen_v1_kall.jsonl"


def test_a1_screen_report_pairs_with_the_frozen_ablation_and_applies_the_bar(tmp_path):
    b = tmp_path / "runs/bench"
    b.mkdir(parents=True)
    rows_frozen = [(i, sw, "Kakuna") for i in range(20) for sw in (0, 1)]
    rows_screen = [(i, sw, "RareCandy") for i in range(20) for sw in (0, 1)]    # +100 points: well above +3
    for block, suffix in [("fixed", "k0"), ("v1", "kall")]:
        _rows(b / f"kakuna_vs_b_ablation1500_frozen_{block}_{suffix}.jsonl", rows_frozen)
        _rows(b / f"kakuna_vs_b_a1screen_{block}_{suffix}.jsonl", rows_screen)
    lines = recheck.report_lines(root=tmp_path)
    assert any("A1 screen, 1500 pairs, fixed: greedy_lt - frozen = +100.0" in x for x in lines)
    assert any("A1 screen verdict: PASS" in x for x in lines)


def test_a1_screen_report_says_not_finished(tmp_path):
    lines = recheck.report_lines(root=tmp_path)
    assert "A1 screen, 1500 pairs, fixed: not finished" in lines


def test_r1_job_forces_the_rule_on_the_fixed_block_with_the_frozen_spec():
    (job,) = recheck.r1_jobs(1500)
    assert job.name == recheck.R1_NAME and job.rows == 3000
    assert job.output.name == "kakuna_vs_b_r1_fixed_k0.jsonl"
    i = job.argv.index("--force-rule")
    assert job.argv[i + 1] == "category_rule=by_move"
    assert job.argv[job.argv.index("--spec") + 1] == recheck.FROZEN_SPEC
    assert job.argv[job.argv.index("--k") + 1] == "0"


def test_r1_is_a_plan_step_with_1500_pairs_by_default():
    jobs = recheck.jobs_for("r1", None, 1500)
    assert [j.name for j in jobs] == [recheck.R1_NAME]


def test_r1_verdict_passes_only_at_plus_three_with_a_positive_lower_bound(tmp_path):
    ctl = tmp_path / recheck.BENCH / f"kakuna_vs_b_{recheck.ablation_name('frozen', 'fixed')}_k0.jsonl"
    r1 = tmp_path / recheck.BENCH / f"kakuna_vs_b_{recheck.R1_NAME}_k0.jsonl"
    ctl.parent.mkdir(parents=True, exist_ok=True)
    # 10 pairs: R1 wins every pair the control lost by one game: +1 point per pair (lower bound 0 if all diffs equal)
    _rows(ctl, [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])
    _rows(r1, [(p, s, "RareCandy") for p in range(10) for s in (0, 1)])
    lines = recheck.report_lines(root=tmp_path)
    assert any(x.startswith("R1 by_move vs frozen, fixed") and "+100.0" in x for x in lines)
    assert any(x.startswith("R1 verdict: PASS") for x in lines)

    _rows(r1, [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])    # no change: +0.0 and a FAIL
    lines = recheck.report_lines(root=tmp_path)
    assert any(x.startswith("R1 verdict: FAIL") for x in lines)


def test_r1_is_reported_as_not_finished_without_its_file(tmp_path):
    lines = recheck.report_lines(root=tmp_path)
    assert any(x.startswith("R1 by_move vs frozen, fixed") and "not finished" in x for x in lines)


def test_a3_job_uses_the_privileged_search_on_the_fixed_block():
    (job,) = recheck.a3_jobs(1500)
    assert job.name == recheck.A3_NAME and job.rows == 3000
    spec = job.argv[job.argv.index("--spec") + 1]
    assert "sharp+priv@" in spec and spec == recheck.A3_SPEC
    assert "+priv" not in recheck.FROZEN_SPEC                      # the frozen bot itself stays fair
    assert job.argv[job.argv.index("--k") + 1] == "0"


def test_a3_is_a_plan_step_with_1500_pairs_by_default():
    assert [j.name for j in recheck.jobs_for("a3", None, 1500)] == [recheck.A3_NAME]


def test_a3_verdict_reopens_only_at_plus_three_with_a_positive_lower_bound(tmp_path):
    ctl = tmp_path / recheck.BENCH / f"kakuna_vs_b_{recheck.ablation_name('frozen', 'fixed')}_k0.jsonl"
    a3 = tmp_path / recheck.BENCH / f"kakuna_vs_b_{recheck.A3_NAME}_k0.jsonl"
    ctl.parent.mkdir(parents=True, exist_ok=True)
    _rows(ctl, [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])
    _rows(a3, [(p, s, "RareCandy") for p in range(10) for s in (0, 1)])
    assert any("CEILING ABOVE THE BAR" in x for x in recheck.report_lines(root=tmp_path))
    _rows(a3, [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])
    assert any("CLOSED" in x for x in recheck.report_lines(root=tmp_path))


def test_a4_spec_is_the_frozen_bot_with_the_replay_leaf_and_no_v_at_gate():
    from battle_bot.adaptive import parse_spec
    acfg, scfg = parse_spec(recheck.A4_SPEC)
    assert acfg.v_at == 0.0                                       # the V network scores every belief
    assert scfg.vq_path == recheck.A4_CHECKPOINT and scfg.fair    # replay leaf, still the fair search
    assert recheck.A4_SPEC.replace(",v_at=0", "") == recheck.FROZEN_SPEC.replace("vq100k.pt", "replay_prior_v2.pt")


def test_a4_tasks_map_to_blocks_and_are_plan_steps():
    assert [j.name for j in recheck.a4_task_jobs(0, 1500)] == ["a4_fixed"]
    assert [j.name for j in recheck.a4_task_jobs(1, 1500)] == ["a4_v1"]
    assert [j.name for j in recheck.jobs_for("a4", None, 1500)] == ["a4_fixed", "a4_v1"]
    with pytest.raises(ValueError):
        recheck.a4_task_jobs(2, 1500)


def test_a4_verdict_passes_only_when_both_blocks_clear_the_bar(tmp_path):
    for block in ("fixed", "v1"):
        k = recheck.BLOCKS[block][0]
        base = tmp_path / recheck.BENCH / f"kakuna_vs_b_{recheck.ablation_name('frozen', block)}_k{k}.jsonl"
        scr = tmp_path / recheck.BENCH / f"kakuna_vs_b_a4_{block}_k{k}.jsonl"
        base.parent.mkdir(parents=True, exist_ok=True)
        _rows(base, [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])
        _rows(scr, [(p, s, "RareCandy") for p in range(10) for s in (0, 1)])
    lines = recheck.report_lines(root=tmp_path)
    assert any(x.startswith("A4 verdict: PASS") for x in lines)
    _rows(tmp_path / recheck.BENCH / f"kakuna_vs_b_a4_v1_kall.jsonl",
          [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])
    assert any(x.startswith("A4 verdict: FAIL") for x in recheck.report_lines(root=tmp_path))


def test_library_job_uses_the_library_spec_on_the_fixed_block():
    (job,) = recheck.lib_jobs(1500)
    assert job.name == recheck.LIB_RUN and job.rows == 3000
    spec = job.argv[job.argv.index("--spec") + 1]
    assert f"team_library={recheck.LIB_NAME}" in spec and "+priv" not in spec
    assert spec == recheck.LIB_SPEC
    assert [j.name for j in recheck.jobs_for("lib", None, 1500)] == [recheck.LIB_RUN]


def test_library_verdict_passes_only_at_plus_three_with_a_positive_lower_bound(tmp_path):
    ctl = tmp_path / recheck.BENCH / f"kakuna_vs_b_{recheck.ablation_name('frozen', 'fixed')}_k0.jsonl"
    lib = tmp_path / recheck.BENCH / f"kakuna_vs_b_{recheck.LIB_RUN}_k0.jsonl"
    ctl.parent.mkdir(parents=True, exist_ok=True)
    _rows(ctl, [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])
    _rows(lib, [(p, s, "RareCandy") for p in range(10) for s in (0, 1)])
    assert any(x.startswith("Library verdict: PASS") for x in recheck.report_lines(root=tmp_path))
    _rows(lib, [(p, s, "Kakuna") for p in range(10) for s in (0, 1)])
    assert any(x.startswith("Library verdict: FAIL") for x in recheck.report_lines(root=tmp_path))
