"""The one-command pipeline: stage selection, resume logic, dry run (no games are played here)."""

import json

import pytest

from battle_bot import pipeline as pl


def _ctx(tmp_path, *extra):
    return pl.Ctx(pl.parse_args(["--runs-dir", str(tmp_path), "--name", "t", "--device", "cpu", *extra]))


def test_dry_run_lists_every_stage_and_writes_nothing(capsys, tmp_path):
    for profile in ("smoke", "quick", "full"):
        assert pl.main(["--profile", profile, "--runs-dir", str(tmp_path), "--name", "t", "--dry-run", "--workers", "2",
                        "--device", "cpu", "--with-tests", "--with-net"]) == 0
    out = capsys.readouterr().out
    for module in ("pytest", "train_value", "search_eval", "collect_search", "train_bc", "compare"):
        assert module in out
    assert "--search-preset fast" in out and "--play network" in out
    assert "--model neural" in out and "--td-lambda 0.9" in out
    assert "hp_eval" in out and "gate_hp" in out and "gate_best" in out
    assert "--seed 500000" in out and "--seed 5000000" in out                  # evaluation / gate seeds
    assert not list(tmp_path.rglob("*.json")) and not list(tmp_path.rglob("*.log"))


def test_hp_rule_arm_runs_without_a_value_flag(capsys, tmp_path):
    assert pl.main(["--profile", "smoke", "--runs-dir", str(tmp_path), "--name", "t", "--dry-run", "--workers", "2",
                    "--device", "cpu", "--only", "hp_eval"]) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if "hp_eval:" in l)
    assert "battle_bot.search_eval" in line and "--value" not in line


def test_stage_selection():
    sel = lambda *a: pl.selected_stages(pl.parse_args(list(a)))
    assert sel("--only", "judge0,sweep") == ["judge0", "sweep"]
    assert sel("--from", "sweep") == ["sweep", "export_search", "export"]               # the policy-network stages are opt-in
    assert sel("--from", "net_clone", "--with-net") == ["net_clone", "net_loop", "export"]
    assert "sweep" not in sel("--skip", "sweep") and "tests" not in sel()
    assert sel("--with-tests")[0] == "tests"
    assert sel("--phase1") == ["judge0", "hp_eval", "base_eval", "judge_loop", "judge_gate"]
    assert sel("--phase1", "--with-tests")[0] == "tests"
    with pytest.raises(SystemExit):
        sel("--only", "nope")
    with pytest.raises(SystemExit):
        sel("--phase1", "--only", "judge0")


def test_step_skips_finished_outputs_and_reports_failures(tmp_path):
    c = _ctx(tmp_path)
    out = c.p("x.txt")
    with pytest.raises(pl.StageError):                                       # exits 0 but the output is missing
        c.step("noout", [out], "json.tool", "--help")
    out.write_text("done")
    assert c.step("noout", [out], "json.tool", "--help") is False            # finished: skipped
    with pytest.raises(pl.StageError):                                       # non-zero exit code
        c.step("bad", [], "json.tool", "--no-such-flag")
    assert (c.run / "logs" / "noout.log").exists()


def test_merge_labels_numbers_shards_consecutively(tmp_path):
    c = _ctx(tmp_path)
    for j in (1, 2):
        d = c.p("data", "search", f"it{j}")
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")
        for n in range(4):
            (d / f"shard-{n:05d}.npz").write_bytes(b"x")
    merged = pl._merge_labels(c, 2)
    assert sorted(f.name for f in merged.glob("shard-*.npz")) == [f"shard-{n:05d}.npz" for n in range(8)]
    assert (merged / "meta.json").exists()
    assert len(list(pl._merge_labels(c, 1, 0.25).glob("shard-*.npz"))) == 1


def test_profile_numbers_can_be_overridden(tmp_path):
    c = _ctx(tmp_path, "--profile", "full", "--eval-games", "100", "--judge0-games", "500", "--gate-games", "1600")
    assert c.prof["eval_games"] == 100 and c.prof["judge0_games"] == 500 and c.prof["judge_games"] == 1500
    assert c.prof["gate_games"] == 1600


def _line(out: str, label: str) -> str:
    return next(l for l in out.splitlines() if f"{label}:" in l and "DRY RUN" in l)


def test_later_stages_use_the_play_preset_the_gate_and_the_rules(capsys, tmp_path):
    assert pl.main(["--profile", "smoke", "--runs-dir", str(tmp_path), "--name", "t", "--dry-run", "--workers", "2",
                    "--device", "cpu", "--with-net", "--random-rules-share", "1.0", "--net-role", "proposer"]) == 0
    out = capsys.readouterr().out
    assert "--search-preset fast" in _line(out, "gate_best")                   # Phase 1 itself is unchanged
    labels = _line(out, "net_1_labels")
    assert "--search-preset sharp" in labels and "--policy-role proposer" in labels
    assert "--random-rules-share 1.0" in labels and "--value" not in labels    # no gate verdict: the HP rule
    assert "--rules random" in _line(out, "net_1_alone")                        # evaluated on the labels' rules
    for label in ("net_1_in_search", "final_no_net"):
        line = _line(out, label)
        assert "--search-preset sharp" in line and "--random-rules-share 1.0" in line and "--value" not in line
    assert "--policy-role proposer" in _line(out, "net_1_in_search")
    assert "--search-preset sharp" in _line(out, "sweep_sharp")                # the play preset is the sweep's reference


def test_search_judge_follows_the_gate_unless_forced(tmp_path):
    c = _ctx(tmp_path)
    assert pl.search_judge(c)[0] is None and "not run" in pl.search_judge(c)[1]
    c.p("results").mkdir(parents=True)
    c.p("results", "base_eval.json").write_text('{"win_rate": 0.7}')
    gate = c.p("results", "judge_gate.json")
    gate.write_text('{"verdict": "INCONCLUSIVE"}')
    assert pl.search_judge(c)[0] is None
    gate.write_text('{"verdict": "PASS"}')
    assert pl.search_judge(c)[0] == c.p("checkpoints", f"value_it0{c.ext}")
    assert pl.search_judge(_ctx(tmp_path, "--search-judge", "hp"))[0] is None
    gate.write_text('{"verdict": "FAIL"}')
    assert pl.search_judge(_ctx(tmp_path, "--search-judge", "learned"))[0] is not None


def test_sweep_refuses_a_result_scored_by_another_judge(tmp_path):
    c = _ctx(tmp_path)
    c.p("results").mkdir(parents=True)
    c.p("results", "sweep_sharp.json").write_text('{"value": "runs/x/checkpoints/value_it0.npz", "win_rate": 0.8}')
    with pytest.raises(pl.StageError, match="--force"):
        pl.stage_sweep(c)


def test_bot_json_uses_the_play_preset_and_a_costlier_deep_add_on(tmp_path):
    c = _ctx(tmp_path)                                                          # quick: sweeps sharp_deep, default
    c.p("results").mkdir(parents=True)
    for preset, wr, sec in (("sharp", 0.80, 400), ("sharp_deep", 0.82, 800), ("default", 0.84, 300)):
        c.p("results", f"sweep_{preset}.json").write_text(json.dumps(
            {"win_rate": wr, "ci95": 0.04, "games": 400, "seconds": sec}))
    cfg = pl._bot_json(c, None)
    assert cfg["preset"] == "sharp" and cfg["value"] == "" and cfg["overrides"] == {}
    assert cfg["deep_preset"] == "sharp_deep"                                   # "default" is cheaper: not an add-on
    assert "HP rule" in cfg["rollout_ends"]


def test_evaluation_and_gate_seeds_never_replay_a_training_game():
    """The same seed replays the same team pair: training, evaluation and gate games must not share seeds."""
    a = pl.parse_args([])
    prof = pl.PROFILES["full"]
    judge0 = range(0, prof["judge0_games"])                                    # train_value --seed 0, Greedy games
    iters = [range(k * 1_000_003 + 1, k * 1_000_003 + 1 + prof["judge_games"]) for k in range(1, prof["judge_iters"] + 1)]
    evals = range(a.eval_seed, a.eval_seed + max(prof["eval_games"], prof["sweep_games"], prof["net_eval_games"]))
    gate = range(a.gate_seed, a.gate_seed + prof["gate_games"])
    spans = [judge0, *iters, evals, gate]
    for i, s in enumerate(spans):
        for t in spans[i + 1:]:
            assert max(s.start, t.start) >= min(s.stop, t.stop), (s, t)
