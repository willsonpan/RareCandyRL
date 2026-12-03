#!/usr/bin/env python3
"""Step 3 of README section 16 (Nov 6 order): retrain what the frozen bot needs, on the fixed code.

    python scripts/step3.py plan                 # every command, with completed steps marked
    python scripts/step3.py check                # inputs present, specs parse
    python scripts/step3.py run --task N         # one PACE array task (archive/cleanup_2026-11-29/pace/step3_collect.slurm, step3_train.slurm)
    python scripts/step3.py report               # the gate: new opponent model vs opp_v2 on the same test rows

Why a full re-collection: the stored opponent records were written before the observe fixes (their features carry the
hidden sleep counter and typed Hidden Power names), and the Kakuna records the old recipe used are not in the repo. So
the records are collected again with the fixed code, on a training seed block disjoint from the benchmark:
    engine   heuristics, generated styles and held-out styles (scripts/collect_opp_engine.py)
    kakuna   Kakuna's decisions, recorded by the frozen bot as house (scripts/kakuna_shards.py, record@source=kakuna)

Outputs are NEW names and never overwrite the frozen bot's checkpoint:
    runs/s3/opp/opp_model.pt, metrics.json   -> promote to checkpoints/opp_v3.pt only after the gate passes
    checkpoints/infer_v2.pt                  -> the set analyzer, promote the same way
The frozen spec (scripts/recheck.py FROZEN_SPEC) keeps opp_v2 until the freeze decision in step 4.

Tasks: 0 collect engine | 1 collect Kakuna k0 | 2 collect Kakuna kall | 3 train opponent model.
Task 3 needs tasks 0-2 finished (markers under runs/s3/done/).

Not in this step: the set-inference model (the Model analyzer). Its examples are built by replaying the stored game
records (data/rl), and the fixed engine no longer replays them exactly: 12 of the 50 games in one shard
(24%) mismatch or raise.
Retraining it needs new game records first (a separate collection job). It is not in the frozen bot.
Environment: RC_PY, RC_PORT_BASE (shard ports, per array task), SHARDS (default auto), STEP3_WORKERS (default 8).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                 # so `battle_bot` imports when this file is run as a script
    sys.path.insert(0, str(ROOT))

FROZEN_SPEC = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"
OPP_OLD = Path("checkpoints/opp_v2.pt")
OPP_NEW = Path("checkpoints/opp_v3.pt")

DATA = Path("data/probe/s3")
REC_ENGINE = DATA / "rec_engine"
REC_KAKUNA = {"k0": DATA / "rec_kakuna_k0", "kall": DATA / "rec_kakuna_kall"}
REC_ALL = DATA / "rec"                          # the training folder: links to every record above
DATASET = DATA / "dataset.npz"

RUNS = Path("runs/s3")
BENCH = RUNS / "bench"
DONE = RUNS / "done"
OPP_OUT = RUNS / "opp"

# Kakuna's training block: disjoint from the benchmark (the runner's default seeds, 7.77 to 7.9 million) and from the
# engine collection's block (collect_opp_engine.py: rules 8,100,000, battles 8,190,000), so no team pair repeats
SEEDS = {"rules": 8_400_000, "battle": 8_490_000, "house": 8_550_000, "kakuna": 8_600_000}
KAKUNA_BLOCKS = {"k0": ("0", "v1"), "kall": ("all", "v2")}     # (k, rule set): fixed rules, and random rules with R1-R8
KAKUNA_PAIRS = 400

TASKS: list[tuple[str, str]] = [
    ("collect", "engine"), ("collect", "kakuna_k0"), ("collect", "kakuna_kall"), ("train", "opp"),
]
REQUIRED_INPUTS = [OPP_OLD, Path("checkpoints/vq100k.pt"), Path("scripts/collect_opp_engine.py"),
                   Path("scripts/train_opp_model.py"), Path("scripts/kakuna_shards.py")]


def python() -> str:
    return os.environ.get("RC_PY") or sys.executable


def workers() -> str:
    return os.environ.get("STEP3_WORKERS", "8")


def record_spec(out: Path) -> str:
    """The frozen bot as house, recording Kakuna's decisions into ``out`` (battle_bot/opp_record.py)."""
    return f"record@source=kakuna,out={out}:{FROZEN_SPEC}"


@dataclass(frozen=True)
class Step:
    name: str
    argv: tuple[str, ...]
    marker: str                                   # written when the step finished; a marked step is skipped

    def done(self, root: Path = ROOT) -> bool:
        return (root / DONE / self.marker).exists()


def collect_steps(task: str) -> list[Step]:
    if task == "engine":
        return [Step("collect engine", (python(), "scripts/collect_opp_engine.py", "--out-dir", str(REC_ENGINE),
                                        "--workers", workers(), "--heuristic-pairs", "50", "--styles", "200",
                                        "--style-pairs", "4", "--heldout-styles", "20"), "collect_engine")]
    if task in ("kakuna_k0", "kakuna_kall"):
        tag = task.split("_", 1)[1]
        k, rule_set = KAKUNA_BLOCKS[tag]
        argv = [python(), "scripts/kakuna_shards.py", "--spec", record_spec(REC_KAKUNA[tag]),
                "--name", f"s3_kakuna_{tag}", "--k", k, "--rule-set", rule_set, "--pairs", str(KAKUNA_PAIRS),
                "--rules-seed", str(SEEDS["rules"]), "--battle-seed-base", str(SEEDS["battle"]),
                "--house-seed-base", str(SEEDS["house"]), "--kakuna-seed-base", str(SEEDS["kakuna"]),
                "--bench", str(BENCH), "--shards", os.environ.get("SHARDS", "auto")]
        if os.environ.get("RC_PORT_BASE"):
            argv += ["--port-base", os.environ["RC_PORT_BASE"]]
        return [Step(f"collect Kakuna {tag}", tuple(argv), f"collect_kakuna_{tag}")]
    raise ValueError(f"not a collect task: {task!r}")


def train_steps() -> list[Step]:
    return [Step("train opponent model", (python(), "scripts/train_opp_model.py", "--rec", str(REC_ALL),
                                          "--out", str(OPP_OUT), "--cache", str(DATASET), "--no-hints",
                                          "--compare-ckpt", str(OPP_OLD), "--device", "auto"), "train_opp")]


def task_steps(task: int) -> list[Step]:
    if not 0 <= task < len(TASKS):
        raise ValueError(f"task {task}: the array has tasks 0-{len(TASKS) - 1}")
    kind, what = TASKS[task]
    if kind == "collect":
        return collect_steps(what)
    return train_steps()


def collect_markers() -> list[str]:
    return [s.marker for t in range(3) for s in task_steps(t)]


def link_records(root: Path = ROOT) -> int:
    """Link every collected .rec file into REC_ALL (one training folder). Names are prefixed by their folder."""
    dest = root / REC_ALL
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    n = 0
    for tag, folder in [("engine", REC_ENGINE), *[(f"kakuna_{k}", v) for k, v in REC_KAKUNA.items()]]:
        for f in sorted(glob.glob(str(root / folder / "*.rec"))):
            os.symlink(os.path.abspath(f), dest / f"{tag}__{os.path.basename(f)}")
            n += 1
    return n


def _clean_partial(folder: Path, marker: str, root: Path) -> None:
    """A folder of an unfinished collection is removed before it is collected again (its .rec files would be doubled)."""
    if (root / folder).exists() and not (root / DONE / marker).exists():
        shutil.rmtree(root / folder)


def run_task(task: int, root: Path = ROOT, runner=subprocess.run) -> int:
    kind, what = TASKS[task]
    if kind == "train":
        missing = [m for m in collect_markers() if not (root / DONE / m).exists()]
        if missing:
            print(f"!! collection not finished (markers missing: {missing}): run tasks 0-2 first", flush=True)
            return 2
        if not (root / DONE / "train_opp").exists():
            n = link_records(root)
            print(f"linked {n} record files into {REC_ALL}", flush=True)
    for step in task_steps(task):
        if step.done(root):
            print(f"skip {step.name} (done)", flush=True)
            continue
        if kind == "collect":
            folder = REC_ENGINE if what == "engine" else REC_KAKUNA[what.split("_", 1)[1]]
            _clean_partial(folder, step.marker, root)
            (root / folder).mkdir(parents=True, exist_ok=True)
        (root / RUNS).mkdir(parents=True, exist_ok=True)
        (root / DONE).mkdir(parents=True, exist_ok=True)
        print(f"== {step.name}: {shlex.join(step.argv)}", flush=True)
        code = runner(list(step.argv), cwd=root).returncode
        if code:
            print(f"!! {step.name} exited {code}", flush=True)
            return code
        (root / DONE / step.marker).write_text("ok\n", encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------------------- report and gate
def gate_lines(root: Path = ROOT) -> list[str]:
    """The pre-registered gate. The new opponent model is promoted only if it matches or beats opp_v2 on the same
    test rows for both held-out styles (never trained on, for either model) and the Kakuna test games."""
    path = root / OPP_OUT / "metrics.json"
    if not path.exists():
        return ["opponent model: not trained yet"]
    m = json.loads(path.read_text(encoding="utf-8"))
    comp = (m.get("compare") or {}).get("top1") or {}
    out = []
    passed = True
    for group in ("heldout_styles", "kakuna"):
        row = m["groups"].get(group)
        if not row or group not in comp:
            out.append(f"gate, {group}: no comparison on this group")
            passed = False
            continue
        new, old = row["top1"], comp[group]
        ok = new >= old
        passed = passed and ok
        out.append(f"gate, {group} top move: new {100 * new:.1f}% vs opp_v2 {100 * old:.1f}% "
                   f"({'PASS' if ok else 'FAIL'}; {row['games']} games)")
    out.append("gate: " + ("PASSED: promote opp_v3 at the freeze decision" if passed else
                           "FAILED: keep opp_v2 (see per-group numbers above)"))
    out.append("set-inference model: deferred (needs new game records; the stored ones do not replay exactly)")
    return out


# ----------------------------------------------------------------------------------------- CLI
def check(root: Path = ROOT) -> int:
    missing = [str(p) for p in REQUIRED_INPUTS if not (root / p).exists()]
    if missing:
        print("missing inputs:\n  " + "\n  ".join(missing))
        return 1
    from battle_bot.adaptive import parse_spec
    from battle_bot.opp_record import parse_spec as parse_record
    parse_spec(FROZEN_SPEC)
    source, opts, house = parse_record(record_spec(REC_KAKUNA["k0"]))
    assert source == "kakuna" and house == FROZEN_SPEC, "record spec does not wrap the frozen bot"
    print("inputs and specs ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("check")
    sub.add_parser("report")
    p_run = sub.add_parser("run")
    p_run.add_argument("--task", type=int, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        for t in range(len(TASKS)):
            for s in task_steps(t):
                status = "  # done" if s.done() else ""
                print(f"# task {t}: {s.name}{status}\n{shlex.join(s.argv)}")
        return 0
    if args.cmd == "check":
        return check()
    if args.cmd == "report":
        print("\n".join(gate_lines()))
        return 0
    return run_task(args.task)


if __name__ == "__main__":
    raise SystemExit(main())
