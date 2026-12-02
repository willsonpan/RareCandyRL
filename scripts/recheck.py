#!/usr/bin/env python3
"""Re-check on the fixed code, before any retrain or refreeze (README section 16, Nov 6 order, steps 0-2).

    python scripts/recheck.py plan                      # every command, as a shell script (done jobs marked)
    python scripts/recheck.py check                     # both bot specs and the team model load
    python scripts/recheck.py run --step frozen --block fixed
    python scripts/recheck.py run --task 3              # one PACE array task (pace/recheck.slurm)
    python scripts/recheck.py report                    # the comparisons, from the finished files

Steps (each is one PACE array task, see TASKS):
    sanity  Greedy / MaxDamage / Random against each other, fixed and random rules (scripts/eval_bots.py)
    frozen  the frozen bot vs Kakuna, 400 pairs per block (scripts/kakuna_shards.py)
    hpleaf  the same spec with the HP-rule leaf (no value network) vs Kakuna: the value-network ablation
    team    the team model vs random teams, piloted by Greedy and by the search (battle_bot/team_eval.py)

Kakuna blocks: fixed = Gen 3 OU (k0, rule list v1); v1 = random rules, original list (kall, v1);
v2 = random rules including R1-R8 (kall, v2). Pairs are the runner's default seeds, so the same pairs as earlier runs.

Outputs: runs/bench/kakuna_vs_b_recheck_<step>_<block>_k<k>.jsonl, runs/recheck/*.json. A job whose output is
complete is skipped, so a requeued task continues. Environment: RC_PY (python), RC_PORT_BASE (shard ports, set per
array task), SHARDS (default auto), RC_WORKERS (team and eval workers, default 8).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:               # so `battle_bot` imports when this file is run as a script
    sys.path.insert(0, str(ROOT))
BENCH = Path("runs/bench")          # relative to ROOT (the commands run from ROOT)
RECHECK = Path("runs/recheck")
HOUSE = "RareCandy"                 # our bot's name in the Kakuna runs

FROZEN_SPEC = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"
HP_LEAF_SPEC = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced"   # same, no value network
TEAM_MODEL = "checkpoints/team_v1.pt"
SEARCH_PILOT = "search:sharp:checkpoints/vq100k.pt"                                  # the Trained Search Bot's pilot

BLOCKS: dict[str, tuple[str, str]] = {"fixed": ("0", "v1"), "v1": ("all", "v1"), "v2": ("all", "v2")}   # block -> (k, rule set)
DEFAULT_BLOCKS = ("fixed", "v1")     # the freeze gate's blocks (T-C, T-D); v2 (R1-R8) only with --block v2
TASKS: list[tuple[str, str | None]] = [      # PACE array index -> (step, block); see pace/recheck.slurm
    ("sanity", None), ("frozen", "fixed"), ("frozen", "v1"), ("team", "greedy"), ("team", "search"),
    ("hpleaf", "fixed"), ("hpleaf", "v1"),
]
STEPS = ("sanity", "frozen", "hpleaf", "team", "ablation", "opp3", "a1", "a1screen", "r1", "a3", "a4", "lib")


def python() -> str:
    return os.environ.get("RC_PY") or sys.executable


@dataclass(frozen=True)
class Job:
    step: str
    name: str
    argv: tuple[str, ...]
    output: Path                  # relative to ROOT; complete output marks the job done
    rows: int | None = None       # bench jobs: the number of rows a complete file has (2 per pair)
    env: tuple[tuple[str, str], ...] = ()     # extra environment for this job (e.g. the own-team switches)

    def done(self, root: Path = ROOT) -> bool:
        path = root / self.output
        if not path.exists():
            return False
        if self.rows is None:
            return True
        with path.open(encoding="utf-8") as f:
            return sum(1 for line in f if line.strip()) >= self.rows


def kakuna_job(step: str, name: str, spec: str, block: str, pairs: int, env: tuple = (), extra: tuple = ()) -> Job:
    k, rule_set = BLOCKS[block]
    argv = [python(), "scripts/kakuna_shards.py", "--spec", spec, "--name", name, "--k", k,
            "--rule-set", rule_set, "--pairs", str(pairs), "--shards", os.environ.get("SHARDS", "auto")]
    if os.environ.get("RC_PORT_BASE"):
        argv += ["--port-base", os.environ["RC_PORT_BASE"]]
    if os.environ.get("RC_RESUME") == "1":            # after a preemption: continue the interrupted shard run
        argv.append("--resume")
    argv += list(extra)
    return Job(step, name, tuple(argv), BENCH / f"kakuna_vs_b_{name}_k{k}.jsonl", rows=2 * pairs, env=env)


def kakuna_jobs(step: str, spec: str, pairs: int = 400, blocks: Iterable[str] = DEFAULT_BLOCKS) -> list[Job]:
    return [kakuna_job(step, f"recheck_{step}_{block}", spec, block, pairs) for block in blocks]


# value-network ablation at full size: the frozen spec and the same spec with the HP-rule leaf, 1500 pairs
ABLATION_PAIRS = 1500
ABLATION_ARMS = {"frozen": FROZEN_SPEC, "hpleaf": HP_LEAF_SPEC}
ABLATION_TASKS: list[tuple[str, str]] = [("frozen", "fixed"), ("hpleaf", "fixed"), ("frozen", "v1"), ("hpleaf", "v1")]


def ablation_name(arm: str, block: str, pairs: int = ABLATION_PAIRS) -> str:
    return f"ablation{pairs}_{arm}_{block}"


def ablation_jobs(arm: str, block: str, pairs: int = ABLATION_PAIRS) -> list[Job]:
    if arm not in ABLATION_ARMS or block not in BLOCKS:
        raise ValueError(f"ablation takes an arm {sorted(ABLATION_ARMS)} and a block {sorted(BLOCKS)}")
    return [kakuna_job("ablation", ablation_name(arm, block, pairs), ABLATION_ARMS[arm], block, pairs)]


# the retrained opponent model (step 3) in the same frozen search: a paired 1500-pair bench against opp_v2 (the frozen
# model) on the same pairs. The top-move gate in scripts/step3.py is only a pre-filter; this is the decision.
OPP3_MODEL = Path("runs/s3/opp/opp_model.pt")
OPP3_SPEC = f"adaptive@model={OPP3_MODEL.as_posix()}:sharp@rollout_switches=forced:checkpoints/vq100k.pt"
OPP3_TASKS: list[str] = ["fixed", "v1"]


def opp3_job(block: str, pairs: int = ABLATION_PAIRS) -> Job:
    if block not in BLOCKS:
        raise ValueError(f"opp3 takes a block {sorted(BLOCKS)}, not {block!r}")
    if not (ROOT / OPP3_MODEL).exists():
        raise FileNotFoundError(f"{OPP3_MODEL} not found: run step 3 and fetch runs/s3 first")
    return kakuna_job("opp3", f"ablation{pairs}_opp3_{block}", OPP3_SPEC, block, pairs)


def opp3_task_jobs(task: int, pairs: int = ABLATION_PAIRS) -> list[Job]:
    if not 0 <= task < len(OPP3_TASKS):
        raise ValueError(f"opp3 task {task}: the array has tasks 0-{len(OPP3_TASKS) - 1}")
    return [opp3_job(OPP3_TASKS[task], pairs)]


# A1 (README section 16): Greedy's long-term mode, offline. The tag marks the measurement: "a1" was the first
# (untuned constants, block 9,400,000, kept on disk); "a1v2" is the frozen constants on a new evaluation block 9,600,000.
A1_TAG = "a1v2"
A1_PAIRS = 1000
A1_DECISION_GAMES = 300
A1_SEED = 9_600_000
A1_OPPONENTS = ["maxdamage", "greedy", "random"]
A1_SCREEN_SPEC = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced,base_mode=greedy_lt:checkpoints/vq100k.pt"


def h2h_job(step: str, name: str, a: str, b: str, pairs: int) -> Job:
    out = RECHECK / f"{name}.json"
    argv = (python(), "-m", "battle_bot.h2h", "--a", a, "--b", b, "--pairs", str(pairs), "--rule-set", "v2",
            "--random-rules-share", "0.5", "--workers", os.environ.get("RC_WORKERS", "8"),
            "--seed", str(A1_SEED), "--json", str(out))
    return Job(step, name, argv, out)


def a1_jobs(pairs: int = A1_PAIRS, games: int = A1_DECISION_GAMES) -> list[Job]:
    decisions = RECHECK / f"{A1_TAG}_decisions.json"
    jobs = [Job("a1", f"{A1_TAG}_decisions", (python(), "scripts/a1_offline.py", "--games", str(games),
                                              "--seed", str(A1_SEED), "--json", str(decisions)), decisions)]
    jobs += [h2h_job("a1", f"{A1_TAG}_greedy_lt_vs_{opp}", "greedy_lt", opp, pairs) for opp in A1_OPPONENTS]
    jobs.append(h2h_job("a1", f"{A1_TAG}_greedy_vs_maxdamage", "greedy", "maxdamage", pairs))
    jobs.append(h2h_job("a1", f"{A1_TAG}_greedy_vs_random", "greedy", "random", pairs))
    return jobs


def a1screen_jobs(block: str, pairs: int = ABLATION_PAIRS) -> list[Job]:
    if block not in BLOCKS:
        raise ValueError(f"a1screen takes a block {sorted(BLOCKS)}, not {block!r}")
    return [kakuna_job("a1screen", f"a1screen_{block}", A1_SCREEN_SPEC, block, pairs)]


A1_SCREEN_TASKS = ["fixed", "v1"]


def a1screen_task_jobs(task: int, pairs: int = ABLATION_PAIRS) -> list[Job]:
    if not 0 <= task < len(A1_SCREEN_TASKS):
        raise ValueError(f"a1screen task {task}: the array has tasks 0-{len(A1_SCREEN_TASKS) - 1}")
    return a1screen_jobs(A1_SCREEN_TASKS[task], pairs)


# R1 (README section 16 step 5): the frozen bot with the Gen 4 physical/special split, on Gen 3 OU (fixed rules).
# Paired with the 1500-pair frozen fixed run (same pairs, rules and teams; the rule is forced on in every draw).
R1_FORCE = "category_rule=by_move"
R1_NAME = "r1_fixed"


def r1_jobs(pairs: int = ABLATION_PAIRS) -> list[Job]:
    return [kakuna_job("r1", R1_NAME, FROZEN_SPEC, "fixed", pairs, extra=("--force-rule", R1_FORCE))]


# A3 closer test (reopened Nov 23): the perfect-information ceiling. The frozen search with sharp+priv (it reads the
# real hidden sets) vs the fair frozen search, fixed rules, 1500 pairs, paired with the frozen control. A hidden-team
# library can gain at most this much, so it is worth building only if the gain is at least +3 with a lower bound above 0.
A3_SPEC = FROZEN_SPEC.replace("sharp@", "sharp+priv@", 1)
A3_NAME = "a3_fixed"


def a3_jobs(pairs: int = ABLATION_PAIRS) -> list[Job]:
    return [kakuna_job("a3", A3_NAME, A3_SPEC, "fixed", pairs)]


# A4 (TEMP plan idea A4): the replay value as the leaf for every belief, with the v_at gate off (v_at=0). The replay prior
# is retrained on the states rebuilt with the current code (python -m battle_bot.replays states -> replay_prior_v2.pt).
# Screened on both blocks against the 1500-pair frozen controls, with the A1 bar.
A4_CHECKPOINT = "checkpoints/replay_prior_v2.pt"
A4_SPEC = f"adaptive@model=checkpoints/opp_v2.pt,v_at=0:sharp@rollout_switches=forced:{A4_CHECKPOINT}"
A4_TASKS = ["fixed", "v1"]


def a4_jobs(block: str, pairs: int = ABLATION_PAIRS) -> list[Job]:
    if block not in BLOCKS:
        raise ValueError(f"a4 takes a block {sorted(BLOCKS)}, not {block!r}")
    return [kakuna_job("a4", f"a4_{block}", A4_SPEC, block, pairs)]


# Hidden-team library (A3 closer test, reopened Nov 26): the frozen search draws the unseen opponent sets from one real
# team of Metamon's valid team set paper_replays_rc (human-replay teams, not Kakuna's competitive_rc). Fixed rules, 1500
# pairs, paired with the frozen control. The bar is the screens' bar: at least +3 with a lower bound above 0. The
# perfect-information ceiling was +7.8, so this measures how much of it a real-team library can capture.
LIB_NAME = "paper_replays_rc"
LIB_SPEC = FROZEN_SPEC.replace("sharp@rollout_switches=forced", f"sharp@rollout_switches=forced,team_library={LIB_NAME}", 1)
LIB_RUN = "lib_fixed"


def lib_jobs(pairs: int = ABLATION_PAIRS) -> list[Job]:
    return [kakuna_job("lib", LIB_RUN, LIB_SPEC, "fixed", pairs)]


def a4_task_jobs(task: int, pairs: int = ABLATION_PAIRS) -> list[Job]:
    if not 0 <= task < len(A4_TASKS):
        raise ValueError(f"a4 task {task}: the array has tasks 0-{len(A4_TASKS) - 1}")
    return a4_jobs(A4_TASKS[task], pairs)


def ablation_task_jobs(task: int, pairs: int = ABLATION_PAIRS) -> list[Job]:
    if not 0 <= task < len(ABLATION_TASKS):
        raise ValueError(f"ablation task {task}: the array has tasks 0-{len(ABLATION_TASKS) - 1}")
    arm, block = ABLATION_TASKS[task]
    return ablation_jobs(arm, block, pairs)


def sanity_jobs(games: int = 400, seed: int = 0) -> list[Job]:
    jobs = []
    for tag, extra in (("fixed", []), ("random", ["--random-rules"])):
        out = RECHECK / f"sanity_{tag}.json"
        argv = [python(), "scripts/eval_bots.py", "--bots", "random", "maxdamage", "greedy", "-n", str(games),
                "--seed", str(seed), "--json", str(out), *extra]
        jobs.append(Job("sanity", f"greedy_maxdamage_{tag}", tuple(argv), out))
    return jobs


def team_jobs(games: int = 400, pilots: Iterable[str] = ("greedy", "search")) -> list[Job]:
    jobs = []
    for pilot in pilots:
        spec = "greedy" if pilot == "greedy" else SEARCH_PILOT
        out = RECHECK / f"team_{pilot}.json"
        argv = [python(), "-m", "battle_bot.team_eval", "--model", TEAM_MODEL, "--arms", "model,random",
                "--games", str(games), "--our-policy", spec, "--workers", os.environ.get("RC_WORKERS", "8"),
                "--json", str(out)]
        jobs.append(Job("team", f"team_{pilot}", tuple(argv), out))
    return jobs


def jobs_for(step: str, block: str | None = None, pairs: int = 400, games: int = 400) -> list[Job]:
    if step == "sanity":
        return sanity_jobs(games)
    if step in ("frozen", "hpleaf"):
        if block is not None and block not in BLOCKS:
            raise ValueError(f"step {step!r} takes a Kakuna block {sorted(BLOCKS)}, not {block!r}")
        spec = FROZEN_SPEC if step == "frozen" else HP_LEAF_SPEC
        return kakuna_jobs(step, spec, pairs, [block] if block else DEFAULT_BLOCKS)
    if step == "a1screen":
        blocks = [block] if block in BLOCKS else list(A1_SCREEN_TASKS)
        return [j for b in blocks for j in a1screen_jobs(b, pairs)]
    if step == "r1":
        return r1_jobs(pairs)
    if step == "a3":
        return a3_jobs(pairs)
    if step == "lib":
        return lib_jobs(pairs)
    if step == "a4":
        blocks = [block] if block in BLOCKS else list(A4_TASKS)
        return [j for b in blocks for j in a4_jobs(b, pairs)]
    if step == "a1":
        return a1_jobs()
    if step == "ablation":
        arms = [block] if block in ABLATION_ARMS else list(ABLATION_ARMS)
        blocks = [block] if block in BLOCKS else list(DEFAULT_BLOCKS)
        return [j for arm in arms for b in blocks for j in ablation_jobs(arm, b, pairs)]
    if step == "team":
        if block is not None and block not in ("greedy", "search"):
            raise ValueError(f"step 'team' takes a pilot (greedy or search), not {block!r}")
        return team_jobs(games, [block] if block else ("greedy", "search"))
    raise ValueError(f"unknown step {step!r}: choose one of {STEPS}")


def task_jobs(task: int, pairs: int = 400, games: int = 400) -> list[Job]:
    if not 0 <= task < len(TASKS):
        raise ValueError(f"task {task}: the array has tasks 0-{len(TASKS) - 1}")
    step, block = TASKS[task]
    return jobs_for(step, block, pairs, games)


def run_jobs(jobs: Iterable[Job], runner: Callable = subprocess.run, root: Path = ROOT) -> int:
    """Run the jobs in order, skipping complete ones. Returns the first failing exit code, or 0."""
    for job in jobs:
        if job.done(root):
            print(f"skip {job.name} (complete: {job.output})", flush=True)
            continue
        print(f"== {job.name}: {shlex.join(job.argv)}", flush=True)
        (root / job.output.parent).mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **dict(job.env)}
        code = runner(list(job.argv), cwd=root, env=env).returncode
        if code:
            print(f"!! {job.name} exited {code}", flush=True)
            return code
    return 0


# ----------------------------------------------------------------------------------------- scoring (report)
def pair_scores(path: Path, house: str = HOUSE) -> dict[int, float]:
    """{pair: mean score of our bot over its two seat-swapped games}, 1 win / 0.5 tie / 0 loss, error rows dropped.
    Only pairs with both swaps are kept (the same pairing as scripts/paired_compare.py)."""
    games: dict[int, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        a = row.get("assignment") or {}
        if row.get("error") or "pair" not in a:
            continue
        winner = row.get("winner")
        score = 0.5 if winner in (None, "") else 1.0 if winner == house else 0.0
        games.setdefault(int(a["pair"]), []).append(score)
    return {p: sum(v) / len(v) for p, v in games.items() if len(v) == 2}


def mean_ci(values: list[float]) -> tuple[float, float]:
    """Mean and 95% half-width (1.96 standard errors) of per-pair values."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, 1.96 * math.sqrt(var / n)


def paired_difference(a: Path, b: Path) -> tuple[float, float, int] | None:
    """Mean and 95% half-width of (a - b) over the pairs both files complete, and the pair count."""
    sa, sb = pair_scores(a), pair_scores(b)
    common = sorted(set(sa) & set(sb))
    if not common:
        return None
    mean, ci = mean_ci([sa[p] - sb[p] for p in common])
    return mean, ci, len(common)


def report_lines(root: Path = ROOT) -> list[str]:
    out: list[str] = []
    for block in DEFAULT_BLOCKS:
        k = BLOCKS[block][0]
        frozen = root / BENCH / f"kakuna_vs_b_recheck_frozen_{block}_k{k}.jsonl"
        hpleaf = root / BENCH / f"kakuna_vs_b_recheck_hpleaf_{block}_k{k}.jsonl"
        if not frozen.exists():
            out.append(f"frozen vs Kakuna, {block}: not finished (no file under runs/bench)")
        else:
            scores = list(pair_scores(frozen).values())
            if scores:
                mean, ci = mean_ci(scores)
                out.append(f"frozen vs Kakuna, {block}: {100 * mean:.1f}% +- {100 * ci:.1f} over {len(scores)} pairs")
        if not hpleaf.exists():
            out.append(f"value network ablation, {block}: HP-rule leaf not finished")
        elif frozen.exists() and (diff := paired_difference(frozen, hpleaf)):
            m, c, n = diff
            out.append(f"value network ablation, {block}: frozen - HP-rule leaf = {100 * m:+.1f} +- {100 * c:.1f} "
                       f"over {n} pairs")
    for block in DEFAULT_BLOCKS:
        k = BLOCKS[block][0]
        fa = root / BENCH / f"kakuna_vs_b_{ablation_name('frozen', block)}_k{k}.jsonl"
        ha = root / BENCH / f"kakuna_vs_b_{ablation_name('hpleaf', block)}_k{k}.jsonl"
        if not (fa.exists() and ha.exists()):
            out.append(f"value network ablation, {ABLATION_PAIRS} pairs, {block}: not finished")
        elif diff := paired_difference(fa, ha):
            m, c, n = diff
            out.append(f"value network ablation, {ABLATION_PAIRS} pairs, {block}: frozen - HP-rule leaf = "
                       f"{100 * m:+.1f} +- {100 * c:.1f} over {n} pairs")
    for block in DEFAULT_BLOCKS:
        k = BLOCKS[block][0]
        base = root / BENCH / f"kakuna_vs_b_{ablation_name('frozen', block)}_k{k}.jsonl"
        new = root / BENCH / f"kakuna_vs_b_{ablation_name('opp3', block)}_k{k}.jsonl"
        if not (base.exists() and new.exists()):
            out.append(f"retrained opponent model, {ABLATION_PAIRS} pairs, {block}: not finished")
        elif diff := paired_difference(new, base):
            m, c, n = diff
            out.append(f"retrained opponent model, {ABLATION_PAIRS} pairs, {block}: opp_v3 - opp_v2 = "
                       f"{100 * m:+.1f} +- {100 * c:.1f} over {n} pairs")
    # A1: Greedy's long-term mode, offline (scripts/a1_offline.py and the head-to-heads), tagged measurement
    decisions = root / RECHECK / f"{A1_TAG}_decisions.json"
    if decisions.exists():
        d = json.loads(decisions.read_text(encoding="utf-8"))
        out.append(f"A1 decisions ({A1_TAG}): greedy_lt differs from greedy on {100 * d['differ_rate']:.2f}% of "
                   f"{d['decisions']} decisions")
        for move in ("spikes", "rapidspin", "substitute", "leechseed", "curse", "bellydrum", "explosion"):
            row = d["moves"].get(move)
            if row:
                out.append(f"  {move:11s} legal {row['legal']:6d}: greedy picks {row['greedy']:5d}, "
                           f"greedy_lt picks {row['greedy_lt']:5d}")
    else:
        out.append(f"A1 decisions ({A1_TAG}): not finished")
    scores = {}
    for name in (f"{A1_TAG}_greedy_lt_vs_maxdamage", f"{A1_TAG}_greedy_lt_vs_greedy", f"{A1_TAG}_greedy_lt_vs_random",
                 f"{A1_TAG}_greedy_vs_maxdamage", f"{A1_TAG}_greedy_vs_random"):
        path = root / RECHECK / f"{name}.json"
        if path.exists():
            summ = json.loads(path.read_text(encoding="utf-8"))["summary"]
            scores[name] = summ
            out.append(f"A1 {name}: A scores {100 * summ['score']:.1f}% +- {100 * summ['ci']:.1f} over "
                       f"{summ['pairs']} pairs")
        else:
            out.append(f"A1 {name}: not finished")
    if f"{A1_TAG}_greedy_lt_vs_maxdamage" in scores and f"{A1_TAG}_greedy_vs_maxdamage" in scores:
        ok1 = scores[f"{A1_TAG}_greedy_lt_vs_maxdamage"]["score"] >= scores[f"{A1_TAG}_greedy_vs_maxdamage"]["score"] - 0.02
        out.append(f"A1 criterion 1 (vs maxdamage, within 2 points of plain Greedy): {'PASS' if ok1 else 'FAIL'}")
    if f"{A1_TAG}_greedy_lt_vs_random" in scores and f"{A1_TAG}_greedy_vs_random" in scores:
        # criterion 2, revised Nov 9: no regression against plain Greedy on this block (the absolute 95% bar was not
        # reachable: plain Greedy scores 92.6% against random here)
        d = scores[f"{A1_TAG}_greedy_lt_vs_random"]["score"] - scores[f"{A1_TAG}_greedy_vs_random"]["score"]
        out.append(f"A1 criterion 2 (vs random, no regression: greedy_lt within 2 points of plain Greedy): "
                   f"{'PASS' if d >= -0.02 else 'FAIL'} ({100 * d:+.1f} points)")

    # A1 Kakuna screen, 1500 pairs per block, paired with the frozen 1500-pair baselines (same pairs and seeds).
    # Pre-registered bar: the difference at least +3 points, with its lower bound above 0, on both blocks.
    screen_ok = []
    for block in A1_SCREEN_TASKS:
        k = BLOCKS[block][0]
        scr = root / BENCH / f"kakuna_vs_b_a1screen_{block}_k{k}.jsonl"
        base = root / BENCH / f"kakuna_vs_b_{ablation_name('frozen', block)}_k{k}.jsonl"
        if not (scr.exists() and base.exists()):
            out.append(f"A1 screen, {ABLATION_PAIRS} pairs, {block}: not finished")
        elif diff := paired_difference(scr, base):
            m, c, n = diff
            screen_ok.append(m >= 0.03 and m - c > 0)
            out.append(f"A1 screen, {ABLATION_PAIRS} pairs, {block}: greedy_lt - frozen = {100 * m:+.1f} +- "
                       f"{100 * c:.1f} over {n} pairs")
    if len(screen_ok) == len(A1_SCREEN_TASKS):
        out.append(f"A1 screen verdict: {'PASS' if all(screen_ok) else 'FAIL'} "
                   f"(needs at least +3 with a lower bound above 0 on both blocks)")

    # R1 (category_rule=by_move) on fixed rules, paired with the 1500-pair frozen fixed control (post-fix code).
    # Same bar as the screens: at least +3 points, with the lower bound above 0.
    r1 = root / BENCH / f"kakuna_vs_b_{R1_NAME}_k0.jsonl"
    ctl = root / BENCH / f"kakuna_vs_b_{ablation_name('frozen', 'fixed')}_k0.jsonl"
    if not (r1.exists() and ctl.exists()):
        out.append(f"R1 by_move vs frozen, fixed, {ABLATION_PAIRS} pairs: not finished")
    elif diff := paired_difference(r1, ctl):
        m, c, n = diff
        out.append(f"R1 by_move vs frozen, fixed, {ABLATION_PAIRS} pairs: {100 * m:+.1f} +- {100 * c:.1f} over {n} pairs")
        out.append(f"R1 verdict: {'PASS' if m >= 0.03 and m - c > 0 else 'FAIL'} "
                   f"(needs at least +3 with a lower bound above 0)")

    # Hidden-team library, fixed rules, paired with the frozen 1500-pair control.
    lib = root / BENCH / f"kakuna_vs_b_{LIB_RUN}_k0.jsonl"
    if not (lib.exists() and ctl.exists()):
        out.append(f"Library ({LIB_NAME}) vs frozen, fixed, {ABLATION_PAIRS} pairs: not finished")
    elif diff := paired_difference(lib, ctl):
        m, c, n = diff
        out.append(f"Library ({LIB_NAME}) vs frozen, fixed, {ABLATION_PAIRS} pairs: {100 * m:+.1f} +- {100 * c:.1f} "
                   f"over {n} pairs")
        out.append(f"Library verdict: {'PASS' if m >= 0.03 and m - c > 0 else 'FAIL'} "
                   f"(needs at least +3 with a lower bound above 0)")

    # A4 Kakuna screen: the replay leaf with no v_at gate, 1500 pairs per block, paired with the frozen 1500-pair
    # baselines. Pre-registered bar as A1: at least +3 points with a lower bound above 0 on both blocks.
    a4_ok = []
    for block in A4_TASKS:
        k = BLOCKS[block][0]
        scr = root / BENCH / f"kakuna_vs_b_a4_{block}_k{k}.jsonl"
        base = root / BENCH / f"kakuna_vs_b_{ablation_name('frozen', block)}_k{k}.jsonl"
        if not (scr.exists() and base.exists()):
            out.append(f"A4 screen, {ABLATION_PAIRS} pairs, {block}: not finished")
        elif diff := paired_difference(scr, base):
            m, c, n = diff
            a4_ok.append(m >= 0.03 and m - c > 0)
            out.append(f"A4 screen, {ABLATION_PAIRS} pairs, {block}: replay leaf - frozen = {100 * m:+.1f} +- "
                       f"{100 * c:.1f} over {n} pairs")
    if len(a4_ok) == len(A4_TASKS):
        out.append(f"A4 verdict: {'PASS' if all(a4_ok) else 'FAIL'} "
                   f"(needs at least +3 with a lower bound above 0 on both blocks)")

    # A3 closer test: perfect hidden information vs the frozen control (same pairs). The hidden-team library is
    # reopened only if the ceiling clears the bar.
    a3 = root / BENCH / f"kakuna_vs_b_{A3_NAME}_k0.jsonl"
    if not (a3.exists() and ctl.exists()):
        out.append(f"A3 perfect information vs frozen, fixed, {ABLATION_PAIRS} pairs: not finished")
    elif diff := paired_difference(a3, ctl):
        m, c, n = diff
        out.append(f"A3 perfect information vs frozen, fixed, {ABLATION_PAIRS} pairs: {100 * m:+.1f} +- "
                   f"{100 * c:.1f} over {n} pairs")
        ok = m >= 0.03 and m - c > 0
        out.append(f"A3 verdict: {'CEILING ABOVE THE BAR (the library was then tested: see the Library line)' if ok else 'CLOSED: the ceiling is below the bar'} "
                   f"(needs at least +3 with a lower bound above 0)")

    for pilot in ("greedy", "search"):
        path = root / RECHECK / f"team_{pilot}.json"
        if not path.exists():
            out.append(f"team model vs random teams, {pilot} pilot: not finished")
            continue
        summ = json.loads(path.read_text(encoding="utf-8")).get("summary", {})
        d = summ.get("model-random")
        if d:
            # the gap is a difference of two win rates, in points; the two rates are shown for reference
            out.append(f"team model vs random teams, {pilot} pilot: model {100 * summ['model']['mean']:.1f}% vs "
                       f"random {100 * summ['random']['mean']:.1f}%, gap {100 * d['mean']:+.1f} points "
                       f"+- {100 * d['ci']:.1f}")
    for tag in ("fixed", "random"):
        path = root / RECHECK / f"sanity_{tag}.json"
        if not path.exists():
            out.append(f"sanity ({tag} rules): not finished")
            continue
        for r in json.loads(path.read_text(encoding="utf-8"))["results"]:
            out.append(f"sanity ({tag} rules) {r['a']} vs {r['b']}: {r['a']} wins {r['wins_a']} of {r['games']}, "
                       f"{r['wins_b']} {r['b']} wins, {r['ties']} ties")
    return out


# ----------------------------------------------------------------------------------------- checks
def check_specs() -> None:
    """Both bot specs parse and load, and the team model exists (fails early, before any shard server starts)."""
    from battle_bot.adaptive import parse_spec
    from battle_bot.h2h import check_bot
    for spec in (FROZEN_SPEC, HP_LEAF_SPEC, A1_SCREEN_SPEC):
        parse_spec(spec)
        check_bot(spec)
    if not (ROOT / TEAM_MODEL).exists():
        raise SystemExit(f"team model not found: {TEAM_MODEL}")
    print("specs ok")


# ----------------------------------------------------------------------------------------- CLI
def _pairs(args) -> int:
    if args.pairs is not None:
        return args.pairs
    if args.step in ("ablation", "a1screen", "r1", "a3", "a4", "lib") or any(getattr(args, a, None) is not None
                                                    for a in ("ablation_task", "opp3_task", "a1screen_task", "a4_task")):
        return ABLATION_PAIRS
    return 400


def _plan(args) -> None:
    print("#!/usr/bin/env bash\n# recheck plan: run from the repo root with the environment sourced (scripts/env.sh)")
    pairs = _pairs(args)
    jobs = jobs_for(args.step, args.block, pairs, args.games) if args.step else \
        [j for t in range(len(TASKS)) for j in task_jobs(t, pairs, args.games)]
    for job in jobs:
        status = "  # complete, would be skipped" if job.done() else ""
        prefix = "".join(f"{k}={shlex.quote(v)} " for k, v in job.env)
        print(f"# {job.step}/{job.name}{status}\n{prefix}{shlex.join(job.argv)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="print the commands")
    p_run = sub.add_parser("run", help="run one step, block or array task (skips complete jobs)")
    p_check = sub.add_parser("check", help="check the bot specs and the team model")
    sub.add_parser("report", help="print the comparisons from the finished files")
    for p in (p_plan, p_run):
        p.add_argument("--step", choices=STEPS)
        p.add_argument("--block", help="block or arm for the step (validated by the step)")
        p.add_argument("--pairs", type=int, default=None,
                       help="Kakuna pairs per block (default 400; the ablation step defaults to 1500)")
        p.add_argument("--games", type=int, default=400, help="eval_bots and team_eval games")
    p_run.add_argument("--task", type=int, help="PACE array index (see TASKS)")
    p_run.add_argument("--ablation-task", type=int, help="PACE array index for the 1500-pair ablation (ABLATION_TASKS)")
    p_run.add_argument("--opp3-task", type=int, help="PACE array index for the retrained-model bench (OPP3_TASKS)")
    p_run.add_argument("--a1screen-task", type=int, help="PACE array index for the A1 Kakuna screen (A1_SCREEN_TASKS)")
    p_run.add_argument("--a4-task", type=int, help="PACE array index for the A4 Kakuna screen (A4_TASKS)")
    args = ap.parse_args(argv)

    if args.cmd == "plan":
        _plan(args)
    elif args.cmd == "check":
        check_specs()
    elif args.cmd == "report":
        print("\n".join(report_lines()))
    elif args.cmd == "run":
        pairs = _pairs(args)
        if args.a1screen_task is not None:
            jobs = a1screen_task_jobs(args.a1screen_task, pairs)
        elif args.a4_task is not None:
            jobs = a4_task_jobs(args.a4_task, pairs)
        elif args.opp3_task is not None:
            jobs = opp3_task_jobs(args.opp3_task, pairs)
        elif args.ablation_task is not None:
            jobs = ablation_task_jobs(args.ablation_task, pairs)
        elif args.task is not None:
            jobs = task_jobs(args.task, pairs, args.games)
        elif args.step:
            jobs = jobs_for(args.step, args.block, pairs, args.games)
        else:
            ap.error("run needs --step or --task")
        return run_jobs(jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
