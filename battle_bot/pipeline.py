"""The whole RL battle-bot pipeline behind one command (replaces copy-pasting command.md section 5).

    python -m battle_bot.pipeline --profile smoke            # ~5-10 min: checks that every stage is wired up
    python -m battle_bot.pipeline --profile quick            # a couple of hours on 8 cores
    python -m battle_bot.pipeline --profile full             # overnight
    python -m battle_bot.pipeline --profile full --dry-run   # print every command, run nothing

The bot is a SEARCH (it guesses the opponent's hidden information, plays each candidate move a few turns ahead in every
guess, and judges where it ends up) with a value network learned by reinforcement learning:

  judge0        learn the value network from many Greedy-vs-Greedy games (result targets: who won)
  hp_eval       the FAST search (4 rollouts x 2 steps) with the fixed HP rule instead of a learned judge: the control arm
  base_eval     the FAST search with the first value network vs Greedy: the base policy
  judge_loop    approximate policy iteration with temporal-difference learning: games played by the search with the
                current value network teach the next one (TD(lambda) targets mix the real result with the previous
                network's predictions); keep the iteration that wins most against Greedy
  judge_gate    Phase 1 go / no-go on fresh games no judge was trained or selected on: does the best learned judge beat
                the HP rule (paired, same games), and did the RL iterations beat the first judge?

The stages after the gate build on its verdict (--search-judge auto): rollout ends are scored by the learned judge only
if it PASSed, otherwise by the HP rule, which is free and was measured at least as strong. They search with
--play-preset (default `sharp`: 8 rollouts x 2 steps over Greedy's top 6 moves, the strongest budget measured):
  sweep         compare search budgets against the play preset: picks the deep add-on among the costlier ones
  export_search write checkpoints/best/bot.json (what the lobby's Search Bot reads)
  net_clone, net_loop, export   OPTIONAL (--with-net): also train a policy network by imitating the search (DAgger), with a
                kill switch; export adds it to bot.json only if, paired on the same games, it does not hurt the search.
                --random-rules-share puts the labels on sampled rule sets (and the evaluations with them, --eval-rules);
                --net-role proposer lets the network only add a candidate move, so it can not drag the search down

``--only`` / ``--skip`` / ``--from`` take the stage names. Every command is logged to runs/<name>/logs/. The pipeline keeps no
state besides its output files: a step whose output exists is skipped, so after a crash, a Ctrl+C or a reboot the same
command continues where it stopped (``--force`` recomputes). Evaluations use fixed seeds and paired sides, so numbers are
comparable between steps and two evaluations can be compared game by game (``paired.py``). Evaluation seeds
(``--eval-seed``) and gate seeds (``--gate-seed``) are kept apart from every training game's seed: the same seed replays
the same team pair, so overlapping seeds would test a judge on matchups it was trained on.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import paired
from .search import POLICY_ROLES, PRESETS

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["tests", "judge0", "hp_eval", "base_eval", "judge_loop", "judge_gate", "sweep", "export_search", "net_clone",
          "net_loop", "export"]
NET_STAGES = ("net_clone", "net_loop")
PHASE1_STAGES = "judge0,hp_eval,base_eval,judge_loop,judge_gate"

# numbers per profile; times are for 8 cores (+ a GPU for the network stages), +-50%
PROFILES: dict[str, dict[str, Any]] = {
    "smoke": dict(judge0_games=40, eval_games=4, judge_iters=1, judge_games=4, gate_games=4, sweep=["fast"],
                  sweep_games=4, bc_games=20, bc_epochs=1, net_iters=1, label_games=4, shard_games=2, train_epochs=1,
                  net_eval_games=8, curve=False),
    "quick": dict(judge0_games=3000, eval_games=200, judge_iters=2, judge_games=500, gate_games=400,
                  sweep=["sharp_deep", "default"], sweep_games=200, bc_games=10000, bc_epochs=8, net_iters=1,
                  label_games=1500, shard_games=20, train_epochs=4, net_eval_games=500, curve=True),
    "full": dict(judge0_games=6000, eval_games=400, judge_iters=3, judge_games=1500, gate_games=800,
                 sweep=["sharp_deep", "default", "deep", "long"], sweep_games=300, bc_games=10000, bc_epochs=12,
                 net_iters=3, label_games=6000, shard_games=20, train_epochs=4, net_eval_games=1000, curve=True),
}


OVERRIDABLE = ("judge0_games", "judge_games", "eval_games", "gate_games", "sweep_games", "label_games",
               "net_eval_games")


class StageError(RuntimeError):
    pass


class Ctx:
    """Paths, settings and the helpers every stage uses."""

    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.prof = dict(PROFILES[a.profile])
        for key in OVERRIDABLE:                                  # --eval-games 100 etc.: a faster, noisier look
            if getattr(a, key, None):
                self.prof[key] = getattr(a, key)
        self.run = (ROOT / a.runs_dir / a.name).resolve()
        self.workers = a.workers
        self.model = a.judge_model
        self.ext = ".npz" if a.judge_model == "neural" else ".json"          # file type of the value network
        self.device = a.device
        self.dry = a.dry_run
        self.force = a.force
        self.play = a.play_preset
        rules = a.eval_rules if a.eval_rules != "auto" else ("random" if a.random_rules_share > 0 else "preset")
        self.eval_random = rules == "random"                      # the network's evaluations: sampled rule sets
        self.env = {**os.environ, "PYTHONUNBUFFERED": "1", "KMP_DUPLICATE_LIB_OK": "TRUE"}   # the Windows + Anaconda OpenMP clash
        self.t0 = time.time()

    def p(self, *parts: str) -> Path:
        return self.run.joinpath(*parts)

    def say(self, msg: str) -> None:
        print(f"[{(time.time() - self.t0) / 60:6.1f} min] {msg}", flush=True)

    def step(self, label: str, outputs: list[Path], module: str, *args: Any, log: str | None = None) -> bool:
        """Run ``python -m module args`` unless every output exists; True when it ran."""
        if outputs and not self.force and all(o.exists() for o in outputs) and not self.dry:
            self.say(f"skip {label}: already done ({outputs[0].name})")
            return False
        cmd = [sys.executable, "-u", "-m", module, *[str(x) for x in args]]
        self.say(f"{label}: {shlex.join(cmd[3:])}" if not self.dry else f"DRY RUN  {label}: {shlex.join(cmd[2:])}")
        if self.dry:
            return False
        (self.run / "logs").mkdir(parents=True, exist_ok=True)
        with open(self.run / "logs" / f"{log or label}.log", "a", encoding="utf-8") as lf:
            lf.write(f"\n$ {shlex.join(cmd)}\n")
            proc = subprocess.Popen(cmd, cwd=ROOT, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                print("    " + line, end="", flush=True)                 # live even when our output is piped / logged
                lf.write(line)
            rc = proc.wait()
        if rc != 0:
            raise StageError(f"{label} failed (exit code {rc}); see {self.run / 'logs' / ((log or label) + '.log')}")
        missing = [o for o in outputs if not o.exists()]
        if missing:
            raise StageError(f"{label} finished but did not write {missing[0]}")
        return True

    def result(self, path: Path, default: dict | None = None) -> dict:
        """A results JSON; in a dry run (no files) a neutral stand-in so the later stages can still be printed."""
        if path.exists():
            return json.loads(path.read_text())
        if self.dry:
            return default or {"win_rate": 0.5, "ci95": 0.05, "games": 0, "seconds": 0.0}
        raise StageError(f"missing result file {path}")


def pct(r: dict) -> str:
    return f"{r['win_rate']:.1%} +- {r['ci95']:.1%}"


# ---------------------------------------------------------------------------------------------------------- stages
def stage_tests(c: Ctx) -> None:
    c.step("tests", [], "pytest", "-q", "-x", "-k", "bb_ or tactical or search or value or action_head or clone or web",
           log="tests")


def stage_judge0(c: Ctx) -> None:
    out, data = c.p("checkpoints", f"value_it0{c.ext}"), c.p("data", "value", "it0.npz")
    if c.a.judge0:                                           # reuse a judge you already trained
        if not c.a.judge0.endswith(c.ext):
            raise StageError(f"--judge0 {c.a.judge0} is not a {c.ext} file: a {c.model} judge was asked for "
                             f"(use --judge-model {'logistic' if c.ext == '.json' else 'neural'} or leave --judge0 out)")
        if not c.dry and not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(c.a.judge0, out)
            if c.a.judge0_data:
                data.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(c.a.judge0_data, data)
        c.say(f"judge0: reusing {c.a.judge0}")
        return
    c.step("judge0", [out, data], "battle_bot.train_value", "--model", c.model, "--games", c.prof["judge0_games"],
           "--workers", c.workers, "--td-lambda", c.a.td_lambda, "--save-data", data, "--out", out,
           "--metrics-json", c.p("results", "judge_it0_metrics.json"))


def _search_eval(c: Ctx, label: str, preset: str, value: Path | None, games: int, *extra: Any,
                 seed: int | None = None, random_rules: bool = False) -> dict:
    """``search_eval`` of the search scoring rollout ends with ``value`` (None: the HP rule) on the evaluation seeds
    (``seed``: other seeds, e.g. the gate's); ``random_rules``: every game under a sampled rule set."""
    out = c.p("results", f"{label}.json")
    judge = ["--value", value] if value is not None else []
    rules = ["--random-rules-share", 1.0] if random_rules else []
    c.step(label, [out], "battle_bot.search_eval", "--games", games, "--workers", c.workers, "--search-preset", preset,
           *judge, "--seed", c.a.eval_seed if seed is None else seed, "--json", out, *rules, *extra)
    r = c.result(out)
    if not c.dry:
        c.say(f"  {label}: search wins {pct(r)} vs Greedy ({r['wins']}-{r['losses']}-{r['ties']}), "
              f"{r['seconds'] / max(1, r['games']):.1f} s/game on {c.workers} workers")
    return r


def _say_paired(c: Ctx, r: dict, label: str, other: str, other_label: str) -> dict | None:
    """Print ``label`` minus the evaluation ``results/<other>.json`` on the games both played (None if unavailable)."""
    f = c.p("results", f"{other}.json")
    if c.dry or not f.exists():
        return None
    cmp = paired.compare(r, json.loads(f.read_text()))
    if cmp is not None:
        c.say("  paired: " + paired.describe(cmp, label, other_label))
    return cmp


def stage_hp_eval(c: Ctx) -> None:
    _search_eval(c, "hp_eval", "fast", None, c.prof["eval_games"])


def stage_base_eval(c: Ctx) -> None:
    r = _search_eval(c, "base_eval", "fast", c.p("checkpoints", f"value_it0{c.ext}"), c.prof["eval_games"])
    _say_paired(c, r, "judge it0", "hp_eval", "HP rule")


def best_judge(c: Ctx) -> tuple[Path, float, int]:
    """(path, win rate, iteration) of the judge with the best fast-search evaluation so far (ties: the later one)."""
    best = (c.p("checkpoints", f"value_it0{c.ext}"), c.result(c.p("results", "base_eval.json"))["win_rate"], 0)
    for k in range(1, c.prof["judge_iters"] + 1):
        f, e = c.p("checkpoints", f"value_it{k}{c.ext}"), c.p("results", f"judge_eval_it{k}.json")
        if f.exists() and e.exists():
            wr = json.loads(e.read_text())["win_rate"]
            if wr >= best[1]:
                best = (f, wr, k)
    return best


def stage_judge_loop(c: Ctx) -> None:
    """Policy iteration on the judge: the fast search plays with the best judge, the next judge learns from its games."""
    stale = 0
    for k in range(1, c.prof["judge_iters"] + 1):
        path, wr_best, it_best = best_judge(c)
        model, data = c.p("checkpoints", f"value_it{k}{c.ext}"), c.p("data", "value", f"it{k}.npz")
        earlier = [str(c.p("data", "value", f"it{j}.npz")) for j in range(k) if c.p("data", "value", f"it{j}.npz").exists()
                   or c.dry]
        c.step(f"judge_it{k}_train", [model, data], "battle_bot.train_value", "--model", c.model, "--games",
               c.prof["judge_games"], "--workers", c.workers, "--source", "search", "--search-preset", "fast", "--value", path,
               "--td-lambda", c.a.td_lambda, "--data", *earlier, "--save-data", data, "--out", model, "--seed", k,
               "--metrics-json", c.p("results", f"judge_it{k}_metrics.json"))
        r = _search_eval(c, f"judge_eval_it{k}", "fast", model, c.prof["eval_games"])
        _say_paired(c, r, f"judge it{k}", "hp_eval", "HP rule")
        _say_paired(c, r, f"judge it{k}", "base_eval" if it_best == 0 else f"judge_eval_it{it_best}", f"judge it{it_best}")
        if r["win_rate"] > wr_best:
            stale = 0
        else:
            stale += 1
            c.say(f"  judge iteration {k} did not beat iteration {it_best} ({r['win_rate']:.1%} vs {wr_best:.1%})")
            if stale >= 2 and not c.dry:
                c.say("  two iterations without improvement: stopping the judge loop")
                break
    path, wr, it = best_judge(c)
    c.say(f"best judge: iteration {it} ({wr:.1%} vs Greedy with the fast search) -> {path.name}")


def search_judge(c: Ctx) -> tuple[Path | None, str]:
    """(value network, description) the stages after Phase 1 score rollout ends with; None = the HP rule.

    The gate decides: a judge that did not clearly beat the HP rule on fresh games is left out, since the HP rule is
    free and measured at least as strong. ``--search-judge`` overrides the decision either way."""
    mode = c.a.search_judge
    if mode == "hp":
        return None, "the HP rule (--search-judge hp)"
    if mode == "learned":
        path, _, it = best_judge(c)
        return path, f"the learned judge it{it} (--search-judge learned)"
    gate = c.p("results", "judge_gate.json")
    verdict = json.loads(gate.read_text()).get("verdict") if gate.exists() else None
    if verdict == "PASS":
        path, _, it = best_judge(c)
        return path, f"the learned judge it{it} (Phase 1 gate: PASS)"
    return None, f"the HP rule (Phase 1 gate: {verdict or 'not run'})"


def _gate_summary(r: dict) -> dict:
    return {k: r[k] for k in ("win_rate", "ci95", "wins", "losses", "ties", "games") if k in r}


def stage_judge_gate(c: Ctx) -> None:
    """Phase 1 go / no-go. The best judge was picked on the evaluation seeds, so its win rate there is flattered; this
    replays fresh games (``--gate-seed``) with the HP rule, the best judge and (if a later iteration won) the first
    judge, and compares them game by game."""
    games, seed = c.prof["gate_games"], c.a.gate_seed
    path, _, it = best_judge(c)
    hp = _search_eval(c, "gate_hp", "fast", None, games, seed=seed)
    best = _search_eval(c, "gate_best", "fast", path, games, seed=seed)
    out: dict[str, Any] = {"games": games, "seed": seed, "best_iteration": it, "best_judge": str(path),
                           "hp_rule": _gate_summary(hp), "best": _gate_summary(best),
                           "best_vs_hp": paired.compare(best, hp)}
    if it > 0:
        first = _search_eval(c, "gate_it0", "fast", c.p("checkpoints", f"value_it0{c.ext}"), games, seed=seed)
        out.update(it0=_gate_summary(first), best_vs_it0=paired.compare(best, first), it0_vs_hp=paired.compare(first, hp))
    if c.dry:
        return
    cmp = out["best_vs_hp"]
    out["verdict"] = {"better": "PASS", "worse": "FAIL"}.get(cmp["verdict"], "INCONCLUSIVE") if cmp else "INCONCLUSIVE"
    c.p("results").mkdir(parents=True, exist_ok=True)
    c.p("results", "judge_gate.json").write_text(json.dumps(out, indent=2))
    c.say("  " + paired.describe(cmp, f"best judge (it{it})", "HP rule"))
    if it > 0:
        c.say("  " + paired.describe(out["best_vs_it0"], f"best judge (it{it})", "first judge (it0)"))
    c.say(f"PHASE 1 GATE: {out['verdict']} - " + {
        "PASS": "the learned judge makes the search clearly stronger than the HP rule",
        "FAIL": "the learned judge makes the search clearly weaker than the HP rule",
        "INCONCLUSIVE": f"no clear difference on {games} games; raise --gate-games (and add --force) to measure "
                        "a smaller effect"}[out["verdict"]])
    _report(c, None, None, "")


def _sweep_presets(c: Ctx) -> list[str]:
    """The play preset first (the reference), then the profile's budgets."""
    return list(dict.fromkeys([c.play, *c.prof["sweep"]]))


def stage_sweep(c: Ctx) -> None:
    """Search budgets with the leaf scorer the later stages use; the play preset is the reference the deeper add-on
    is picked against."""
    value, desc = search_judge(c)
    c.say(f"  rollout ends scored by {desc}")
    for preset in _sweep_presets(c):
        out = c.p("results", f"sweep_{preset}.json")
        if out.exists() and not c.force and not c.dry:
            had = json.loads(out.read_text()).get("value") or ""
            if Path(had).name != (value.name if value else ""):
                raise StageError(f"{out.name} was scored by {had or 'the HP rule'}, the sweep now uses {desc}; "
                                 "add --force to measure it again")
        _search_eval(c, f"sweep_{preset}", preset, value, c.prof["sweep_games"])


def _bot_json(c: Ctx, net: Path | None) -> dict:
    """Content of checkpoints/best/bot.json from the sweep (and the network, if given)."""
    value, desc = search_judge(c)
    sweep = {p: c.result(c.p("results", f"sweep_{p}.json")) for p in _sweep_presets(c)}
    per_game = {p: r["seconds"] / max(1, r["games"]) for p, r in sweep.items()}
    deeper = {p: r for p, r in sweep.items() if p != c.play and per_game[p] > per_game[c.play]}   # costlier only
    deep = max(deeper, key=lambda p: deeper[p]["win_rate"]) if deeper else c.play
    return {"preset": c.play, "deep_preset": deep, "value": f"checkpoints/best/value{c.ext}" if value else "",
            "policy_checkpoint": "checkpoints/best/net.pt" if net else None,
            "overrides": {"policy_role": c.a.net_role} if net else {},
            "built_by": "battle_bot.pipeline", "rollout_ends": desc,
            "evaluation_vs_greedy": {p: {"win_rate": r["win_rate"], "ci95": r["ci95"], "games": r["games"],
                                         "seconds_per_game": per_game[p]} for p, r in sweep.items()}}


def _write_best(c: Ctx, net: Path | None) -> Path:
    best = ROOT / "checkpoints" / "best"
    cfg = _bot_json(c, net)
    if c.dry:
        c.say(f"DRY RUN  would write {best / 'bot.json'}: {json.dumps({k: cfg[k] for k in ('preset', 'deep_preset', 'value', 'policy_checkpoint')})}")
        return best / "bot.json"
    best.mkdir(parents=True, exist_ok=True)
    for stale in best.glob("value.*"):                       # a judge from an earlier run (or of the other kind)
        stale.unlink()
    value, _ = search_judge(c)
    if value is not None:
        shutil.copy2(value, best / f"value{c.ext}")
    if net:
        shutil.copy2(net, best / "net.pt")
    elif (best / "net.pt").exists():
        (best / "net.pt").unlink()
    (best / "bot.json").write_text(json.dumps(cfg, indent=2))
    (c.run / "bot.json").write_text(json.dumps(cfg, indent=2))
    c.say(f"wrote {best / 'bot.json'} (search: {cfg['preset']}, deep add-on: {cfg['deep_preset']}, rollout ends: "
          f"{cfg['rollout_ends']}, network: {'yes, as ' + c.a.net_role if net else 'no'})")
    return best / "bot.json"


def stage_export_search(c: Ctx) -> None:
    _write_best(c, None)


def stage_net_clone(c: Ctx) -> None:
    clone = Path(c.a.clone) if c.a.clone else ROOT / "checkpoints" / "bc_gen3ou.pt"
    if clone.exists():
        c.say(f"net_clone: using {clone}")
        return
    data = ROOT / "data" / "bc" / "gen3ou"
    c.step("clone_data", [data / "meta.json"], "battle_bot.collect_bc", "--games", c.prof["bc_games"], "--workers",
           c.workers, "--maxdamage-share", 0.25, "--out", data)
    c.step("clone_train", [clone], "battle_bot.train_bc", "--data", data, "--epochs", c.prof["bc_epochs"], "--batch-size",
           512, "--lr", 5e-4, "--num-workers", min(4, c.workers), "--device", c.device, "--out", clone)


def _merge_labels(c: Ctx, k: int, share: float = 1.0) -> Path:
    """One folder holding the label shards of iterations 1..k (hard links / copies; ``share``: the first part only)."""
    name = "merged" if share >= 1.0 else f"merged_{int(share * 100)}"
    dst = c.p("data", "search", name)
    if c.dry:
        return dst
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    n = 0
    for j in range(1, k + 1):
        src = c.p("data", "search", f"it{j}")
        files = sorted(f for f in src.glob("shard-*.npz") if not f.name.endswith(".tmp.npz"))
        files = files[: max(1, int(len(files) * share))] if share < 1.0 else files
        for f in files:
            target = dst / f"shard-{n:05d}.npz"
            try:
                os.link(f, target)
            except OSError:
                shutil.copy2(f, target)
            n += 1
        if j == 1:
            shutil.copy2(src / "meta.json", dst / "meta.json")
    return dst


def stage_net_loop(c: Ctx) -> None:
    """Track B: can the network alone reach the target? Each iteration: fast-search labels on the network's own
    positions (DAgger), training on everything so far, an evaluation alone against Greedy and one inside the search.
    The first iteration also trains on a quarter of the data, so the report shows whether more labels help."""
    if importlib.util.find_spec("torch") is None and not c.dry:
        c.say("net_loop skipped: PyTorch is not installed")
        return
    pr, a = c.prof, c.a
    clone = Path(a.clone) if a.clone else ROOT / "checkpoints" / "bc_gen3ou.pt"
    judge, desc = search_judge(c)
    judge_args = ["--value", judge] if judge is not None else []
    anchor = ["--greedy-anchor", a.greedy_anchor] if a.greedy_anchor is not None else []
    games = pr["net_eval_games"]
    c.say(f"  labels: {c.play} search, rollout ends scored by {desc}, network as {a.net_role}, "
          f"{a.random_rules_share:.0%} random rules; evaluations on {'random rules' if c.eval_random else 'the preset'}")

    def alone(label: str, net: Path) -> dict:
        out = c.p("results", f"{label}.json")
        rules = ["--rules", "random"] if c.eval_random else []
        c.step(label, [out], "battle_bot.compare", "--checkpoint", net, "--opponents", "greedy", "-n", games, "--workers",
               c.workers, "--json", out, *rules)
        r = c.result(out, {"results": {"greedy": {"win_rate": 0.5, "ci95": 0.05, "wins": 0, "losses": 0, "draws": 0}}})
        r = r["results"]["greedy"]
        c.say(f"  {label}: network alone beats Greedy {pct(r)}")
        return r

    prev, prev_wr = clone, alone("net_0_alone", clone)["win_rate"]
    best_net, best_wr = clone, prev_wr
    for k in range(1, pr["net_iters"] + 1):
        labels, net = c.p("data", "search", f"it{k}"), c.p("checkpoints", f"net_{k}.pt")
        c.step(f"net_{k}_labels", [labels / f"shard-{(pr['label_games'] - 1) // pr['shard_games']:05d}.npz"],
               "battle_bot.collect_search", "--games", pr["label_games"], "--workers", c.workers, "--shard-games",
               pr["shard_games"], "--search-preset", c.play, *judge_args, "--targets", a.net_targets,
               "--play", "network", "--base-checkpoint", prev, "--policy-role", a.net_role,
               "--random-rules-share", a.random_rules_share, "--out", labels, "--seed", k,
               "--json", c.p("results", f"net_{k}_labels.json"))
        merged = _merge_labels(c, k)
        c.step(f"net_{k}_train", [net], "battle_bot.train_bc", "--data", merged, "--init", prev, "--action-head",
               "--epochs", pr["train_epochs"], "--batch-size", 512, "--lr", 1e-4, "--num-workers", min(4, c.workers),
               "--device", c.device, "--out", net, "--seed", k, *anchor)
        r = alone(f"net_{k}_alone", net)
        _search_eval(c, f"net_{k}_in_search", c.play, judge, games // 2 or 1, "--policy-checkpoint", net,
                     "--policy-role", a.net_role, random_rules=c.eval_random)
        if k == 1 and pr["curve"]:
            quarter = _merge_labels(c, 1, 0.25)
            net25 = c.p("checkpoints", "net_1_quarter.pt")
            c.step("net_1_quarter_train", [net25], "battle_bot.train_bc", "--data", quarter, "--init", clone,
                   "--action-head", "--epochs", pr["train_epochs"], "--batch-size", 512, "--lr", 1e-4, "--num-workers",
                   min(4, c.workers), "--device", c.device, "--out", net25, "--seed", 1, *anchor)
            r25 = alone("net_1_quarter_alone", net25)
            c.say(f"  data check: 25% of the labels {r25['win_rate']:.1%} -> 100% {r['win_rate']:.1%} "
                  f"({100 * (r['win_rate'] - r25['win_rate']):+.1f} points)")
        if r["win_rate"] > best_wr:
            best_net, best_wr = net, r["win_rate"]
        if r["win_rate"] >= a.net_target:
            c.say(f"  TARGET REACHED: the network alone beats Greedy {r['win_rate']:.1%} (target {a.net_target:.0%})")
            break
        gain = r["win_rate"] - prev_wr
        if gain < a.net_gate:
            c.say(f"  KILL SWITCH: iteration {k} gained {100 * gain:+.1f} points (needs {100 * a.net_gate:+.1f}); "
                  "more labels of this kind are not moving the network alone - stopping Track B")
            break
        prev, prev_wr = net, r["win_rate"]
    c.say(f"net_loop: best network alone {best_wr:.1%} vs Greedy ({best_net.name}), target {a.net_target:.0%}")


def best_net(c: Ctx) -> tuple[Path | None, dict | None]:
    """The trained network (not the clone) with the best win rate alone, and its record."""
    best: tuple[Path | None, dict | None] = (None, None)
    for k in range(1, c.prof["net_iters"] + 1):
        net, res = c.p("checkpoints", f"net_{k}.pt"), c.p("results", f"net_{k}_alone.json")
        if net.exists() and res.exists():
            r = json.loads(res.read_text())["results"]["greedy"]
            if best[1] is None or r["win_rate"] >= best[1]["win_rate"]:
                best = (net, r)
    return best


def stage_export(c: Ctx) -> None:
    """Put the network into bot.json only when the search with it is not worse than the search without it."""
    net, alone = best_net(c)
    use = None
    note = "no trained network"
    if net is not None or c.dry:
        k = int(net.stem.split("_")[1]) if net else 1
        with_net = c.result(c.p("results", f"net_{k}_in_search.json"))
        # the same search, games, seeds and rules as net_k_in_search, without the network: a paired comparison
        base = _search_eval(c, "final_no_net", c.play, search_judge(c)[0], max(1, c.prof["net_eval_games"] // 2),
                            random_rules=c.eval_random)
        cmp = None if c.dry else paired.compare(with_net, base)
        diff = cmp["diff"] if cmp else with_net["win_rate"] - base["win_rate"]
        ok = diff >= -0.01
        note = (f"search with the network {pct(with_net)} vs without {pct(base)}"
                + (f" (paired: {cmp['diff']:+.1%} +- {cmp['ci95']:.1%})" if cmp else "") + ": "
                + ("network included" if ok else "network left out (it did not help the search)"))
        use = net if ok else None
        c.say("export: " + note)
    _write_best(c, use)
    _report(c, net, alone, note)


def _report(c: Ctx, net: Path | None, alone: dict | None, note: str) -> None:
    if c.dry:
        return
    rows = []
    for f in sorted(c.p("results").glob("*.json")):
        r = json.loads(f.read_text())
        r = r.get("results", {}).get("greedy", r)
        if "win_rate" in r:
            rows.append(f"| {f.stem} | {r['win_rate']:.1%} +- {r['ci95']:.1%} | {r.get('games', r.get('n', ''))} |")
    try:
        _, _, it = best_judge(c)
        _, desc = search_judge(c)
    except StageError:                                       # no judge evaluated in this run folder yet
        it, desc = None, "the HP rule (no judge evaluated)"
    lines = ["# Pipeline report", "", f"profile `{c.a.profile}`, run `{c.a.name}`, {c.model} value network, "
             f"{(time.time() - c.t0) / 60:.0f} min this session", "",
             "| result | win rate vs Greedy | games |", "|---|---|---|", *rows, "", "## Where things stand", ""]
    gate_file = c.p("results", "judge_gate.json")
    if gate_file.exists():
        g = json.loads(gate_file.read_text())
        lines.append(f"- Phase 1 gate: **{g['verdict']}** - "
                     + paired.describe(g["best_vs_hp"], f"best judge (it{g['best_iteration']})", "HP rule"))
    lines.append(f"- the stages after Phase 1 use the `{c.play}` search, rollout ends scored by {desc}")
    best_file = None if it is None else c.p("results", "base_eval.json" if it == 0 else f"judge_eval_it{it}.json")
    if best_file is not None and best_file.exists():
        r = json.loads(best_file.read_text())
        lines.append(f"- fast search + best judge (iteration {it}): {pct(r)} vs Greedy - picked as the best on these "
                     "same evaluation seeds, so flattered; the gate's fresh games are the honest number")
    for p in _sweep_presets(c):
        f = c.p("results", f"sweep_{p}.json")
        if f.exists():
            r = json.loads(f.read_text())
            lines.append(f"- search budget `{p}` ({r['seconds'] / max(1, r['games']):.1f} s/game on {c.workers} workers): {pct(r)}")
    for f in sorted(c.p("results").glob("net_*_labels.json")):
        r = json.loads(f.read_text())
        # the move each label was compared with: the network's own as the base policy, Greedy's as a proposer
        own = "the network's own move" if (r.get("config") or {}).get("policy_role", "base") == "base" else "Greedy's move"
        lines.append(f"- {f.stem}: {r['labels']} labels, {r['differs_share']:.1%} differ from {own} "
                     f"(what the network can learn from them), {r['random_rules_share']:.0%} random rules")
    lines += ["", "## Phase 1: does the learned judge beat the HP rule? (paired, same games)", ""]
    hp_file = c.p("results", "hp_eval.json")
    if hp_file.exists():
        hp = json.loads(hp_file.read_text())
        lines.append(f"- evaluation seeds: HP rule {pct(hp)}")
        for k in range(0, c.prof["judge_iters"] + 1):
            f = c.p("results", "base_eval.json" if k == 0 else f"judge_eval_it{k}.json")
            if f.exists():
                lines.append(f"  - judge it{k}: " + paired.describe(paired.compare(json.loads(f.read_text()), hp),
                                                                     f"it{k}", "HP rule"))
    gate_file = c.p("results", "judge_gate.json")
    if gate_file.exists():
        g = json.loads(gate_file.read_text())
        lines.append(f"- gate on fresh games ({g['games']} per arm, seed {g['seed']}): **{g['verdict']}**")
        lines.append("  - " + paired.describe(g["best_vs_hp"], f"best judge (it{g['best_iteration']})", "HP rule"))
        if g.get("best_vs_it0"):
            lines.append("  - " + paired.describe(g["best_vs_it0"], f"best judge (it{g['best_iteration']})", "first judge"))
    lines += ["", "## The learned value network (held-out games: lower log loss is better)", ""]
    for f in sorted(c.p("results").glob("judge_it*_metrics.json")):
        m = json.loads(f.read_text())
        learned = f"neural {m['neural_ll']:.3f} / {m['neural_acc']:.1%}, " if "neural_ll" in m else ""
        lines.append(f"- {f.stem.replace('_metrics', '')}: {learned}12-number logistic {m['logistic_ll']:.3f} / "
                     f"{m['logistic_acc']:.1%}, HP rule {m['hp_ll']:.3f} / {m['hp_acc']:.1%} ({m['positions']} positions)")
    if c.a.with_net:
        lines += ["", "## Optional policy network", ""]
        lines.append(f"- network alone: {pct(alone)} (goal {c.a.net_target:.0%}) - {net.name}" if alone
                     else "- network alone: not trained in this run")
        lines.append(f"- {note}")
    text = "\n".join(lines) + "\n"
    (c.run / "report.md").write_text(text)
    c.say("report written to " + str(c.run / "report.md"))
    print("\n" + text)


STAGE_FUNCS = {"tests": stage_tests, "judge0": stage_judge0, "hp_eval": stage_hp_eval, "base_eval": stage_base_eval,
               "judge_loop": stage_judge_loop, "judge_gate": stage_judge_gate, "sweep": stage_sweep,
               "export_search": stage_export_search, "net_clone": stage_net_clone, "net_loop": stage_net_loop,
               "export": stage_export}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the whole RL battle-bot pipeline", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="stages: " + ", ".join(STAGES))
    p.add_argument("--profile", choices=sorted(PROFILES), default="quick", help="smoke (minutes) | quick (hours) | full (overnight)")
    p.add_argument("--name", default="main", help="run folder name under --runs-dir")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() or 1), help="CPU processes")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu (network training)")
    p.add_argument("--only", default="", help="comma-separated stages to run")
    p.add_argument("--phase1", action="store_true",
                   help=f"only the Phase 1 test 'does the learned judge beat the HP rule?' (= --only {PHASE1_STAGES})")
    p.add_argument("--skip", default="", help="comma-separated stages to skip")
    p.add_argument("--from", dest="from_stage", default="", help="start at this stage")
    p.add_argument("--with-tests", action="store_true", help="run the test gate first (about 2-5 min)")
    p.add_argument("--with-net", action="store_true",
                   help="also train a policy network by imitating the search (stages net_clone, net_loop; hours more)")
    p.add_argument("--judge-model", choices=["neural", "logistic"], default="neural",
                   help="value network: neural (MLP, TD learning, .npz) or the 12-number logistic model (.json)")
    p.add_argument("--td-lambda", type=float, default=0.9,
                   help="temporal-difference lambda for judge iterations >= 1 (1.0 = learn from the result alone)")
    p.add_argument("--force", action="store_true", help="recompute steps whose output already exists")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    p.add_argument("--eval-seed", type=int, default=500_000,
                   help="first seed of the evaluation games (apart from every training game's seed)")
    p.add_argument("--gate-seed", type=int, default=5_000_000,
                   help="first seed of the Phase 1 gate's fresh games (apart from training and evaluation seeds)")
    for key, text in (("judge0_games", "Greedy games for the first value network"), ("judge_games", "search games per judge iteration"),
                      ("eval_games", "games of each evaluation of a judge (95% interval: 100 -> +-9, 400 -> +-4.5 points)"),
                      ("gate_games", "games per arm of the Phase 1 gate (HP rule / best judge / first judge, fresh seeds)"),
                      ("sweep_games", "games per search budget in the sweep"), ("label_games", "games of policy-network labels per iteration"),
                      ("net_eval_games", "games per policy-network evaluation")):
        p.add_argument("--" + key.replace("_", "-"), dest=key, type=int, default=0, help=f"override the profile: {text}")
    p.add_argument("--judge0", default="", help="reuse this value network as iteration 0 (same kind as --judge-model)")
    p.add_argument("--judge0-data", default="", help="its training positions (.npz from train_value --save-data), used by later iterations")
    p.add_argument("--clone", default="", help="behaviour-cloned network to start Track B from (default checkpoints/bc_gen3ou.pt)")
    p.add_argument("--net-target", type=float, default=0.66, help="win rate of the network alone that counts as success")
    p.add_argument("--net-gate", type=float, default=0.02, help="kill switch: minimum win-rate gain per Track B iteration")
    p.add_argument("--net-targets", dest="net_targets", choices=["soft", "choice"], default="choice",
                   help="label type for the network: choice (the search's decision) or soft (softmax of its values)")
    # after Phase 1: the search the later stages build on
    p.add_argument("--play-preset", default="sharp", choices=sorted(PRESETS),
                   help="search budget of every stage after the Phase 1 gate (the sweep's reference, the exported bot, "
                        "the network's labels and its in-search evaluations); Phase 1 itself stays on 'fast'")
    p.add_argument("--search-judge", choices=["auto", "hp", "learned"], default="auto",
                   help="how the later stages score rollout ends: auto = the learned judge only if the Phase 1 gate "
                        "PASSed, else the HP rule; hp / learned force one")
    p.add_argument("--random-rules-share", type=float, default=0.0,
                   help="share of the network's label games played under a sampled rule set (rulesets.py)")
    p.add_argument("--eval-rules", choices=["auto", "preset", "random"], default="auto",
                   help="rules of the network's evaluations (alone and inside the search) and of the export "
                        "comparison: auto = random when --random-rules-share > 0, else the preset")
    p.add_argument("--net-role", choices=list(POLICY_ROLES), default="base",
                   help="the network inside the search: base = default move + our rollout policy (expert iteration); "
                        "proposer = it only adds a candidate, so it can not make the search weaker")
    p.add_argument("--greedy-anchor", type=float, default=None,
                   help="train the network anchored to Greedy's ranking (train_bc --greedy-anchor; model.py): it starts "
                        "as Greedy and learns where to leave it (default: no anchor, the checkpoint's own)")
    return p.parse_args(argv)


def selected_stages(a: argparse.Namespace) -> list[str]:
    names = [s for s in STAGES if s != "tests" or a.with_tests]
    only = a.only
    if a.phase1:
        if only:
            raise SystemExit("--phase1 already selects the stages; leave out --only")
        only = PHASE1_STAGES + (",tests" if a.with_tests else "")
    for opt in (only, a.skip, a.from_stage):
        for s in filter(None, opt.split(",")):
            if s not in STAGES:
                raise SystemExit(f"unknown stage {s!r}; choose from {', '.join(STAGES)}")
    if only:
        names = [s for s in STAGES if s in only.split(",")]
    if a.from_stage:
        names = [s for s in names if STAGES.index(s) >= STAGES.index(a.from_stage)]
    names = [s for s in names if s not in a.skip.split(",")]
    if not a.with_net:
        names = [s for s in names if s not in NET_STAGES]
    return names


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.device == "auto":
        a.device = "cpu"
        if importlib.util.find_spec("torch") is not None:
            import torch
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
    c = Ctx(a)
    names = selected_stages(a)
    c.say(f"profile {a.profile}, run folder {c.run}, {a.workers} workers, device {a.device}; stages: {', '.join(names)}"
          + ("  [DRY RUN]" if a.dry_run else ""))
    try:
        for name in names:
            c.say(f"=== stage {name} ===")
            STAGE_FUNCS[name](c)
    except StageError as e:
        c.say(f"STOPPED: {e}")
        c.say("fix the problem and run the same command again: finished steps are skipped")
        return 1
    except KeyboardInterrupt:
        c.say("interrupted; run the same command again to continue")
        return 130
    c.say("pipeline finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
