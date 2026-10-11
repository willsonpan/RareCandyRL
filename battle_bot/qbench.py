"""QBench: grade decision procedures on frozen positions with oracle action values (oracle.py).

Build the positions once with collect_rl (one 32-rollout label per game, fresh seeds):
    python -m battle_bot.collect_rl --games 3000 --workers 10 --shard-games 20 --labels-per-game 1 \
        --label-rollouts 32 --mix greedy=1,search_fast=1 --seed 30000000 --out data/qbench/v1
Grade procedures (regret = oracle value of the best action - oracle value of the chosen one; lower is better):
    python -m battle_bot.qbench --bench data/qbench/v1 --procedures greedy sharp sharp_d1:checkpoints/vq_aft.pt --json runs/qb.json
Paired comparisons A=B (negative: A is better), also on a saved run:
    python -m battle_bot.qbench --from-json runs/qb.json --compare sharp_d1:checkpoints/vq_aft.pt=sharp

Procedures:
    greedy, maxdamage, random     the heuristic choices (observation only)
    <spec>                        the search (search.config_from_spec): <preset>[+priv][@field=value,...][:checkpoint],
                                  e.g. sharp, sharp+priv, sharp_d1@min_gap=0.01, sharp:checkpoints/vq_aft.pt,
                                  sharp@pf_particles=32 (opponent filter: the procedure also gets the game so far)
    hp<d>, v<d>:<checkpoint>      EXACT information: each action d steps ahead in the real battle on 8 shared seeds
                                  (Greedy for the opponent and the extra steps), scored by the HP rule / V. d counts all
                                  steps, so hp3 / v3 look as far ahead as sharp (search depth 2 = 3 steps)
    q:<checkpoint>                EXACT information: the network's Q head on the real position, no simulation
Each position records the deterministic cost of every procedure (costs.py); compare those, not the seconds, when other
jobs share the machine.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from engine.rng import BattleRNG

from .costs import COUNTS, since, snapshot
from .oracle import decision_actions
from .records import action_from_list, read_shard, replay, shard_paths
from .search import base_action, config_from_spec, leaf_value, search_action

EXACT_SEEDS = 8
EXACT = re.compile(r"(hp|v)(\d+)")
COST_KEYS = ("greedy", "step", "world", "encode", "pf_like")
_NETS: dict[str, Any] = {}


def _net(path: str):
    if path not in _NETS:
        from .vq_net import VQEvaluator
        _NETS[path] = VQEvaluator(path)
    return _NETS[path]


def exact_lookahead(battle, side: int, actions: list, depth: int, scorer: Callable, seed: int) -> np.ndarray:
    """Mean score of each action after ``depth`` steps in the real battle, over EXACT_SEEDS shared seeds."""
    srng = random.Random(seed)
    seeds = [srng.randrange(2 ** 31) for _ in range(EXACT_SEEDS)]
    vals = np.zeros((len(actions), len(seeds)))
    pending, where = [], []
    for j, s in enumerate(seeds):
        foe = base_action(battle, 1 - side, "greedy", random.Random(s))
        for i, a in enumerate(actions):
            c = battle.clone()
            c.rng = BattleRNG(s)
            c.log_enabled = False
            rng = random.Random(s)
            fixed = {side: a}
            if foe is not None:
                fixed[1 - side] = foe
            COUNTS["step"] += 1
            c.step(fixed)
            for _ in range(depth - 1):
                if c.ended:
                    break
                COUNTS["step"] += 1
                c.step({x: act for x in (0, 1) if (act := base_action(c, x, "greedy", rng)) is not None})
            if c.ended:
                vals[i, j] = leaf_value(c, side)
            else:
                pending.append(c)
                where.append((i, j))
    if pending:
        for (i, j), v in zip(where, scorer(pending, side)):
            vals[i, j] = v
    return vals.mean(1)


@dataclass
class Procedure:
    fn: Callable                 # (battle, side, seed, history) -> Action
    history: bool = False        # needs the positions before this one (the opponent filter)
    ckpt: str = ""               # checkpoint that must exist


def make_procedure(name: str) -> Procedure:
    if name in ("greedy", "maxdamage"):
        return Procedure(lambda b, s, seed, h: base_action(b, s, name, random.Random(seed)))
    if name == "random":
        return Procedure(lambda b, s, seed, h: random.Random(seed).choice(decision_actions(b, s)))
    base, _, arg = name.partition(":")
    m = EXACT.fullmatch(base)
    if m:
        kind, depth = m.group(1), int(m.group(2))
        if depth < 1:
            raise ValueError(f"{name}: depth must be at least 1")
        if kind == "hp":
            scorer = lambda states, side: [leaf_value(c, side) for c in states]
        elif arg:
            scorer = lambda states, side: _net(arg).values([(c, side) for c in states])
        else:
            raise ValueError(f"{name}: give a checkpoint, e.g. {base}:checkpoints/vq_aft.pt")

        def look(b, s, seed, h):
            acts = decision_actions(b, s)
            return acts[int(np.argmax(exact_lookahead(b, s, acts, depth, scorer, seed)))]
        return Procedure(look, ckpt=arg if kind == "v" else "")
    if base == "q" and arg:
        return Procedure(lambda b, s, seed, h: _net(arg).best_action(b, s), ckpt=arg)
    cfg = config_from_spec(name)                        # raises ValueError for an unknown name
    if cfg.fair and cfg.pf_particles > 0:
        from .particles import OpponentFilter

        def filtered(b, s, seed, h):
            filt = OpponentFilter(s, cfg.pf_particles, cfg.pf_history, cfg.pf_eps)
            for pos in h or ():
                filt.add(pos)
            return search_action(b, s, cfg, seed=seed, rng=random.Random(seed), filt=filt)[0]
        return Procedure(filtered, history=True, ckpt=cfg.vq_path)
    return Procedure(lambda b, s, seed, h: search_action(b, s, cfg, seed=seed, rng=random.Random(seed))[0],
                     ckpt=cfg.vq_path)


def _job(job: tuple) -> list[dict[str, Any]]:
    path, names = job
    procs = {n: make_procedure(n) for n in names}
    need_history = any(p.history for p in procs.values())
    out = []
    for rec in read_shard(path):
        wanted = {lab["step"] for lab in rec.labels}
        last = max(wanted, default=-1)
        positions, history = {}, []
        for step, b in replay(rec):
            if step > last:
                break
            if step in wanted:
                positions[step] = (b.clone(), list(history))
            if need_history and b.phase == "move":
                history.append(b.clone())
        for lab in rec.labels:
            b, hist = positions[lab["step"]]
            side = lab["side"]
            actions = [action_from_list(x) for x in lab["actions"]]
            q = np.asarray(lab["q"], dtype=np.float64)
            res = {"key": rec.seed, "step": lab["step"], "side": side, "n": len(actions),
                   "se": float(np.mean(lab["se"])), "regret": {}, "seconds": {}, "cost": {}}
            for name, proc in procs.items():
                before, t0 = snapshot(), time.perf_counter()
                choice = proc.fn(b, side, rec.seed * 7 + lab["step"], hist)
                res.setdefault("choice", {})[name] = actions.index(choice)
                res["seconds"][name] = time.perf_counter() - t0
                res["cost"][name] = since(before)
                res["regret"][name] = float(q.max() - q[actions.index(choice)])
            out.append(res)
    return out


def run(bench: str, names: list[str], workers: int, max_shards: int = 0) -> list[dict[str, Any]]:
    shards = shard_paths(bench)
    if max_shards:
        shards = shards[:max_shards]
    jobs = [(str(s), names) for s in shards]
    t0 = time.time()
    results: list[dict[str, Any]] = []
    if workers <= 1:
        for job in jobs:
            results += _job(job)
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, part in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
                results += part
                if k % 10 == 0 or k == len(jobs):
                    print(f"{k}/{len(jobs)} shards, {len(results)} positions, {time.time() - t0:.0f}s", flush=True)
    return results


def _mean_ci(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), (float(1.96 * x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0)


def summarize(results: list[dict[str, Any]], names: list[str], baseline: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    base = np.array([r["regret"][baseline] for r in results])
    for name in names:
        reg = np.array([r["regret"][name] for r in results])
        mean, ci = _mean_ci(reg)
        diff, dci = _mean_ci(reg - base)
        cost = {k: float(np.mean([(r.get("cost") or {}).get(name, {}).get(k, 0) for r in results])) for k in COST_KEYS}
        out[name] = {"regret": mean, "ci95": ci, "best": float(np.mean(reg <= 1e-9)),
                     "seconds": float(np.mean([r["seconds"][name] for r in results])), "diff": diff, "diff_ci95": dci,
                     "cost": cost}
    return out


def paired(results: list[dict[str, Any]], a: str, b: str) -> dict[str, float]:
    d = np.array([r["regret"][a] - r["regret"][b] for r in results])
    mean, ci = _mean_ci(d)
    return {"diff": mean, "ci95": ci, "a_better": float(np.mean(d < -1e-9)), "a_worse": float(np.mean(d > 1e-9))}


def _pair(c: str, names: list[str]) -> tuple[str, str]:
    """Split "A=B" where A and B are procedure names that may contain '=' themselves (sharp@min_gap=0)."""
    for k, ch in enumerate(c):
        if ch == "=" and c[:k] in names and c[k + 1:] in names:
            return c[:k], c[k + 1:]
    raise SystemExit(f"--compare {c}: use A=B with two procedures of this run ({names})")


def describe(s: dict[str, Any], positions: int, se: float, baseline: str) -> str:
    w = max([34] + [len(n) for n in s])
    lines = [f"{positions} positions (mean SE of an oracle action value {se:.3f}); regret: lower is better; cost per "
             f"decision: Greedy evaluations, engine steps, guessed worlds, encoded positions, filter likelihoods",
             f"{'procedure':<{w}} {'regret':>17} {'best':>7} {'greedy':>7} {'steps':>7} {'worlds':>6} {'enc':>6} "
             f"{'pf':>6} {'s/dec':>6} {'vs ' + baseline:>24}"]
    for name, r in s.items():
        c = r.get("cost") or {}
        vs = "baseline" if name == baseline else f"{r['diff']:+.4f} +- {r['diff_ci95']:.4f}"
        lines.append(f"{name:<{w}} {r['regret']:.4f} +- {r['ci95']:.4f} {r['best']:>7.1%} {c.get('greedy', 0):>7.1f} "
                     f"{c.get('step', 0):>7.1f} {c.get('world', 0):>6.1f} {c.get('encode', 0):>6.1f} "
                     f"{c.get('pf_like', 0):>6.1f} {r['seconds']:>6.3f} {vs:>24}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Grade decision procedures on QBench positions")
    p.add_argument("--bench", default=None, help="records folder built by collect_rl (see the module docstring)")
    p.add_argument("--from-json", default=None, help="re-summarize a saved run instead of running procedures")
    p.add_argument("--procedures", nargs="+", default=None)
    p.add_argument("--baseline", default="")
    p.add_argument("--compare", nargs="*", default=[], help="A=B: paired regret of A minus B (negative: A is better)")
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--shards", type=int, default=0, help="use only the first N shards (0 = all)")
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    if a.from_json:
        results = json.loads(Path(a.from_json).read_text())["per_position"]
        names = a.procedures or list(results[0]["regret"])
        missing = [n for n in names if n not in results[0]["regret"]]
        if missing:
            raise SystemExit(f"not in {a.from_json}: {missing}")
    else:
        if not a.bench:
            raise SystemExit("give --bench (or --from-json)")
        names = a.procedures or ["greedy", "fast", "sharp"]
        for name in names:                              # fail early on a typo or a missing checkpoint
            try:
                proc = make_procedure(name)
            except ValueError as e:
                raise SystemExit(str(e))
            if proc.ckpt and not Path(proc.ckpt).exists():
                raise SystemExit(f"{name}: checkpoint {proc.ckpt!r} not found")
        results = run(a.bench, names, a.workers, a.shards)
    if not results:
        raise SystemExit("no labelled positions")
    pairs = [_pair(c, names) for c in a.compare]
    baseline = a.baseline or names[0]
    if baseline not in names:
        raise SystemExit("--baseline must be one of the procedures")
    s = summarize(results, names, baseline)
    se = float(np.mean([r["se"] for r in results]))
    print(describe(s, len(results), se, baseline))
    comps = {}
    for x, y in pairs:
        c = paired(results, x, y)
        comps[f"{x}={y}"] = c
        print(f"{x} - {y}: {c['diff']:+.4f} +- {c['ci95']:.4f} "
              f"(first better on {c['a_better']:.1%} of positions, worse on {c['a_worse']:.1%})")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"positions": len(results), "oracle_se": se, "baseline": baseline,
                                            "procedures": s, "compare": comps, "per_position": results}, indent=1))


if __name__ == "__main__":
    main()