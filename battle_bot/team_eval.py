"""Team sources compared in games, on the same seeds.

For each seed, the rules and the opponent's team come from h2h.new_game (random rules with the given share). Our side
plays once with each arm's team, each from both seats, against the same opponent team with the same battle seeds:

    model      team_select.py with --model
    random     a random team from the same generator (new_game's other team)
    heuristic  heuristics.select.build_team (the Heuristic selector)

Our side is piloted by --our-policy and the opponent by --opp-policy (behavior.py specs: greedy,
search:sharp:checkpoints/vq100k.pt, ...). Every arm is compared with the first, paired per seed.

    python -m battle_bot.team_eval --model checkpoints/team_v1.pt --games 400 --workers 10 --json runs/team/eval_v1.json
    python -m battle_bot.team_eval --model checkpoints/team_v1.pt --arms model,heuristic,random --json runs/team/eval_heur.json
    python -m battle_bot.team_eval --model checkpoints/team_v1.pt --our-policy search:sharp:checkpoints/vq100k.pt --json runs/team/eval_search.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from multiprocessing import Pool
from pathlib import Path

from .team_data import side0_score

ARMS = ("model", "random", "heuristic")


def _play(dex, rules, teams: list, specs: list[str], seed: int, max_steps: int) -> float:
    """Side 0's score in one game of these teams, each side piloted by its behaviour spec."""
    from engine import Battle

    from .behavior import make_policy
    b = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    b.start()
    policies = [make_policy(specs[0], dex, rules, 2 * seed + 1), make_policy(specs[1], dex, rules, 2 * seed + 2)]
    steps = 0
    while not b.ended and steps < max_steps:
        b.step({x: a for x in (0, 1) if (a := policies[x](b, x)) is not None})
        steps += 1
    return side0_score(b)


def _arm_team(arm: str, dex, rules, key: int, b0, model: str, sel: dict) -> tuple[list, dict]:
    if arm == "model":
        from .team_select import load_net, select_team
        return select_team(dex, rules, load_net(model), random.Random(key), **sel)
    if arm == "random":
        return [p.set for p in b0.sides[0].team], {}
    if arm == "heuristic":
        from heuristics.select import build_team
        return build_team(dex, rules=rules, rng=random.Random(key + 7)), {}
    raise ValueError(f"unknown arm {arm!r} ({', '.join(ARMS)})")


def _job(job) -> dict:
    key, arms, model, rr, preset, max_steps, sel, ours, theirs = job
    import torch
    torch.set_num_threads(1)
    from .h2h import new_game
    b0, _, _ = new_game(preset, rr, key)
    dex, rules = b0.dex, b0.rules
    opp = [p.set for p in b0.sides[1].team]
    row: dict = {"seed": key, "gen": int(rules.gen)}
    for arm in arms:
        t0 = time.time()
        team, info = _arm_team(arm, dex, rules, key, b0, model, sel)
        row[f"{arm}_select_s"] = round(time.time() - t0, 2)
        seat0 = _play(dex, rules, [team, opp], [ours, theirs], 3 * key + 1, max_steps)
        seat1 = 1.0 - _play(dex, rules, [opp, team], [theirs, ours], 3 * key + 2, max_steps)
        row[arm] = (seat0 + seat1) / 2
        row[f"{arm}_team"] = [p.species for p in team]
        if "predicted" in info:
            row["predicted"] = info["predicted"]
    return row


def _mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / max(1, n - 1)) ** 0.5
    return m, 1.96 * sd / math.sqrt(n)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", default="model,random", help=f"comma-separated, the first is the reference ({', '.join(ARMS)})")
    ap.add_argument("--our-policy", default="greedy", help="behaviour spec piloting our team")
    ap.add_argument("--opp-policy", default="greedy", help="behaviour spec piloting the opponent's team")
    ap.add_argument("--games", type=int, default=400, help="seeds; each plays 2 games per arm")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=7_698_000)
    ap.add_argument("--random-rules-share", type=float, default=0.5)
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--candidates", type=int, default=128)
    ap.add_argument("--opponents", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--progress-every", type=int, default=10)
    ap.add_argument("--summarize", action="store_true", help="only summarize the seeds already done (needs --json)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    from .behavior import check_spec
    check_spec(a.our_policy)
    check_spec(a.opp_policy)
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    for arm in arms:
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm!r} ({', '.join(ARMS)})")
    sel = {"n_candidates": a.candidates, "n_opponents": a.opponents, "rounds": a.rounds}
    config = json.dumps([arms, a.model, a.our_policy, a.opp_policy, a.preset, a.random_rules_share, a.max_steps, sel],
                        sort_keys=True)

    # finished seeds of an earlier run with the same settings (Ctrl+C keeps them)
    partial = Path(a.json).with_suffix(".partial.jsonl") if a.json else None
    rows: list[dict] = []
    if partial is not None and partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("config") == config and a.seed <= r["seed"] < a.seed + a.games:
                    rows.append(r)
        print(f"resuming: {len(rows)} seeds already done ({partial})", flush=True)
    done = {r["seed"] for r in rows}
    jobs = [] if a.summarize else [
        (a.seed + g, arms, a.model, a.random_rules_share, a.preset, a.max_steps, sel, a.our_policy, a.opp_policy)
        for g in range(a.games) if a.seed + g not in done]
    if jobs:
        if partial is not None:
            partial.parent.mkdir(parents=True, exist_ok=True)
        t0, new = time.time(), 0
        fh = open(partial, "a", encoding="utf-8") if partial is not None else None
        try:
            with Pool(a.workers) as pool:
                for r in pool.imap_unordered(_job, jobs):
                    r["config"] = config
                    rows.append(r)
                    new += 1
                    if fh is not None:
                        fh.write(json.dumps(r) + "\n")
                        fh.flush()
                    if new % a.progress_every == 0 or new == len(jobs):
                        left = (time.time() - t0) / new * (len(jobs) - new) / 60
                        print(f"{len(rows)}/{a.games} seeds, {time.time() - t0:.0f}s, ~{left:.0f} min left", flush=True)
        finally:
            if fh is not None:
                fh.close()
    if not rows:
        print("no seeds done yet")
        return

    rows.sort(key=lambda r: r["seed"])
    ref = arms[0]
    print(f"{len(rows)} seeds x 2 seats per arm; our side {a.our_policy}, opponent {a.opp_policy} with a random team; "
          f"random-rules share {a.random_rules_share}")
    summary: dict = {}
    for arm in arms:
        m, c = _mean_ci([r[arm] for r in rows])
        secs = sum(r[f"{arm}_select_s"] for r in rows) / len(rows)
        summary[arm] = {"mean": m, "ci": c, "select_s": secs}
        print(f"  {arm:10} team: {100 * m:5.1f}% +- {100 * c:.1f}   ({secs:.2f}s per team)")
    for arm in arms[1:]:
        d, dc = _mean_ci([r[ref] - r[arm] for r in rows])
        summary[f"{ref}-{arm}"] = {"mean": d, "ci": dc}
        print(f"  {ref} - {arm} (paired per seed): {100 * d:+.1f} +- {100 * dc:.1f} points")
        for g in sorted({r["gen"] for r in rows}):
            sub = [r for r in rows if r["gen"] == g]
            if len(sub) > 1:
                gd, gc = _mean_ci([r[ref] - r[arm] for r in sub])
                print(f"    gen {g} mechanics: {len(sub)} seeds, {100 * gd:+.1f} +- {100 * gc:.1f}")
    if "model" in arms:
        p = sum(r.get("predicted", 0.0) for r in rows) / len(rows)
        print(f"  model's own prediction (Greedy vs Greedy): {100 * p:.1f}%")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"args": vars(a), "summary": summary, "rows": rows}, indent=1))

if __name__ == "__main__":
    main()