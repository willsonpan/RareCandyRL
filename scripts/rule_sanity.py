"""Engine-only sanity check of the v2 rules R1-R8 (step 2.7 of the research plan).

For each of the eight new rules, force that rule ON (every other rule at its default, preset gen3_ou) and play
``--pairs`` mirrored pairs of bot A against two opponents, Greedy and MaxDamage, straight in the engine (no façade).
The same is done once with no rule forced (plain Gen 3) as the reference row. A pair is one random team pair and one
battle seed played twice with the bots swapped (A in seat 0, then A in seat 1; the teams stay in their seats, as in
``battle_bot.h2h``), so team strength and seat cancel. The teams of a pair are the same in every row, so the rate
difference to the plain row is a paired difference.

Per row and opponent it reports: A's win rate (ties count 1/2) with a 95% interval, games, crashes (a game that raised
an exception; excluded from the rates), unfinished games (hit the step cap; counted as ties), mean turns, and the win
rate minus the plain-Gen-3 win rate with its paired 95% interval.

    # the real run (100 pairs per row and opponent; A is the adaptive bot):
    python scripts/rule_sanity.py --pairs 100 --workers 10 --out runs/rule_sanity.json
    # cheap check:
    python scripts/rule_sanity.py --pairs 2 --workers 2 --a search:sharp --out runs/rule_sanity_smoke.json

Bot specs are those of ``battle_bot.h2h.make_bot`` ("greedy", "maxdamage", "search:<spec>", "adaptive@...").
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_A = "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"
OPPONENTS = ("greedy", "maxdamage")
MAX_STEPS = 1000                      # step cap per game (as in battle_bot.h2h); reaching it = unfinished (a tie)
SEED_MOD = 2_147_483_647
PLAIN = "plain"                       # the reference row: no rule forced


def rule_keys() -> tuple[str, ...]:
    from engine.rules import V2_FIELD_KEYS
    return tuple(V2_FIELD_KEYS)


def forced_value(key: str):
    """The value that switches rule *key* on: its first available non-default value."""
    from engine.rules import FIELD_MAP
    f = FIELD_MAP[key]
    if f.type == "bool":
        return not f.default
    return next(o.value for o in f.options if o.available and o.value != f.default)


def make_rules(row: str, preset: str):
    from engine.rules import Rules
    if row == PLAIN:
        return Rules(preset=preset)
    return Rules(preset=preset, values={row: forced_value(row)})


def _has_move(team, move_id: str) -> bool:
    for mon in (team.pokemon if hasattr(team, "pokemon") else team):
        for m in getattr(mon, "moves", []):
            if getattr(m, "id", m) == move_id:
                return True
    return False


def select_pairs(seed: int, n: int, move_id: str, preset: str, scan_limit: int = 50_000) -> list[int]:
    """The first *n* pair indices whose teams (generated exactly as in ``pair_job``) include *move_id*.

    For a rule that rarely shows up on random teams (Knock Off: 5 of 1,200 Pokemon), the plain pairs would
    almost never reach its code. The same indices are used in every row, so the paired design still holds.
    """
    from engine import Dex, random_team
    from engine.rules import Rules
    rules = Rules(preset=preset)
    dex = Dex.load(rules.gen, rules.chart)
    picked: list[int] = []
    for p in range(scan_limit):
        rng = random.Random(f"{seed}-{p}-teams")
        teams = [random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules)]
        if any(_has_move(t, move_id) for t in teams):
            picked.append(p)
            if len(picked) == n:
                return picked
    raise SystemExit(f"only {len(picked)} of {n} pairs with {move_id} in {scan_limit} candidates")


def play_game(spec_a: str, spec_b: str, rules, dex, teams, battle_seed: int, a_seat: int) -> dict:
    """One game: bot A in seat *a_seat*. Returns A's score (1 / 0.5 / 0) and what happened."""
    from battle_bot.h2h import make_bot
    from engine.battle import Battle
    out = {"score": None, "turns": 0, "ended": False, "error": None}
    try:
        battle = Battle(dex, teams[0], teams[1], seed=battle_seed, rules=rules, log=False)
        battle.start()
        specs = (spec_a, spec_b) if a_seat == 0 else (spec_b, spec_a)
        policies = [make_bot(specs[s], dex, rules, (2 * battle_seed + s) % SEED_MOD) for s in (0, 1)]
        step = 0
        while not battle.ended and step < MAX_STEPS:
            choices = {}
            for s in (0, 1):
                action = policies[s](battle, s, step)
                if action is not None:
                    choices[s] = action
            battle.step(choices)
            step += 1
        out["ended"], out["turns"] = bool(battle.ended), battle.turn
        winner = getattr(battle, "winner", None)
        if battle.ended and winner in (0, 1):
            out["score"] = 1.0 if winner == a_seat else 0.0
        else:
            out["score"] = 0.5                                  # a tie or an unfinished game
    except Exception as exc:                                     # recorded; excluded from the rates
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def _init_worker() -> None:
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def pair_job(job: dict) -> dict:
    """Both games of one pair (one row, one opponent): A in seat 0, then in seat 1, on the same teams and battle seed."""
    from engine import Dex, random_team
    rules = make_rules(job["row"], job["preset"])
    dex = Dex.load(rules.gen, rules.chart)
    rng = random.Random(f"{job['seed']}-{job['pair']}-teams")
    teams = [random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules)]
    battle_seed = (job["seed"] * 1_000_003 + job["pair"]) % SEED_MOD
    t0 = time.perf_counter()
    games = [play_game(job["a"], job["opp"], rules, dex, teams, battle_seed, seat) for seat in (0, 1)]
    return {"row": job["row"], "opp": job["opp"], "pair": job["pair"], "games": games,
            "seconds": round(time.perf_counter() - t0, 2)}


# ------------------------------------------------------------------ statistics
def _mean_ci(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))
    return m, 1.96 * sd / math.sqrt(len(values))


def pair_scores(rec: dict) -> float | None:
    """A's mean score over the pair's games, or None if a game crashed."""
    if any(g["error"] for g in rec["games"]):
        return None
    return sum(g["score"] for g in rec["games"]) / len(rec["games"])


def summarize(records: list[dict], rows: list[str], opponents: list[str]) -> list[dict]:
    by = {(r["row"], r["opp"]): {x["pair"]: x for x in records if (x["row"], x["opp"]) == (r["row"], r["opp"])}
          for r in records}
    out = []
    for row in rows:
        for opp in opponents:
            recs = by.get((row, opp), {})
            games = [g for rec in recs.values() for g in rec["games"]]
            ok = [g for g in games if not g["error"]]
            scores = [pair_scores(rec) for rec in recs.values()]
            scores = [s for s in scores if s is not None]
            rate, ci = _mean_ci(scores)
            entry = {"rule": row, "value": None if row == PLAIN else forced_value(row), "opponent": opp,
                     "pairs": len(recs), "games": len(games), "win_rate": rate, "ci": ci,
                     "wins": sum(g["score"] == 1.0 for g in ok), "losses": sum(g["score"] == 0.0 for g in ok),
                     "ties": sum(g["score"] == 0.5 and g["ended"] for g in ok),
                     "crashes": len(games) - len(ok), "unfinished": sum(not g["ended"] for g in ok),
                     "mean_turns": (sum(g["turns"] for g in ok) / len(ok)) if ok else float("nan")}
            ref = by.get((PLAIN, opp), {})
            diffs = []
            for p, rec in recs.items():
                a, b = pair_scores(rec), pair_scores(ref[p]) if p in ref else None
                if a is not None and b is not None:
                    diffs.append(a - b)
            entry["diff_vs_plain"], entry["diff_ci"] = _mean_ci(diffs) if row != PLAIN else (0.0, 0.0)
            entry["diff_pairs"] = len(diffs) if row != PLAIN else 0
            out.append(entry)
    return out


def print_table(summary: list[dict]) -> None:
    head = f"{'rule':<22}{'value':<14}{'vs':<10}{'win rate':>16}{'diff vs plain':>18}{'crash':>7}{'unfin':>7}{'turns':>8}"
    print(head)
    print("-" * len(head))
    for e in summary:
        wr = f"{e['win_rate']:.1%} +-{e['ci']:.1%}"
        diff = "-" if e["rule"] == PLAIN else f"{e['diff_vs_plain']:+.1%} +-{e['diff_ci']:.1%}"
        print(f"{e['rule']:<22}{str(e['value'] or '(gen 3)'):<14}{e['opponent']:<10}{wr:>16}{diff:>18}"
              f"{e['crashes']:>7}{e['unfinished']:>7}{e['mean_turns']:>8.1f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default=DEFAULT_A, help="bot A spec (battle_bot.h2h.make_bot); default the adaptive bot")
    ap.add_argument("--opponents", default=",".join(OPPONENTS), help="comma-separated opponent specs")
    ap.add_argument("--rules", default="all", help="comma-separated v2 rule keys to force, or 'all'")
    ap.add_argument("--pairs", type=int, default=100, help="mirrored pairs per row and opponent")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--seed", type=int, default=7692000, help="teams and battle seeds of pair p derive from seed and p")
    ap.add_argument("--with-move", default="",
                    help="only pairs whose teams include this move id (e.g. knockoff for R6); same pairs in every row")
    ap.add_argument("--out", default="runs/rule_sanity.json")
    args = ap.parse_args(argv)

    from battle_bot.h2h import check_bot
    opponents = [o for o in args.opponents.split(",") if o]
    keys = list(rule_keys()) if args.rules == "all" else [k for k in args.rules.split(",") if k]
    unknown = [k for k in keys if k not in rule_keys()]
    if unknown:
        raise SystemExit(f"unknown rule(s) {unknown}; choose from {list(rule_keys())}")
    check_bot(args.a)
    for o in opponents:
        check_bot(o)
    rows = [PLAIN] + keys
    for k in keys:
        make_rules(k, args.preset)                               # fail early on a rule that is not valid in the preset
    pairs = select_pairs(args.seed, args.pairs, args.with_move, args.preset) if args.with_move \
        else list(range(args.pairs))
    jobs = [{"row": row, "opp": opp, "pair": p, "a": args.a, "preset": args.preset, "seed": args.seed}
            for row in rows for opp in opponents for p in pairs]
    print(f"rule sanity: A = {args.a}; opponents {opponents}; rows {rows}; {args.pairs} pairs each "
          f"({len(jobs)} pairs, {2 * len(jobs)} games), {args.workers} workers", flush=True)

    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    records: list[dict] = []
    t0 = time.perf_counter()
    every = max(1, len(jobs) // 20)
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker) as pool:
        for k, fut in enumerate(as_completed([pool.submit(pair_job, j) for j in jobs]), 1):
            try:
                records.append(fut.result())
            except Exception as exc:                            # a pair that could not even be set up
                job_err = f"{type(exc).__name__}: {exc}"[:300]
                records.append({"row": "?", "opp": "?", "pair": -1, "games": [], "error": job_err, "seconds": 0})
            if k % every == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} pairs, {time.perf_counter() - t0:.0f}s", flush=True)

    setup_errors = [r["error"] for r in records if r.get("error")]
    records = [r for r in records if not r.get("error")]
    summary = summarize(records, rows, opponents)
    print_table(summary)
    errors = sorted({g["error"] for r in records for g in r["games"] if g["error"]})
    if errors or setup_errors:
        print(f"\n{len(errors) + len(setup_errors)} distinct error(s):")
        for e in (setup_errors + errors)[:10]:
            print("  ", e)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"a": args.a, "opponents": opponents, "preset": args.preset, "pairs": args.pairs,
                               "seed": args.seed, "with_move": args.with_move, "pair_indices": pairs,
                               "rows": rows, "summary": summary, "errors": errors + setup_errors,
                               "records": sorted(records, key=lambda r: (r["row"], r["opp"], r["pair"]))},
                              indent=1), encoding="utf-8")
    print(f"wrote {out}  ({(time.perf_counter() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
