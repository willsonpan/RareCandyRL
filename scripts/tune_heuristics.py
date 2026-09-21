"""Tune heuristic battle / selector / analyzer constants on the independent sampler.

Each trial is 500-800 random-rules games (analysis uses 400-500). Run from RareCandyRL:

    python scripts/tune_heuristics.py                  # all three, then print winners
    python scripts/tune_heuristics.py --target battle
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_analysis import run as eval_analysis  # noqa: E402
from eval_bots import evaluate as eval_bots  # noqa: E402
from eval_selectors import evaluate as eval_selectors  # noqa: E402
from heuristics import analysis as A  # noqa: E402
from heuristics import score as S  # noqa: E402
from heuristics import select as T  # noqa: E402


BATTLE_KEYS = (
    "W_DMG", "W_TAKEN", "W_KO", "W_DEATH", "W_RACE", "W_SWITCH", "W_STATUS",
    "W_SETUP", "W_HEAL", "W_SELF_KO", "W_TYPE", "W_PREDICT", "W_SWITCH_WINNING",
    "W_RECHARGE", "W_ITEM",
)
BATTLE_DESCENT_KEYS = (
    "W_TAKEN", "W_KO", "W_DEATH", "W_RACE", "W_SWITCH", "W_STATUS",
    "W_SETUP", "W_HEAL", "W_ITEM", "W_SWITCH_WINNING",
)
SELECT_KEYS = ("W_USAGE", "W_COVERAGE", "W_RESIST", "W_WEAK", "W_ROLE", "W_SPEED",
               "CANDIDATES_PER_SLOT")
ANALYSIS_KEYS = ("MAX_MOVE_CANDIDATES", "MAX_ITEM_CANDIDATES", "LIKELY", "STAB_BLEND")
ANALYSIS_DESCENT_KEYS = ("MAX_MOVE_CANDIDATES", "MAX_ITEM_CANDIDATES", "STAB_BLEND")
INT_KEYS = {"CANDIDATES_PER_SLOT", "MAX_MOVE_CANDIDATES", "MAX_ITEM_CANDIDATES",
            "MAX_BENCH_CANDIDATES"}


def _snapshot(mod, keys):
    return {k: getattr(mod, k) for k in keys}


def _apply(mod, values):
    for k, v in values.items():
        setattr(mod, k, v)


def _battle_cfg(n: int, seed: int, a: str, b: str) -> dict:
    row = eval_bots([a, b], n, seed=seed, random_rules=True)[0]
    decided = row["games"] - row["ties"]
    wr = row["wins_a"] / decided if decided else 0.0
    return {**row, "decided": decided, "winrate_decided": wr}


def _select_cfg(n: int, seed: int) -> dict:
    return eval_selectors("heuristic", "random", n, "greedy", "gen3_ou", True, seed)


def _analysis_cfg(n: int, seed: int) -> dict:
    out = eval_analysis(n, "greedy", "gen3_ou", True, seed, 3)
    out["score"] = _analysis_score(out["rows"])
    return out


def _trial_options(key: str, val):
    if val == 0 or val == 0.0:
        return [0.1, 0.25] if key == "STAB_BLEND" else [1]
    if key in INT_KEYS:
        lo, hi = max(1, int(round(val * 0.8))), max(1, int(round(val * 1.2)))
        return [v for v in dict.fromkeys((lo, hi)) if v != val]
    return [round(val * 0.8, 4), round(val * 1.2, 4)]


def _coord_desc(mod, keys, eval_one, score_of, games, seed, threshold, label):
    """One paired coordinate-descent round: same seed, so the match list is identical."""
    current = _snapshot(mod, keys)
    _apply(mod, current)
    t0 = time.time()
    best_row = eval_one(games, seed)
    best_score = score_of(best_row)
    print(f"  {label} baseline     {best_score:.4f}  {time.time() - t0:.1f}s", flush=True)
    trials = [{"name": "baseline", "cfg": dict(current), "score": best_score, **best_row}]
    kept = []
    for key in keys:
        for new in _trial_options(key, current[key]):
            trial = dict(current)
            trial[key] = new
            _apply(mod, trial)
            t0 = time.time()
            row = eval_one(games, seed)
            sc = score_of(row)
            print(f"  {label} {key}={new}  {sc:.4f}  (best {best_score:.4f})  "
                  f"{time.time() - t0:.1f}s", flush=True)
            trials.append({"name": f"{key}={new}", "cfg": dict(trial), "score": sc, **row})
            if sc > best_score + threshold:
                best_score = sc
                current = trial
                best_row = row
                kept.append(f"{key}={new}")
                print(f"    keep {key}={new}", flush=True)
        _apply(mod, current)
    return current, trials, kept, best_row


def _analysis_score(rows: list[dict]) -> float:
    by = {r["movesSeen"]: r for r in rows}
    r0 = by.get(0) or {}
    rec = r0.get("moveRecall") or 0.0
    prec = r0.get("movePrecision") or 0.0
    ab = r0.get("abilityTop1") or 0.0
    it = r0.get("itemTop1") or 0.0
    return 0.45 * rec + 0.25 * prec + 0.15 * ab + 0.15 * it


def tune_battle_descent(games: int, confirm: int, seed: int) -> dict:
    keys = BATTLE_DESCENT_KEYS
    current, trials, kept, _ = _coord_desc(
        S, keys, lambda n, s: _battle_cfg(n, s, "greedy", "maxdamage"),
        lambda r: r["winrate_decided"], games, seed, 0.01, "battle")
    full = _snapshot(S, BATTLE_KEYS)
    full.update(current)
    _apply(S, full)
    confirm_row = _battle_cfg(confirm, seed + 900, "greedy", "maxdamage")
    vs_random = _battle_cfg(max(500, games), seed + 1400, "greedy", "random")
    return {"mode": "descent", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm_vs_maxdamage": confirm_row, "vs_random": vs_random}


def tune_select_descent(games: int, confirm: int, seed: int) -> dict:
    current, trials, kept, _ = _coord_desc(
        T, SELECT_KEYS, _select_cfg, lambda r: r["winrate_a"], games, seed, 0.01, "select")
    _apply(T, current)
    confirm_row = _select_cfg(confirm, seed + 700)
    confirm_row["name"] = "confirm"
    return {"mode": "descent", "kept": kept, "trials": trials, "weights": current,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm": confirm_row}


def tune_analysis_descent(games: int, confirm: int, seed: int) -> dict:
    current, trials, kept, _ = _coord_desc(
        A, ANALYSIS_DESCENT_KEYS, _analysis_cfg, lambda r: r["score"],
        games, seed, 0.004, "analysis")
    full = _snapshot(A, ANALYSIS_KEYS)
    full.update(current)
    _apply(A, full)
    confirm_out = _analysis_cfg(confirm, seed + 800)
    confirm_out["name"] = "confirm"
    return {"mode": "descent", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm": confirm_out}


def tune_battle(games: int, confirm: int, seed: int) -> dict:
    base = _snapshot(S, BATTLE_KEYS)
    configs = [
        ("current", dict(base)),
        ("ko_hungry", {**base, "W_KO": 90.0, "W_DEATH": 40.0, "W_SWITCH": 22.0}),
        ("survive", {**base, "W_TAKEN": 130.0, "W_DEATH": 70.0, "W_SWITCH": 12.0, "W_HEAL": 70.0}),
        ("more_switch", {**base, "W_SWITCH": 10.0, "W_SWITCH_WINNING": 8.0, "W_PREDICT": 1.2}),
        ("status_setup", {**base, "W_STATUS": 65.0, "W_SETUP": 55.0, "W_KO": 55.0}),
    ]
    results = []
    for i, (name, cfg) in enumerate(configs):
        _apply(S, cfg)
        t0 = time.time()
        row = _battle_cfg(games, seed + 17 * i, "greedy", "maxdamage")
        row["name"] = name
        row["cfg"] = cfg
        row["trial_sec"] = round(time.time() - t0, 1)
        results.append(row)
        print(f"  battle {name:12}  {100 * row['winrate_a']:5.1f}% raw  "
              f"{100 * row['winrate_decided']:5.1f}% decided  "
              f"({row['wins_a']}-{row['wins_b']}-{row['ties']})  {row['trial_sec']}s",
              flush=True)
    best = max(results, key=lambda r: r["winrate_decided"])
    _apply(S, best["cfg"])
    confirm_row = _battle_cfg(confirm, seed + 900, "greedy", "maxdamage")
    vs_random = _battle_cfg(max(500, games), seed + 1400, "greedy", "random")
    return {"trials": results, "winner": best["name"], "weights": best["cfg"],
            "confirm_vs_maxdamage": confirm_row, "vs_random": vs_random}


def tune_select(games: int, confirm: int, seed: int) -> dict:
    base = _snapshot(T, SELECT_KEYS)
    configs = [
        ("current", dict(base)),
        ("coverage", {**base, "W_USAGE": 16.0, "W_COVERAGE": 40.0, "W_RESIST": 26.0, "W_WEAK": 20.0}),
        ("usage", {**base, "W_USAGE": 40.0, "W_COVERAGE": 22.0, "W_RESIST": 16.0, "W_WEAK": 12.0}),
        ("resist", {**base, "W_USAGE": 20.0, "W_COVERAGE": 28.0, "W_RESIST": 32.0, "W_WEAK": 24.0,
                    "W_ROLE": 10.0, "W_SPEED": 6.0}),
    ]
    results = []
    for i, (name, cfg) in enumerate(configs):
        _apply(T, cfg)
        t0 = time.time()
        row = _select_cfg(games, seed + 11 * i)
        row["name"] = name
        row["cfg"] = cfg
        row["trial_sec"] = round(time.time() - t0, 1)
        results.append(row)
        print(f"  select {name:12}  {100 * row['winrate_a']:5.1f}%  "
              f"({row['wins_a']}-{row['wins_b']}-{row['ties']})  {row['trial_sec']}s",
              flush=True)
    best = max(results, key=lambda r: r["winrate_a"])
    _apply(T, best["cfg"])
    confirm_row = _select_cfg(confirm, seed + 700)
    confirm_row["name"] = "confirm"
    return {"trials": results, "winner": best["name"], "weights": best["cfg"],
            "confirm": confirm_row}


def tune_analysis(games: int, confirm: int, seed: int) -> dict:
    base = _snapshot(A, ANALYSIS_KEYS)
    configs = [
        ("moves4", {**base, "MAX_MOVE_CANDIDATES": 4}),
        ("current6", {**base, "MAX_MOVE_CANDIDATES": 6}),
        ("moves8", {**base, "MAX_MOVE_CANDIDATES": 8}),
        ("moves10", {**base, "MAX_MOVE_CANDIDATES": 10}),
    ]
    results = []
    for i, (name, cfg) in enumerate(configs):
        _apply(A, cfg)
        t0 = time.time()
        out = eval_analysis(games, "greedy", "gen3_ou", True, seed + 13 * i, 3)
        score = _analysis_score(out["rows"])
        row = {**out, "name": name, "cfg": cfg, "score": score,
               "trial_sec": round(time.time() - t0, 1)}
        results.append(row)
        r0 = next((r for r in out["rows"] if r["movesSeen"] == 0), {})
        print(f"  analysis {name:10}  score {score:.3f}  "
              f"recall0 {100 * (r0.get('moveRecall') or 0):5.1f}%  "
              f"prec0 {100 * (r0.get('movePrecision') or 0):5.1f}%  {row['trial_sec']}s",
              flush=True)
    best = max(results, key=lambda r: r["score"])
    _apply(A, best["cfg"])
    confirm_out = eval_analysis(confirm, "greedy", "gen3_ou", True, seed + 800, 3)
    confirm_out["score"] = _analysis_score(confirm_out["rows"])
    confirm_out["name"] = "confirm"
    return {"trials": results, "winner": best["name"], "weights": best["cfg"],
            "confirm": confirm_out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=("all", "battle", "select", "analysis"), default="all")
    ap.add_argument("--mode", choices=("grid", "descent"), default="grid")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--confirm", type=int, default=800)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    out: dict = {}
    if args.target in ("all", "battle"):
        print(f"\n=== battle {args.mode} (greedy vs maxdamage / random), {args.games} then {args.confirm} ===",
              flush=True)
        fn = tune_battle_descent if args.mode == "descent" else tune_battle
        out["battle"] = fn(args.games, args.confirm, args.seed)
        c = out["battle"]["confirm_vs_maxdamage"]
        r = out["battle"]["vs_random"]
        print(f"  WINNER {out['battle']['winner']}")
        print(f"  confirm vs maxdamage {100 * c['winrate_a']:.1f}% "
              f"({c['wins_a']}-{c['wins_b']}-{c['ties']})")
        print(f"  vs random            {100 * r['winrate_a']:.1f}% "
              f"({r['wins_a']}-{r['wins_b']}-{r['ties']})")
    if args.target in ("all", "select"):
        print(f"\n=== selector {args.mode} (heuristic vs random teams), {args.games} then {args.confirm} ===",
              flush=True)
        fn = tune_select_descent if args.mode == "descent" else tune_select
        out["select"] = fn(args.games, args.confirm, args.seed + 3)
        c = out["select"]["confirm"]
        print(f"  WINNER {out['select']['winner']}")
        print(f"  confirm {100 * c['winrate_a']:.1f}% ({c['wins_a']}-{c['wins_b']}-{c['ties']})")
    if args.target in ("all", "analysis"):
        n_confirm = max(500, args.games)
        print(f"\n=== analyzer {args.mode} (set recall @ 0 moves seen), {args.games} then {n_confirm} ===",
              flush=True)
        fn = tune_analysis_descent if args.mode == "descent" else tune_analysis
        out["analysis"] = fn(args.games, n_confirm, args.seed + 5)
        print(f"  WINNER {out['analysis']['winner']}  "
              f"confirm score {out['analysis']['confirm']['score']:.3f}")
        for r in out["analysis"]["confirm"]["rows"]:
            ab = "-" if r["abilityTop1"] is None else f"{100 * r['abilityTop1']:.1f}%"
            it = "-" if r["itemTop1"] is None else f"{100 * r['itemTop1']:.1f}%"
            print(f"    seen {r['movesSeen']}: recall {100 * r['moveRecall']:.1f}%  "
                  f"prec {100 * r['movePrecision']:.1f}%  ab {ab}  item {it}")
    out["seconds"] = round(time.time() - t0, 1)
    print(f"\ndone in {out['seconds']}s", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.json}")
    # Restore nothing: leftover module state is the winner, which the caller
    # should copy into the source files.
    return 0


if __name__ == "__main__":
    sys.exit(main())
