"""Tune heuristic constants for A/B/C/V/G/J on the independent sampler.

Joint mode (default) shares one random-rules trace set across the analyzer,
verifier and predictor, then compact-descents the battle / selector / metagame
on live games. Stops a coordinate when the gain is below the keep threshold
(converged). Writes winners back into the heuristic source files unless
``--no-patch``.

    python scripts/tune_heuristics.py                  # all six, ~2500-5000 games
    python scripts/tune_heuristics.py --target meta
"""

from __future__ import annotations

import argparse
import json
import re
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
from eval_joint import collect as collect_traces  # noqa: E402
from eval_joint import score_analysis as score_analysis_traces  # noqa: E402
from eval_joint import score_predict as score_predict_traces  # noqa: E402
from eval_joint import score_verify as score_verify_traces  # noqa: E402
from eval_meta import evaluate as eval_meta  # noqa: E402
from eval_selectors import evaluate as eval_selectors  # noqa: E402
import importlib  # noqa: E402
A = importlib.import_module("heuristics.analysis")
S = importlib.import_module("heuristics.score")
T = importlib.import_module("heuristics.select")
J = importlib.import_module("heuristics.meta")
P = importlib.import_module("heuristics.predict")
V = importlib.import_module("heuristics.verify")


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
VERIFY_KEYS = ("SPEED_TOSSUP", "KO_LIKELY", "DAMAGE_SLACK")
PREDICT_KEYS = ("T_AT_1000", "T_AT_1800", "P_BLUNDER_1000", "P_BLUNDER_1800")
META_KEYS = ("W_LEGAL_MOVES", "W_CHART", "W_ITEMS_OFF", "W_FITNESS")
META_DESCENT_KEYS = ("W_LEGAL_MOVES", "W_CHART", "W_ITEMS_OFF")
SELECT_COMPACT_KEYS = ("W_USAGE", "W_COVERAGE", "W_SPEED")
BATTLE_COMPACT_KEYS = ("W_TAKEN", "W_STATUS", "W_SWITCH")
# Second-pass knobs around the already-kept W_TAKEN=134.4 from the joint run.
BATTLE_ROUND2_KEYS = ("W_KO", "W_DEATH", "W_HEAL", "W_ITEM", "W_SWITCH_WINNING", "W_RACE")
SELECT_ROUND2_KEYS = ("W_RESIST", "W_WEAK", "W_ROLE")

_PATCH_FILES = {
    "battle": (ROOT / "heuristics" / "score.py", BATTLE_KEYS),
    "select": (ROOT / "heuristics" / "select.py", SELECT_KEYS),
    "analysis": (ROOT / "heuristics" / "analysis.py", ANALYSIS_KEYS),
    "verify": (ROOT / "heuristics" / "verify.py", VERIFY_KEYS),
    "predict": (ROOT / "heuristics" / "predict.py", PREDICT_KEYS),
    "meta": (ROOT / "heuristics" / "meta.py", META_KEYS),
}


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


def _meta_cfg(n: int, seed: int) -> dict:
    return eval_meta(n, "greedy", "gen3_ou", True, seed)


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


def _literal(value, key: str) -> str:
    if key in INT_KEYS:
        return str(int(value))
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    v = float(value)
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v))}.0"
    text = f"{v:.4g}"
    if "." not in text and "e" not in text.lower():
        text += ".0"
    return text


def patch_constants(target: str, values: dict) -> list[str]:
    path, keys = _PATCH_FILES[target]
    text = path.read_text(encoding="utf-8")
    changed = []
    for key in keys:
        if key not in values:
            continue
        lit = _literal(values[key], key)
        pattern = rf"^({re.escape(key)}\s*=\s*)[^#\n]+(.*)$"
        def repl(m, lit=lit):
            rest = m.group(2)
            if rest.lstrip().startswith("#") and not rest.startswith(" "):
                rest = "       " + rest.lstrip()
            return m.group(1) + lit + rest
        new_text, n = re.subn(pattern, repl, text, count=1, flags=re.M)
        if n:
            text = new_text
            changed.append(f"{key}={lit}")
    path.write_text(text, encoding="utf-8")
    return changed


def _coord_desc_frozen(mod, keys, score_fn, threshold, label):
    """Coordinate descent on already-collected traces (no extra battles)."""
    def eval_one(_n, _s):
        return score_fn()
    return _coord_desc(mod, keys, eval_one, lambda r: r["score"], 0, 0, threshold, label)


def tune_verify_frozen(steps) -> dict:
    current, trials, kept, best_row = _coord_desc_frozen(
        V, VERIFY_KEYS, lambda: score_verify_traces(steps), 0.004, "verify")
    _apply(V, current)
    return {"mode": "frozen", "kept": kept, "trials": trials, "weights": current,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "best": {k: best_row[k] for k in best_row if k != "steps"}}


def tune_predict_frozen(steps) -> dict:
    current, trials, kept, best_row = _coord_desc_frozen(
        P, PREDICT_KEYS, lambda: score_predict_traces(steps), 0.004, "predict")
    _apply(P, current)
    return {"mode": "frozen", "kept": kept, "trials": trials, "weights": current,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "best": {k: best_row[k] for k in best_row if k != "steps"}}


def tune_analysis_frozen(steps) -> dict:
    keys = ANALYSIS_DESCENT_KEYS
    current, trials, kept, best_row = _coord_desc_frozen(
        A, keys, lambda: score_analysis_traces(steps), 0.004, "analysis")
    full = _snapshot(A, ANALYSIS_KEYS)
    full.update(current)
    _apply(A, full)
    return {"mode": "frozen", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "best": {k: best_row[k] for k in best_row if k != "rows"}}


def tune_battle_compact(games: int, confirm: int, seed: int) -> dict:
    current, trials, kept, _ = _coord_desc(
        S, BATTLE_COMPACT_KEYS, lambda n, s: _battle_cfg(n, s, "greedy", "maxdamage"),
        lambda r: r["winrate_decided"], games, seed, 0.01, "battle")
    full = _snapshot(S, BATTLE_KEYS)
    full.update(current)
    _apply(S, full)
    confirm_row = _battle_cfg(confirm, seed + 900, "greedy", "maxdamage")
    vs_random = _battle_cfg(max(250, games), seed + 1400, "greedy", "random")
    return {"mode": "compact-descent", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm_vs_maxdamage": confirm_row, "vs_random": vs_random}


def tune_battle_round2(games: int, confirm: int, seed: int) -> dict:
    """Continue from the joint run: search KO / heal / item around current W_TAKEN."""
    current, trials, kept, _ = _coord_desc(
        S, BATTLE_ROUND2_KEYS, lambda n, s: _battle_cfg(n, s, "greedy", "maxdamage"),
        lambda r: r["winrate_decided"], games, seed, 0.01, "battle2")
    full = _snapshot(S, BATTLE_KEYS)
    full.update(current)
    _apply(S, full)
    confirm_row = _battle_cfg(confirm, seed + 901, "greedy", "maxdamage")
    vs_random = _battle_cfg(max(150, games), seed + 1401, "greedy", "random")
    return {"mode": "round2-descent", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm_vs_maxdamage": confirm_row, "vs_random": vs_random}


def tune_select_round2(games: int, confirm: int, seed: int) -> dict:
    current, trials, kept, _ = _coord_desc(
        T, SELECT_ROUND2_KEYS, _select_cfg, lambda r: r["winrate_a"], games, seed, 0.01, "select2")
    full = _snapshot(T, SELECT_KEYS)
    full.update(current)
    _apply(T, full)
    confirm_row = _select_cfg(confirm, seed + 701)
    confirm_row["name"] = "confirm"
    return {"mode": "round2-descent", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm": confirm_row}


def _meta_rank_cfg(_n: int = 0, _seed: int = 0) -> dict:
    from eval_meta import ranking_score
    return ranking_score()


def tune_meta_ranking() -> dict:
    """Coordinate descent on the battle-free ranking score (instant)."""
    current, trials, kept, best_row = _coord_desc(
        J, META_DESCENT_KEYS, _meta_rank_cfg, lambda r: r["score"], 0, 0, 0.008, "meta")
    full = _snapshot(J, META_KEYS)
    full.update(current)
    _apply(J, full)
    confirm = _meta_rank_cfg()
    confirm["name"] = "confirm"
    return {"mode": "ranking", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm": confirm}


def tune_select_compact(games: int, confirm: int, seed: int) -> dict:
    current, trials, kept, _ = _coord_desc(
        T, SELECT_COMPACT_KEYS, _select_cfg, lambda r: r["winrate_a"], games, seed, 0.01, "select")
    full = _snapshot(T, SELECT_KEYS)
    full.update(current)
    _apply(T, full)
    confirm_row = _select_cfg(confirm, seed + 700)
    confirm_row["name"] = "confirm"
    return {"mode": "compact-descent", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm": confirm_row}


def tune_meta_descent(games: int, confirm: int, seed: int) -> dict:
    current, trials, kept, _ = _coord_desc(
        J, META_DESCENT_KEYS, _meta_cfg, lambda r: r["score"], games, seed, 0.008, "meta")
    full = _snapshot(J, META_KEYS)
    full.update(current)
    _apply(J, full)
    confirm_row = _meta_cfg(confirm, seed + 600)
    confirm_row["name"] = "confirm"
    return {"mode": "descent", "kept": kept, "trials": trials, "weights": full,
            "winner": "descent:" + (",".join(kept) if kept else "baseline"),
            "confirm": confirm_row}


def _print_analysis_rows(rows):
    for r in rows:
        ab = "-" if r["abilityTop1"] is None else f"{100 * r['abilityTop1']:.1f}%"
        it = "-" if r["itemTop1"] is None else f"{100 * r['itemTop1']:.1f}%"
        print(f"    seen {r['movesSeen']}: recall {100 * r['moveRecall']:.1f}%  "
              f"prec {100 * r['movePrecision']:.1f}%  ab {ab}  item {it}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target",
                    choices=("all", "battle", "select", "analysis", "verify", "predict", "meta"),
                    default="all")
    ap.add_argument("--mode", choices=("grid", "descent", "joint", "continue"), default="joint")
    ap.add_argument("--games", type=int, default=160,
                    help="games per live trial (battle / selector / meta)")
    ap.add_argument("--confirm", type=int, default=250)
    ap.add_argument("--traces", type=int, default=280,
                    help="shared random-rules games used to tune C/V/G")
    ap.add_argument("--budget", type=int, default=2000,
                    help="hard cap on live battle games for --mode continue")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-patch", action="store_true",
                    help="do not write winning constants back into heuristic source files")
    args = ap.parse_args(argv)
    t0 = time.time()
    out: dict = {}

    if args.mode == "continue":
        return _main_continue(args, t0)

    joint = args.mode == "joint" or args.target == "all"
    traces = None

    need_traces = joint or args.target in ("all", "analysis", "verify", "predict")
    if need_traces and args.mode in ("joint", "descent"):
        print(f"\n=== collect {args.traces} random-rules traces for C/V/G (seed {args.seed}) ===",
              flush=True)
        t1 = time.time()
        traces = collect_traces(args.traces, args.seed)
        print(f"  {traces['games']} games, {len(traces['steps'])} steps, "
              f"greedy vs maxdamage {100 * traces['winrate_a']:.1f}%  "
              f"{time.time() - t1:.1f}s", flush=True)
        out["traces"] = {"games": traces["games"], "steps": len(traces["steps"]),
                         "winrate_a": traces["winrate_a"]}

    if args.target in ("all", "verify") and traces is not None:
        print("\n=== verifier frozen descent ===", flush=True)
        out["verify"] = tune_verify_frozen(traces["steps"])
        print(f"  WINNER {out['verify']['winner']}  score {out['verify']['best']['score']:.3f}")

    if args.target in ("all", "predict") and traces is not None:
        print("\n=== predictor frozen descent ===", flush=True)
        out["predict"] = tune_predict_frozen(traces["steps"])
        print(f"  WINNER {out['predict']['winner']}  score {out['predict']['best']['score']:.3f}"
              f"  agree@1800 {100 * out['predict']['best']['agree1800']:.1f}%")

    if args.target in ("all", "analysis") and traces is not None and args.mode in ("joint", "descent"):
        print("\n=== analyzer frozen descent ===", flush=True)
        out["analysis"] = tune_analysis_frozen(traces["steps"])
        print(f"  WINNER {out['analysis']['winner']}  score {out['analysis']['best']['score']:.3f}")
        if out["analysis"]["best"].get("rows"):
            _print_analysis_rows(out["analysis"]["best"]["rows"])
    elif args.target in ("all", "analysis"):
        print(f"\n=== analyzer {args.mode}, {args.games} then {args.confirm} ===", flush=True)
        fn = tune_analysis_descent if args.mode == "descent" else tune_analysis
        out["analysis"] = fn(args.games, args.confirm, args.seed + 5)
        print(f"  WINNER {out['analysis']['winner']}")
        _print_analysis_rows(out["analysis"]["confirm"]["rows"])

    if traces is not None and args.target in ("all", "verify", "predict", "analysis"):
        print(f"\n=== confirm C/V/G on {args.confirm} fresh games ===", flush=True)
        t1 = time.time()
        confirm = collect_traces(args.confirm, args.seed + 77)
        if "analysis" in out:
            c_a = score_analysis_traces(confirm["steps"])
            out["analysis"]["confirm"] = c_a
            print(f"  analysis confirm score {c_a['score']:.3f}")
            _print_analysis_rows(c_a["rows"])
        if "verify" in out:
            c_v = score_verify_traces(confirm["steps"])
            out["verify"]["confirm"] = c_v
            print(f"  verify   confirm score {c_v['score']:.3f}  "
                  f"acc {100 * c_v['accuracy']:.1f}%  hidden-unk {100 * c_v['hiddenUnknown']:.1f}%")
        if "predict" in out:
            c_p = score_predict_traces(confirm["steps"])
            out["predict"]["confirm"] = c_p
            print(f"  predict  confirm score {c_p['score']:.3f}  "
                  f"agree@1800 {100 * c_p['agree1800']:.1f}%  agree@1000 {100 * c_p['agree1000']:.1f}%")
        print(f"  confirm collect {confirm['games']} games in {time.time() - t1:.1f}s", flush=True)

    if args.target in ("all", "battle"):
        print(f"\n=== battle compact descent, {args.games} then {args.confirm} ===", flush=True)
        if args.mode == "grid":
            out["battle"] = tune_battle(args.games, args.confirm, args.seed)
        elif args.mode == "descent":
            out["battle"] = tune_battle_descent(args.games, args.confirm, args.seed)
        else:
            out["battle"] = tune_battle_compact(args.games, args.confirm, args.seed)
        c = out["battle"]["confirm_vs_maxdamage"]
        r = out["battle"]["vs_random"]
        print(f"  WINNER {out['battle']['winner']}")
        print(f"  confirm vs maxdamage {100 * c['winrate_a']:.1f}% "
              f"({c['wins_a']}-{c['wins_b']}-{c['ties']})")
        print(f"  vs random            {100 * r['winrate_a']:.1f}% "
              f"({r['wins_a']}-{r['wins_b']}-{r['ties']})")

    if args.target in ("all", "select"):
        print(f"\n=== selector compact descent, {args.games} then {args.confirm} ===", flush=True)
        if args.mode == "grid":
            out["select"] = tune_select(args.games, args.confirm, args.seed + 3)
        elif args.mode == "descent":
            out["select"] = tune_select_descent(args.games, args.confirm, args.seed + 3)
        else:
            out["select"] = tune_select_compact(args.games, args.confirm, args.seed + 3)
        c = out["select"]["confirm"]
        print(f"  WINNER {out['select']['winner']}")
        print(f"  confirm {100 * c['winrate_a']:.1f}% ({c['wins_a']}-{c['wins_b']}-{c['ties']})")

    if args.target in ("all", "meta"):
        print(f"\n=== metagame descent (predicted usage vs random teams), "
              f"{args.games} then {args.confirm} ===", flush=True)
        out["meta"] = tune_meta_descent(args.games, args.confirm, args.seed + 9)
        c = out["meta"]["confirm"]
        print(f"  WINNER {out['meta']['winner']}")
        print(f"  confirm {100 * c['winrate_a']:.1f}% ({c['wins_a']}-{c['wins_b']}-{c['ties']})"
              f"  leftovers-drop {c['leftoversDrop']:.4f}")

    if not args.no_patch:
        patched = {}
        for name, payload in out.items():
            if name in _PATCH_FILES and isinstance(payload, dict) and payload.get("weights"):
                patched[name] = patch_constants(name, payload["weights"])
                print(f"  patched heuristics {name}: {', '.join(patched[name]) or 'no edits'}")
        out["patched"] = patched

    out["seconds"] = round(time.time() - t0, 1)
    print(f"\ndone in {out['seconds']}s", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


def _main_continue(args, t0: float) -> int:
    """Second pass after the joint run: battle/select round-2, retune G/J metrics.

    Live battle budget is hard-capped at ``args.budget`` (default 2000). Frozen
    C/V/G descent on collected traces does not count against it. Early-stop:
    skip confirm / later slots once a slot keeps nothing and the budget is tight.
    """
    budget = max(200, int(args.budget))
    used = 0
    out: dict = {"mode": "continue", "budget": budget}
    seed = args.seed + 100

    # --- traces for G (and a light V/C check); ~200 games
    n_traces = min(200, max(80, budget // 10))
    print(f"\n=== continue: collect {n_traces} traces for G/V/C "
          f"(budget {budget}, seed {seed}) ===", flush=True)
    t1 = time.time()
    traces = collect_traces(n_traces, seed)
    used += traces["games"]
    print(f"  {traces['games']} games, {len(traces['steps'])} steps, "
          f"{time.time() - t1:.1f}s  (used {used}/{budget})", flush=True)
    out["traces"] = {"games": traces["games"], "steps": len(traces["steps"]),
                     "winrate_a": traces["winrate_a"]}

    print("\n=== predictor frozen descent (entropy-gap score) ===", flush=True)
    out["predict"] = tune_predict_frozen(traces["steps"])
    print(f"  WINNER {out['predict']['winner']}  score {out['predict']['best']['score']:.3f}"
          f"  gap {out['predict']['best'].get('entropyGap', 0):.3f}"
          f"  agree@1800 {100 * out['predict']['best']['agree1800']:.1f}%")

    print("\n=== verifier frozen descent ===", flush=True)
    out["verify"] = tune_verify_frozen(traces["steps"])
    print(f"  WINNER {out['verify']['winner']}  score {out['verify']['best']['score']:.3f}")

    print("\n=== analyzer frozen descent ===", flush=True)
    out["analysis"] = tune_analysis_frozen(traces["steps"])
    print(f"  WINNER {out['analysis']['winner']}  score {out['analysis']['best']['score']:.3f}")

    print("\n=== metagame ranking descent (0 battles) ===", flush=True)
    out["meta"] = tune_meta_ranking()
    c = out["meta"]["confirm"]
    print(f"  WINNER {out['meta']['winner']}  score {c['score']:.3f}"
          f"  leftovers-drop {c['leftoversDrop']:.4f}  sleep-drop {c['sleepDrop']:.4f}")

    # --- battle round 2: spend most of the remaining budget
    remaining = budget - used
    # 13 trials (1 baseline + 6 keys * 2) + confirm + vs_random
    n_trials = 1 + 2 * len(BATTLE_ROUND2_KEYS)
    confirm_b = min(200, max(100, remaining // 8))
    vs_rand = min(150, max(80, remaining // 10))
    per = max(40, (remaining - confirm_b - vs_rand) // n_trials)
    # Cap so we do not blow past budget if a trial overshoots.
    if per * n_trials + confirm_b + vs_rand > remaining:
        per = max(40, (remaining - confirm_b - vs_rand) // n_trials)
    print(f"\n=== battle round-2 descent, {per}/trial then confirm {confirm_b} "
          f"+ vs-random {vs_rand}  (used {used}/{budget}) ===", flush=True)
    out["battle"] = tune_battle_round2(per, confirm_b, seed + 3)
    used += per * n_trials + confirm_b + vs_rand
    c = out["battle"]["confirm_vs_maxdamage"]
    r = out["battle"]["vs_random"]
    print(f"  WINNER {out['battle']['winner']}")
    print(f"  confirm vs maxdamage {100 * c['winrate_a']:.1f}% "
          f"({c['wins_a']}-{c['wins_b']}-{c['ties']})")
    print(f"  vs random            {100 * r['winrate_a']:.1f}% "
          f"({r['wins_a']}-{r['wins_b']}-{r['ties']})")
    print(f"  budget ~{used}/{budget}", flush=True)

    # Early stop: if battle kept nothing, skip select round-2 unless plenty left.
    remaining = budget - used
    battle_kept = bool(out["battle"].get("kept"))
    if remaining >= 300 and (battle_kept or remaining >= 500):
        n_sel = 1 + 2 * len(SELECT_ROUND2_KEYS)
        confirm_s = min(120, max(80, remaining // 6))
        per_s = max(40, (remaining - confirm_s) // n_sel)
        print(f"\n=== selector round-2 descent, {per_s}/trial then confirm {confirm_s} "
              f"(used {used}/{budget}) ===", flush=True)
        out["select"] = tune_select_round2(per_s, confirm_s, seed + 5)
        used += per_s * n_sel + confirm_s
        c = out["select"]["confirm"]
        print(f"  WINNER {out['select']['winner']}")
        print(f"  confirm {100 * c['winrate_a']:.1f}% ({c['wins_a']}-{c['wins_b']}-{c['ties']})")
    else:
        print(f"\n=== selector round-2 skipped "
              f"(battle kept={battle_kept}, remaining={remaining}) ===", flush=True)
        out["select"] = {"skipped": True, "reason": "converged_or_budget"}

    # Light confirm of G/V/C on leftover budget (optional).
    remaining = budget - used
    if remaining >= 80:
        n_c = min(150, remaining)
        print(f"\n=== confirm G/V/C on {n_c} fresh games ===", flush=True)
        confirm = collect_traces(n_c, seed + 77)
        used += confirm["games"]
        out["predict"]["confirm"] = score_predict_traces(confirm["steps"])
        out["verify"]["confirm"] = score_verify_traces(confirm["steps"])
        out["analysis"]["confirm"] = score_analysis_traces(confirm["steps"])
        cp, cv, ca = out["predict"]["confirm"], out["verify"]["confirm"], out["analysis"]["confirm"]
        print(f"  predict  score {cp['score']:.3f}  gap {cp.get('entropyGap', 0):.3f}  "
              f"agree@1800 {100 * cp['agree1800']:.1f}%")
        print(f"  verify   score {cv['score']:.3f}  acc {100 * cv['accuracy']:.1f}%")
        print(f"  analysis score {ca['score']:.3f}")
    else:
        print(f"\n=== helper confirm skipped (remaining={remaining}) ===", flush=True)

    if not args.no_patch:
        patched = {}
        for name, payload in out.items():
            if name in _PATCH_FILES and isinstance(payload, dict) and payload.get("weights"):
                patched[name] = patch_constants(name, payload["weights"])
                print(f"  patched heuristics {name}: {', '.join(patched[name]) or 'no edits'}")
        out["patched"] = patched

    out["games_used"] = used
    out["seconds"] = round(time.time() - t0, 1)
    print(f"\ndone in {out['seconds']}s  (~{used}/{budget} games)", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
