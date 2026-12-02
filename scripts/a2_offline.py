#!/usr/bin/env python3
"""A2, offline (README section 16): does a priced position score rank positions better than the HP rule?

The search's leaf is the HP rule: (our HP fractions - theirs) / team size. A2 adds priced terms, weights fitted on human
replays (Nov 2): status (sleep -1.00, paralysis -0.58, burn -0.50, poison -0.67, toxic -0.29, freeze -0.56, in units of one
full Pokemon), each boost stage +0.36, each hazard layer on the foe's side +0.24 (less ours), Substitute +1.6, Leech Seed
on us -0.56, screens +0.40, alive count +0.42.

Positions: Greedy-vs-Greedy games (fixed and v2 random rules), decisions with turn 8-40, both sides. The leaves are
evaluated on the full battle, as the search evaluates them on its guessed worlds. Outcome: the game result for that side.
Cross-fitted by game (5 folds): a two-parameter logistic calibration (scale, bias) of each leaf, fitted on four folds
and scored on the fifth. Bootstrap over games for the differences.

Pre-registered gate (A2 -> screen): the priced leaf lowers held-out log-loss against the HP rule, with the game-bootstrap
95% interval above 0, and its AUC is higher.

    python scripts/a2_offline.py --games 300 --json runs/recheck/a2_offline.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from battle_bot.h2h import new_game  # noqa: E402
from engine import observe  # noqa: E402
from heuristics.score import pick  # noqa: E402

WEIGHTS = {"sleep": -1.00, "par": -0.58, "brn": -0.50, "psn": -0.67, "tox": -0.29, "frz": -0.56,
           "boost": 0.36, "spikes": 0.24, "substitute": 1.6, "leechseed": -0.56, "screens": 0.40, "alive": 0.42}
STATUS_KEY = {"slp": "sleep", "par": "par", "brn": "brn", "psn": "psn", "tox": "tox", "frz": "frz"}
BOOST_STATS = ("atk", "def", "spa", "spd", "spe")


def _alive(side):
    return [p for p in side.team if not p.fainted and p.maxhp]


def features(battle, me: int) -> dict[str, float]:
    """The HP rule and the priced terms, from ``me``'s side of the full battle (each as side minus foe)."""
    side, foe = battle.sides[me], battle.sides[1 - me]
    n = float(max(1, len(side.team), len(foe.team)))
    hp_diff = sum(p.hp / p.maxhp for p in _alive(side)) - sum(p.hp / p.maxhp for p in _alive(foe))
    c = {k: 0.0 for k in WEIGHTS}
    c["alive"] = len(_alive(side)) - len(_alive(foe))
    for sd, sign in ((side, 1.0), (foe, -1.0)):
        for p in _alive(sd):
            if p.status in STATUS_KEY:
                c[STATUS_KEY[p.status]] += sign
        act = sd.active
        if act is not None and not act.fainted:
            c["boost"] += sign * sum(max(0, act.boosts.get(s, 0)) for s in BOOST_STATS)
            c["substitute"] += sign * ("substitute" in act.volatiles)
            if sd is side:
                c["leechseed"] += sign * ("leechseed" in act.volatiles)
        c["screens"] += sign * sum(1 for k in ("reflect", "lightscreen") if k in sd.conditions)
    c["spikes"] = (foe.conditions.get("spikes", {}).get("layers", 1) if "spikes" in foe.conditions else 0) \
        - (side.conditions.get("spikes", {}).get("layers", 1) if "spikes" in side.conditions else 0)
    priced = hp_diff + sum(WEIGHTS[k] * c[k] for k in WEIGHTS)
    return {"hp": hp_diff / n, "priced": priced / n}


def run(games: int, seed: int, lo: int = 8, hi: int = 40, max_steps: int = 1000) -> dict:
    rows = []                                             # (game, hp, priced, outcome)
    for g in range(games):
        v2 = g % 2 == 1
        battle, rules, dex = new_game("gen3_ou", 1.0 if v2 else 0.0, seed + g, v2=v2)
        import random as _r
        tiebreak = _r.Random(seed + g)
        snaps = []                                        # (side, features) at decisions in the window
        steps = 0
        while not battle.ended and steps < max_steps:
            choices = {}
            for side in (0, 1):
                req = battle.request(side)
                if req.kind in ("wait", "end") or not req.actions:
                    continue
                if lo <= battle.turn <= hi:
                    f = features(battle, side)
                    snaps.append((side, f))
                choices[side] = pick(observe(battle, side), req, dex, mode="greedy", rules=rules,
                                     rng=_r.Random(tiebreak.randrange(2 ** 31)))
            battle.step(choices)
            steps += 1
        w = battle.winner
        for side, f in snaps:
            outcome = 0.5 if w is None else (1.0 if w == side else 0.0)
            rows.append((g, f["hp"], f["priced"], outcome))
    return analyse(rows, games)


def _auc(x: np.ndarray, y: np.ndarray) -> float:
    keep = (y == 0.0) | (y == 1.0)                       # ties (0.5) are not ordered
    x, y = x[keep], y[keep]
    pos, neg = x[y == 1.0], x[y == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    rank = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="mergesort"), kind="mergesort") + 1.0
    # average ranks over ties
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    avg = np.empty_like(sorted_v)
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        avg[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks = np.empty_like(avg)
    ranks[order] = avg
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _fit_logistic(x: np.ndarray, y: np.ndarray, iters: int = 30) -> tuple[float, float]:
    """(bias, scale) of a logistic p = sigmoid(bias + scale * x), by Newton's method on the soft labels y in [0, 1]."""
    a, b = 0.0, 1.0
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(iters):
        z = np.clip(a + b * x, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - y)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, grad)
        a, b = a - step[0], b - step[1]
    return float(a), float(b)


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _crossfit(x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Held-out probabilities and their per-row log-losses, with the logistic fitted on the other folds."""
    p = np.empty_like(x)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        a, b = _fit_logistic(x[tr], y[tr])
        p[te] = 1.0 / (1.0 + np.exp(-np.clip(a + b * x[te], -30, 30)))
    eps = 1e-9
    ll_rows = -(y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p, eps, 1 - eps)))
    return p, ll_rows


def analyse(rows: list, games: int, boots: int = 1000, seed: int = 0) -> dict:
    if not rows:
        return {"games": games, "positions": 0}
    g = np.array([r[0] for r in rows])
    hp = np.array([r[1] for r in rows])
    pr = np.array([r[2] for r in rows])
    y = np.array([r[3] for r in rows])
    ids = np.unique(g)
    rng = np.random.default_rng(seed)
    fold_of_game = {gid: i % 5 for i, gid in enumerate(rng.permutation(ids))}
    folds = np.array([fold_of_game[x] for x in g])
    _, ll_hp = _crossfit(hp, y, folds)
    _, ll_pr = _crossfit(pr, y, folds)
    auc_hp, auc_pr = _auc(hp, y), _auc(pr, y)
    base = {"hp_logloss": float(ll_hp.mean()), "priced_logloss": float(ll_pr.mean()),
            "hp_auc": auc_hp, "priced_auc": auc_pr}
    # bootstrap over games: resample game ids, recompute the mean log-loss difference and AUC difference
    by_game = {gid: np.where(g == gid)[0] for gid in ids}
    d_ll, d_auc = [], []
    for _ in range(boots):
        pick_ids = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([by_game[i] for i in pick_ids])
        d_ll.append(float((ll_hp[idx] - ll_pr[idx]).mean()))
        d_auc.append(_auc(pr[idx], y[idx]) - _auc(hp[idx], y[idx]))
    d_ll, d_auc = np.array(d_ll), np.array(d_auc)
    base.update({
        "logloss_gain": base["hp_logloss"] - base["priced_logloss"],
        "logloss_gain_ci": [float(np.percentile(d_ll, 2.5)), float(np.percentile(d_ll, 97.5))],
        "auc_gain": auc_pr - auc_hp,
        "auc_gain_ci": [float(np.nanpercentile(d_auc, 2.5)), float(np.nanpercentile(d_auc, 97.5))],
        "games": games, "positions": int(len(rows)),
    })
    base["gate"] = "PASS" if (base["logloss_gain"] > 0 and base["logloss_gain_ci"][0] > 0 and base["auc_gain"] > 0) \
        else "FAIL"
    return base


def summary(result: dict) -> list[str]:
    if not result.get("positions"):
        return ["no positions"]
    return [f"{result['positions']} positions over {result['games']} games",
            f"  AUC   HP rule {result['hp_auc']:.3f}   priced {result['priced_auc']:.3f}   "
            f"gain {result['auc_gain']:+.3f}  CI [{result['auc_gain_ci'][0]:+.3f}, {result['auc_gain_ci'][1]:+.3f}]",
            f"  log-loss HP rule {result['hp_logloss']:.4f}   priced {result['priced_logloss']:.4f}   "
            f"gain {result['logloss_gain']:+.4f}  CI [{result['logloss_gain_ci'][0]:+.4f}, "
            f"{result['logloss_gain_ci'][1]:+.4f}]",
            f"  gate (A2 -> screen): {result['gate']}"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=9_700_000)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    result = run(a.games, a.seed)
    print("\n".join(summary(result)))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
