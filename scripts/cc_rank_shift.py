"""Does our continuation policy change which actions look best?

continuation_check stores, per position, label_q (oracle action values: the action, then Greedy for
both sides; 32 rollouts per action) and new_q (the same actions with our side continuing by the
run's --policy; 2 x --rollouts per action). A stronger continuation shifts all values together,
which changes no decision; what matters is how the values move relative to each other.

Per run this reports the noise-corrected correlation between the two sets of relative action values
(1.0 = the continuation changes no ranking) and the variance of the relative change beyond rollout
noise. Put the --policy greedy run first: its correlation should come out near 1 and its excess near
0, which validates the noise model. With --qbench it also regrades QBench choices against new_q on
the same positions.

    python scripts/cc_rank_shift.py runs/2_search/cc_greedy.json runs/2_search/cc_fast.json
    python scripts/cc_rank_shift.py runs/2_search/cc_greedy.json runs/2_search/cc_fast.json --qbench runs/3_value/data_100k/qbench_v100k.json --compare "sharp=greedy"
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load_entries(path: str) -> list[dict]:
    with open(path) as f:
        d = json.load(f)
    for v in d.values() if isinstance(d, dict) else [d]:
        if isinstance(v, list) and v and isinstance(v[0], dict) and "label_q" in v[0]:
            return v
    raise SystemExit(f"{path}: no per-position entries with label_q and new_q (was the patch in before this run?)")


def pos_key(p: dict, i: int):
    return (p["key"], p["step"]) if "key" in p and "step" in p else ("index", i)


def noise_var(q: np.ndarray, k: int, signed: bool) -> np.ndarray:
    """Variance of a k-rollout mean of results in [-1, 1] (signed) or [0, 1]; ties make it a slight overestimate."""
    return ((1 - q * q) if signed else q * (1 - q)) / k


def shift_stats(p: dict, k_label: int, k_new: int, signed: bool):
    """Noise-corrected [variance of the relative change, spread of label values, spread of new values]."""
    lq, nq = np.asarray(p["label_q"], float), np.asarray(p["new_q"], float)
    n = len(lq)
    if n < 2 or len(nq) != n:
        return None
    zl, zn = noise_var(lq, k_label, signed).mean(), noise_var(nq, k_new, signed).mean()
    cl, cn = lq - lq.mean(), nq - nq.mean()
    d = cn - cl
    return np.array([d @ d / (n - 1) - zl - zn, cl @ cl / (n - 1) - zl, cn @ cn / (n - 1) - zn])


def corr(s: np.ndarray) -> float:
    e, vl, vn = s.mean(0)
    return float((vl + vn - e) / (2 * np.sqrt(vl * vn))) if vl > 0 and vn > 0 else float("nan")


def mean_ci(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return float(x.mean()), float(half)


def boot(fn, m: int, b: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.integers(0, m, m)) for _ in range(b)])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def pair(spec: str, names) -> tuple[str, str]:
    parts = spec.split("=")
    for i in range(1, len(parts)):
        x, y = "=".join(parts[:i]), "=".join(parts[i:])
        if x in names and y in names:
            return x, y
    raise SystemExit(f"--compare {spec!r}: both sides must be procedures in the QBench JSON: {sorted(names)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="continuation_check JSONs; put the --policy greedy noise floor first")
    ap.add_argument("--label-rollouts", type=int, default=32, help="rollouts per action in the QBench labels")
    ap.add_argument("--new-rollouts", type=int, default=16, help="2 x --rollouts of the continuation_check runs")
    ap.add_argument("--qbench", help="QBench JSON with stored choices, to regrade them against new_q")
    ap.add_argument("--compare", nargs="*", default=[], help="A=B pairs of procedures from the QBench JSON")
    a = ap.parse_args()

    runs = {path: {pos_key(p, i): p for i, p in enumerate(load_entries(path))} for path in a.runs}
    signed = any(min(min(p["label_q"]), min(p["new_q"])) < 0 for r in runs.values() for p in r.values())
    print(f"action values on a {'[-1, 1]' if signed else '[0, 1]'} scale; noise model: "
          f"{a.label_rollouts} label rollouts and {a.new_rollouts} continuation rollouts per action")

    stats: dict[str, dict] = {}
    for path, r in runs.items():
        st = {}
        for k, p in r.items():
            s = shift_stats(p, a.label_rollouts, a.new_rollouts, signed)
            if s is not None:
                st[k] = s
        stats[path] = st
        arr = np.array(list(st.values()))
        ex, ex_ci = mean_ci(arr[:, 0])
        lo, hi = boot(lambda idx: corr(arr[idx]), len(arr))
        print(f"{path}: {len(arr)} positions; correlation of relative action values with the Greedy-continuation "
              f"labels {corr(arr):.3f} [{lo:.3f}, {hi:.3f}]; relative change beyond noise {ex:+.5f} +- {ex_ci:.5f} "
              f"(label spread {arr[:, 1].mean():.5f})")

    floor = a.runs[0]
    for path in a.runs[1:]:
        keys = [k for k in stats[path] if k in stats[floor]]
        if len(keys) < 2:
            print(f"{path}: no positions in common with {floor}")
            continue
        f_arr = np.array([stats[floor][k] for k in keys])
        p_arr = np.array([stats[path][k] for k in keys])
        dex, dci = mean_ci(p_arr[:, 0] - f_arr[:, 0])
        lo, hi = boot(lambda idx: corr(p_arr[idx]) - corr(f_arr[idx]), len(keys))
        print(f"{path} - {floor} on {len(keys)} shared positions: correlation {corr(p_arr) - corr(f_arr):+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]; relative change beyond noise {dex:+.5f} +- {dci:.5f}")

    if not a.qbench:
        return
    with open(a.qbench) as f:
        qb = {(p["key"], p["step"]): p for p in json.load(f)["per_position"] if "choice" in p}
    if not qb:
        raise SystemExit(f"{a.qbench}: no stored choices (run QBench with the choice patch)")
    names = next(iter(qb.values()))["choice"].keys()
    for spec in a.compare:
        A, B = pair(spec, names)
        for path, r in runs.items():
            rows, bad = [], 0
            for k, p in r.items():
                q = qb.get(k)
                if q is None or A not in q["choice"] or B not in q["choice"]:
                    continue
                lq, nq = np.asarray(p["label_q"], float), np.asarray(p["new_q"], float)
                ca, cb = q["choice"][A], q["choice"][B]
                if abs(lq.max() - lq[ca] - q["regret"][A]) > 1e-3:
                    bad += 1
                rows.append((lq[cb] - lq[ca], nq[cb] - nq[ca]))
            if not rows:
                print(f"{spec}: no positions of {path} found in {a.qbench}")
                continue
            if bad > 0.02 * len(rows):
                print(f"{spec}: stored choices disagree with label_q on {bad}/{len(rows)} positions of {path}; "
                      "action order or position matching differs, regrade skipped")
                continue
            rows = np.array(rows)
            (m1, c1), (m2, c2) = mean_ci(rows[:, 0]), mean_ci(rows[:, 1])
            print(f"{A} - {B} on {len(rows)} positions of {path}: regret {m1:+.4f} +- {c1:.4f} with Greedy-continuation "
                  f"labels, {m2:+.4f} +- {c2:.4f} with this run's continuation")


if __name__ == "__main__":
    main()