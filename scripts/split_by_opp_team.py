"""Paired comparison of two runs on the same games, split by the opponent's team-set draw (both runs draw the same
team per pair): as-is, repaired, sweep-fallback, own team (as-is + repaired) and all.

    python scripts/split_by_opp_team.py ~/bench/kakuna_vs_b_step5o2_kall.jsonl ~/bench/kakuna_vs_b_step5r2_kall.jsonl
"""
from __future__ import annotations

import json
import math
import os
import sys


def load(path: str) -> dict:
    out = {}
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            a = r.get("assignment") or {}
            if r.get("error") or "pair" not in a or "p2" not in r:
                continue
            status = ("sweep-fallback" if a.get("opp_team") == "sweep-fallback" else
                      "repaired" if a.get("opp_team_repaired") else "as-is" if a.get("opp_team") else "none")
            s = 0.5 if r.get("winner") is None else float(r["winner"] == r["p2"])
            out[(str(a.get("k", "0")), int(a["pair"]), int(a["swap"]))] = (s, status)
    return out


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2:
        print(__doc__)
        return 2
    new, old = load(args[0]), load(args[1])
    pairs = {}
    for (k, p, _s) in new:
        if all((k, p, s) in new and (k, p, s) in old for s in (0, 1)):
            st = {new[(k, p, s)][1] for s in (0, 1)}
            pairs[(k, p)] = st.pop() if len(st) == 1 else "mixed"
    groups = {"as-is": {"as-is"}, "repaired": {"repaired"}, "sweep-fallback": {"sweep-fallback"},
              "own team (as-is + repaired)": {"as-is", "repaired"}, "all": None}
    print(f"{os.path.basename(args[0])} vs {os.path.basename(args[1])}")
    for label, want in groups.items():
        sel = [kp for kp, st in pairs.items() if want is None or st in want]
        n = len(sel)
        if not n:
            print(f"  {label:30s} no pairs")
            continue
        sn = [(new[(*kp, 0)][0] + new[(*kp, 1)][0]) / 2 for kp in sel]
        so = [(old[(*kp, 0)][0] + old[(*kp, 1)][0]) / 2 for kp in sel]
        d = [a - b for a, b in zip(sn, so)]
        m = sum(d) / n
        ci = 1.96 * math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("nan")
        print(f"  {label:30s} {n:4d} pairs: {100 * sum(sn) / n:5.1f}% vs {100 * sum(so) / n:5.1f}%; "
              f"paired difference {100 * m:+.1f} ± {100 * ci:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())