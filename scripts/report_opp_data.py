"""Step 3 data check: per source, how many opponent decisions were recorded and what they look like.

    python scripts/report_opp_data.py data/probe/step3/rec          # generated styles summed into one line
    python scripts/report_opp_data.py data/probe/step3/rec --all    # every style on its own line

Columns: games and decisions, decisions per game, share of switches, how often the opponent chose what Greedy /
MaxDamage would have chosen (a Greedy opponent should be near 100% =Greedy), and label errors (must be 0).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battle_bot.opp_record import read_dir  # noqa: E402


def group(source: str, every: bool) -> str:
    if every:
        return source
    if re.fullmatch(r"heldout_style\d+", source):
        return "heldout_styles"
    if re.fullmatch(r"style\d+", source):
        return "styles"
    return source


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    st = defaultdict(lambda: {"rows": 0, "games": set(), "switch": 0, "greedy": 0, "maxdamage": 0, "bad": 0})
    shapes, nonfinite, total = set(), 0, 0
    for r in read_dir(a.path):
        s = st[group(r["source"], a.all)]
        lab = r["label"]
        s["rows"] += 1
        s["games"].add(r["game"])
        s["switch"] += lab >= 6
        s["greedy"] += r["greedy"] == lab
        s["maxdamage"] += r["maxdamage"] == lab
        s["bad"] += not bool(r["mask"][lab])
        shapes.add((r["num"].shape, r["ids"].shape, r["glob"].shape))
        nonfinite += not (np.isfinite(r["num"].astype(np.float32)).all() and np.isfinite(r["glob"]).all())
        total += 1
    if not total:
        raise SystemExit(f"no records under {a.path}")
    print(f"{'source':20s} {'games':>6s} {'decisions':>9s} {'per game':>8s} {'switch':>7s} {'=Greedy':>8s} "
          f"{'=MaxDmg':>8s} {'bad':>4s}")
    for name in sorted(st, key=lambda n: (n.startswith("heldout"), n)):
        s = st[name]
        n, g = s["rows"], len(s["games"])
        print(f"{name:20s} {g:6d} {n:9d} {n / max(1, g):8.1f} {s['switch'] / n:7.0%} {s['greedy'] / n:8.0%} "
              f"{s['maxdamage'] / n:8.0%} {s['bad']:4d}")
    print(f"\n{total} decisions; feature shapes {sorted(shapes)}; rows with NaN/inf: {nonfinite}")
    if len(shapes) > 1 or nonfinite or any(s["bad"] for s in st.values()):
        print("PROBLEM: mixed shapes, non-finite features or labels outside the legal mask")


if __name__ == "__main__":
    main()