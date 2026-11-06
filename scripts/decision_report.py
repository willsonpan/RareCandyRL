#!/usr/bin/env python3
"""Decide the two candidate changes against the V100k-only frozen bot (pace/decision_tests.slurm).

Rule (the research summary in README.md): adopt a candidate only if its own confirmation (pairs 200-399) is positive AND the
pooled 400 pairs have a 95% interval above zero. Screen results are shown but do not decide.

    python3 scripts/decision_report.py [--bench runs/bench]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIRED = re.compile(r"paired difference ([+-]?\d+\.\d+) ± (\d+\.\d+)")


def paired(new: Path, base: Path) -> tuple[float, float] | None:
    if not new.exists() or not base.exists():
        return None
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "paired_compare.py"), str(new), str(base)],
                         capture_output=True, text=True)
    m = PAIRED.search(out.stdout + out.stderr)
    return (float(m.group(1)), float(m.group(2))) if m else None


def pooled(first: Path, second: Path) -> Path:
    tmp = Path(tempfile.mkstemp(suffix=".jsonl")[1])
    tmp.write_text(first.read_text() + second.read_text())
    return tmp


def line(label: str, res) -> str:
    if res is None:
        return f"    {label:<28} MISSING"
    d, ci = res
    return f"    {label:<28} {d:+.1f} ± {ci:.1f} points"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default=str(ROOT / "runs" / "bench"))
    a = ap.parse_args()
    bench = Path(a.bench)

    def f(name: str) -> Path:
        return bench / f"kakuna_vs_b_{name}_kall.jsonl"

    print("== repro check (frozen bot, same seeds, pairs 0-9 twice)")
    r1, r2 = f("dec_rep1"), f("dec_rep2")
    if r1.exists() and r2.exists():
        import json
        load = lambda p: {(r["assignment"]["pair"], r["assignment"]["swap"]): r  # noqa: E731
                          for r in map(json.loads, p.read_text().splitlines())}
        x, y = load(r1), load(r2)
        keys = sorted(set(x) & set(y))
        same = sum(x[k]["winner"] == y[k]["winner"] and x[k]["turns"] == y[k]["turns"] for k in keys)
        print(f"    {same} of {len(keys)} games identical")
    else:
        print("    MISSING")

    base_pool = pooled(f("dec_base_s"), f("dec_base_c")) if f("dec_base_s").exists() and f("dec_base_c").exists() else None
    for label, name in [("candidate 1: rollout_switches=all", "all"), ("candidate 2: root_agg=median", "med")]:
        print(f"\n== {label}  (vs frozen)")
        screen = paired(f(f"dec_{name}_s"), f("dec_base_s"))
        confirm = paired(f(f"dec_{name}_c"), f("dec_base_c"))
        print(line("screen 0-199", screen))
        print(line("confirm 200-399", confirm))
        pool = None
        if base_pool is not None and f(f"dec_{name}_s").exists() and f(f"dec_{name}_c").exists():
            cand_pool = pooled(f(f"dec_{name}_s"), f(f"dec_{name}_c"))
            pool = paired(cand_pool, base_pool)
            cand_pool.unlink(missing_ok=True)
        print(line("pooled 0-399", pool))
        if confirm is None or pool is None:
            verdict = "INCOMPLETE (missing runs)"
        else:
            ok = confirm[0] > 0 and pool[0] - pool[1] > 0
            verdict = "ADOPT" if ok else "NOT ADOPTED"
        print(f"    verdict: {verdict}")
    if base_pool is not None:
        base_pool.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
