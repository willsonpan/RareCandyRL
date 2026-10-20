"""Step 3 calibration: compete results on real Showdown vs the façade, format by format.

    python -m bridge.calib_compare ~/calibration_rc_ref.log ~/calibration_rc_facade.log --games 5000

--games is the number of games behind each line: compete's --battles N plays 5N.
A format passes if the 2x3 chi-square test of wins/losses/ties gives p > 0.01.
"""
from __future__ import annotations

import argparse
import math
import re

LINE = re.compile(r"(\w+) vs (\w+) on (gen\d+\w+) .*?Wins\s+([\d.]+)% / Loses\s+([\d.]+)% / Ties\s+([\d.]+)%")


def read(path: str, games: int) -> dict:
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LINE.search(line)
        if m:
            out[m.group(3)] = tuple(round(float(x) / 100 * games) for x in m.groups()[3:])
    return out


def chi2(a, b) -> tuple[float, float]:
    cols = [a[i] + b[i] for i in range(3)]
    n = sum(cols)
    x = sum((r[i] - sum(r) * cols[i] / n) ** 2 / (sum(r) * cols[i] / n)
            for r in (a, b) for i in range(3) if cols[i])
    df = sum(1 for c in cols if c) - 1
    p = math.exp(-x / 2) if df == 2 else (math.erfc(math.sqrt(x / 2)) if df == 1 else 1.0)
    return x, p


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("facade")
    ap.add_argument("--games", type=int, default=5000)
    args = ap.parse_args(argv)
    ref, fac = read(args.reference, args.games), read(args.facade, args.games)
    print(f"{'format':8s} {'Showdown W/L/T %':>20s} {'façade W/L/T %':>20s} {'Δ win (95% CI)':>18s} {'chi2':>6s} {'p':>7s}")
    for fmt in sorted(set(ref) & set(fac)):
        a, b = ref[fmt], fac[fmt]
        pa, pb = a[0] / sum(a), b[0] / sum(b)
        se = math.sqrt(pa * (1 - pa) / sum(a) + pb * (1 - pb) / sum(b))
        x, p = chi2(a, b)
        pct = lambda r: "/".join(f"{100 * v / sum(r):.1f}" for v in r)
        print(f"{fmt:8s} {pct(a):>20s} {pct(b):>20s} {100 * (pb - pa):+6.1f} ± {196 * se:4.1f}   "
              f"{x:6.2f} {p:7.3f}  {'pass' if p > 0.01 else 'FAIL'}")
    for fmt in sorted(set(ref) ^ set(fac)):
        print(f"{fmt}: only in {'the reference' if fmt in ref else 'the façade log'}")


if __name__ == "__main__":
    main()