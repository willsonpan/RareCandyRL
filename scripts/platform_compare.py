"""Like-for-like check: the same matchups (same teams, same battle count) on the real Showdown server and on the façade.

    python scripts/platform_compare.py runs/realserver runs/facade

Reads the frozen_vs_<opponent>.json files that realserver_matchups.sh writes, and tests each matchup's won / lost / tied
counts with the 2x3 chi-square from bridge/calib_compare.py (p > 0.01 means no detectable platform difference).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge.calib_compare import chi2  # noqa: E402


def counts(path: Path) -> tuple[int, int, int]:
    r = json.loads(path.read_text().strip().splitlines()[-1])
    n, w, l = r["battles"], r["won"], r["lost"]
    return w, l, n - w - l


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    real, facade = Path(argv[0]), Path(argv[1])
    for name in ("frozen_vs_greedy", "frozen_vs_kakuna"):
        try:
            a, b = counts(real / f"{name}.json"), counts(facade / f"{name}.json")
        except (OSError, ValueError, KeyError) as e:
            print(f"{name}: missing or unreadable result ({e})")
            continue
        x, p = chi2(a, b)
        verdict = "no detectable platform difference" if p > 0.01 else "PLATFORMS DIFFER"
        print(f"{name}: real W/L/T {a[0]}/{a[1]}/{a[2]}  facade W/L/T {b[0]}/{b[1]}/{b[2]}  "
              f"chi2 {x:.2f}, p {p:.3f}: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
