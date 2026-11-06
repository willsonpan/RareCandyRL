"""Phase 4 tables (the research summary in README.md): every comparison of the final evaluation, from the result files.

    python scripts/phase4_report.py --bench runs/bench --phase4 runs/phase4
    bash scripts/phase4_final.sh report

Kakuna comparisons are paired (scripts/paired_compare.py: pair by pair, 95% interval). Held-out runs have no
comparator, so they print the bot's own score with a 95% interval over pairs. Engine runs print battle_bot.h2h's
own pair summary. A missing file is printed as MISSING, not as an error, so the report runs while jobs are still going.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_compare import load  # noqa: E402  (scripts/paired_compare.py: results keyed by (k, pair, swap))

# (title, new run name, new k, base run name, base k): the new arm is compared with the base arm on the same pairs
PAIRED = [
    ("Mirrored, fixed rules (k0): final vs original", "fin_fixed_final", "0", "fin_fixed_orig", "0"),
    ("Mirrored, v1 random rules: final vs original", "fin_v1_final", "all", "fin_v1_orig", "all"),
    ("Mirrored, v2 random rules: final vs original", "fin_v2_final", "all", "fin_v2_orig", "all"),
    ("Own teams, fixed rules: full system vs random-team control", "fin_own_fixed_full", "0", "fin_own_fixed_ctl", "0"),
    ("Own teams, v1 random rules: full system vs random-team control", "fin_own_v1_full", "all", "fin_own_v1_ctl", "all"),
]
# held-out Metamon agents, own teams: the bot's own score (no comparator)
HELD_OUT = [
    ("MediumIL, own teams, fixed rules", "MediumIL", "fin_ho_mediumil_fixed", "0"),
    ("MediumIL, own teams, v1 random rules", "MediumIL", "fin_ho_mediumil_v1", "all"),
    ("Alakazam, own teams, fixed rules", "Alakazam", "fin_ho_alakazam_fixed", "0"),
    ("Alakazam, own teams, v1 random rules", "Alakazam", "fin_ho_alakazam_v1", "all"),
]
ENGINE_BOTS = ("greedy", "maxdamage")
ENGINE_RULES = ("fixed", "v1", "v2")


def kakuna_path(bench: Path, name: str, k: str, agent: str = "Kakuna") -> Path:
    """kakuna_shards names its files <agent>_vs_b_<name>_k<k>.jsonl (agent lower-cased: kakuna, mediumil, alakazam)."""
    tag = "k0" if k == "0" else "kall"
    return bench / f"{agent.lower()}_vs_b_{name}_{tag}.jsonl"


def solo(path: Path) -> tuple[float, float, int]:
    """The bot's mean score over pairs, with a 95% interval (pairs are the unit: the two games of a pair stay together)."""
    per_pair: dict[tuple[str, int], list[float]] = {}
    for (k, pair, _swap), score in load(str(path)).items():
        per_pair.setdefault((k, pair), []).append(score)
    x = [sum(v) / len(v) for v in per_pair.values()]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(x) / n
    if n < 2:
        return m, 0.0, n
    sd = math.sqrt(sum((u - m) ** 2 for u in x) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n), n


def paired(new: Path, base: Path) -> str:
    if not new.exists() or not base.exists():
        return f"MISSING ({'new' if not new.exists() else 'base'} file)"
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "paired_compare.py"), str(new), str(base)],
                         capture_output=True, text=True)
    lines = [ln for ln in (out.stdout + out.stderr).splitlines() if ln.strip()]
    return lines[-1] if lines else "no output from paired_compare"


def engine_line(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    s = json.loads(path.read_text(encoding="utf-8"))["summary"]
    return (f"{100 * s['score']:.1f}% ± {100 * s['ci']:.1f} over {s['pairs']} pairs "
            f"(seat 0 {100 * s['a_seat0']:.1f}%, seat 1 {100 * s['a_seat1']:.1f}%, unfinished {s['unfinished']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default=str(ROOT / "runs" / "bench"))
    ap.add_argument("--phase4", default=str(ROOT / "runs" / "phase4"))
    a = ap.parse_args()
    bench, phase4 = Path(a.bench), Path(a.phase4)

    print("== Kakuna, mirrored and own teams (paired; interval is 95%)")
    for title, new, nk, base, bk in PAIRED:
        print(f"{title}\n    {paired(kakuna_path(bench, new, nk), kakuna_path(bench, base, bk))}")

    print("\n== Held-out Metamon agents, own teams (the bot's score; 200 pairs)")
    for title, agent, name, k in HELD_OUT:
        p = kakuna_path(bench, name, k, agent)
        if not p.exists():
            print(f"{title}\n    MISSING")
            continue
        m, ci, n = solo(p)
        print(f"{title}\n    {100 * m:.1f}% ± {100 * ci:.1f} over {n} pairs")

    print("\n== Engine stand-in (battle_bot.h2h, 200 pairs; the bot's pair score)")
    for bot in ENGINE_BOTS:
        for rules in ENGINE_RULES:
            print(f"vs {bot}, {rules} rules")
            for arm, label in (("orig", "original bot"), ("final", "final bot")):
                print(f"    {label:<14} {engine_line(phase4 / f'engine_{arm}_{bot}_{rules}.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
