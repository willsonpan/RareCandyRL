"""RL adoption gate: does a candidate value network beat the current one in games?

    python -m battle_bot.gate --candidate checkpoints/vq_cand.pt --current checkpoints/vq100k.pt --out runs/4_rl/r1

The candidate plays the four evaluation blocks the current network already played (``sharp`` against Greedy: random
rules and [Gen 3] OU, 800 games each at seeds 7,600,000 and 7,600,400; search_eval.py). Each rule set is compared game
by game with the current network's runs (paired.py), and the two networks also meet in a mirrored head-to-head (h2h.py).

Adopt when at least one of the three comparisons (random rules, OU, head-to-head) is clearly better and none is
clearly worse ("clearly": the 95% interval excludes no difference). QBench is not consulted: it overstates gains from
the leaf scorer about 3x (README, "Battle bot").

Every run is saved under --out and skipped when it exists, so an interrupted gate resumes. The verdict, with every
number, goes to <out>/gate.json; after an adoption, the candidate's files are the baseline of the next round's gate.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

PAIRED_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)%\s*\+-\s*(\d+(?:\.\d+)?)%\s*over\s*(\d+)\s*paired games")
BLOCKS = (("rr", 7_600_000, "b1"), ("rr", 7_600_400, "b2"), ("ou", 7_600_000, "b1"), ("ou", 7_600_400, "b2"))
RULE_NAMES = {"rr": "random rules", "ou": "[Gen 3] OU"}


def parse_paired(text: str) -> dict:
    """{'delta', 'ci', 'games'} (points) from paired.py's output line."""
    m = PAIRED_RE.search(text)
    if not m:
        raise ValueError(f"cannot read paired.py's output: {text.strip()[:200]!r}")
    return {"delta": float(m.group(1)), "ci": float(m.group(2)), "games": int(m.group(3))}


def decide(results: list[dict]) -> tuple[str, str]:
    """('adopt' | 'reject', reason) from comparisons {'name', 'delta', 'ci'} in points, candidate minus current."""
    better = [r for r in results if r["delta"] - r["ci"] > 0]
    worse = [r for r in results if r["delta"] + r["ci"] < 0]
    if worse:
        return "reject", "clearly worse in " + ", ".join(r.get("name", "?") for r in worse)
    if better:
        return "adopt", "clearly better in " + ", ".join(r.get("name", "?") for r in better) + ", worse in none"
    return "reject", "no comparison is clearly better"


def run_block(rules: str, seed: int, path: Path, a: argparse.Namespace) -> None:
    """The candidate's games against Greedy for one block (skipped when its file exists)."""
    if path.exists():
        print(f"{path} exists: skipped", flush=True)
        return
    cmd = [sys.executable, "-m", "battle_bot.search_eval", "--search-preset", a.preset, "--vq", a.candidate,
           "--games", str(a.games), "--workers", str(a.workers), "--seed", str(seed), "--json", str(path)]
    if rules == "rr":
        cmd += ["--random-rules-share", "1.0"]
    print(("would run: " if a.dry_run else "running: ") + " ".join(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, check=True)


def paired(candidate: list[Path], current: list[str], a: argparse.Namespace) -> dict:
    """paired.py on the candidate's blocks vs the current network's, in the same block order."""
    cmd = [sys.executable, "-m", "battle_bot.paired", ",".join(str(p) for p in candidate), ",".join(current),
           "--a-name", "candidate", "--b-name", "current"]
    if a.dry_run:
        print("would run: " + " ".join(cmd), flush=True)
        return {"delta": 0.0, "ci": 0.0, "games": 0}
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    print(out.strip(), flush=True)
    return {**parse_paired(out), "line": out.strip()}


def head_to_head(path: Path, a: argparse.Namespace) -> dict:
    """Mirrored head-to-head, candidate vs current, random rules (read from ``path`` when it exists)."""
    from . import h2h
    cand, cur = f"search:{a.preset}:{a.candidate}", f"search:{a.preset}:{a.current}"
    if path.exists():
        pairs = json.loads(path.read_text())["pairs"]
        print(f"{path} exists: read", flush=True)
    else:
        h2h.check_bot(cand)
        h2h.check_bot(cur)
        if a.dry_run:
            print(f"would play {a.pairs} mirrored pairs: {cand} vs {cur}, seeds from {a.h2h_seed}", flush=True)
            return {"delta": 0.0, "ci": 0.0, "pairs": 0}
        pairs = h2h.run(cand, cur, a.pairs, "gen3_ou", 1.0, a.h2h_seed, a.workers)
        path.write_text(json.dumps({"a": cand, "b": cur, "preset": "gen3_ou", "random_rules_share": 1.0,
                                    "seed": a.h2h_seed, "summary": h2h.summarize(pairs), "pairs": pairs}, indent=1))
    s = h2h.summarize(pairs)
    print(h2h.describe(cand, cur, s), flush=True)
    return {"delta": 100.0 * (s["score"] - 0.5), "ci": 100.0 * s["ci"], "pairs": s["pairs"], "score": s["score"]}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="RL adoption gate (games decide)")
    p.add_argument("--candidate", required=True, help="the new value network")
    p.add_argument("--current", default="checkpoints/vq100k.pt", help="the adopted value network")
    p.add_argument("--current-rr", default="runs/3_value/games/rr_v100_b1.json,runs/3_value/games/rr_v100_b2.json",
                   help="the current network's random-rules runs, blocks 1 and 2")
    p.add_argument("--current-ou", default="runs/3_value/games/ou_v100_b1.json,runs/3_value/games/ou_v100_b2.json",
                   help="the current network's OU runs, blocks 1 and 2")
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default="sharp")
    p.add_argument("--games", type=int, default=800, help="games per block (must match the current network's runs)")
    p.add_argument("--pairs", type=int, default=400)
    p.add_argument("--h2h-seed", type=int, default=7_694_000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--skip-h2h", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="check the inputs and print what would run")
    a = p.parse_args(argv)
    for path in [a.candidate, a.current, *a.current_rr.split(","), *a.current_ou.split(",")]:
        if not Path(path).exists():
            raise SystemExit(f"{path} not found")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files: dict[str, list[Path]] = {}
    for rules, seed, block in BLOCKS:
        path = out / f"{rules}_{block}.json"
        run_block(rules, seed, path, a)
        files.setdefault(rules, []).append(path)
    results = []
    for rules, current in (("rr", a.current_rr), ("ou", a.current_ou)):
        print(f"--- {RULE_NAMES[rules]} against Greedy, paired with the current network", flush=True)
        results.append({"name": RULE_NAMES[rules], **paired(files[rules], current.split(","), a)})
    if not a.skip_h2h:
        print("--- head-to-head against the current network", flush=True)
        results.append({"name": "head-to-head", **head_to_head(out / "h2h.json", a)})
    verdict, reason = decide(results)
    print(f"\nverdict: {verdict.upper()} ({reason}); {(time.time() - t0) / 60:.0f} min", flush=True)
    for r in results:
        print(f"  {r['name']:<14} {r['delta']:+.1f} +- {r['ci']:.1f} points", flush=True)
    if not a.dry_run:
        (out / "gate.json").write_text(json.dumps({"candidate": a.candidate, "current": a.current, "verdict": verdict,
                                                   "reason": reason, "results": results,
                                                   "files": {k: [str(p) for p in v] for k, v in files.items()}},
                                                  indent=2))
    if verdict == "adopt":
        print(f"next round's gate: --current {a.candidate} --current-rr {','.join(map(str, files['rr']))} "
              f"--current-ou {','.join(map(str, files['ou']))}", flush=True)


if __name__ == "__main__":
    main()