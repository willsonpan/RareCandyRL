"""Grade the process verifier (V) against engine-known labels.

The verifier only reads ``observe()``. This script peeks at the real Battle
afterwards to build independent labels for type, effective speed, damage, KO and
legality claims. Damage/KO labels use seeded Monte Carlo rollouts.

    python scripts/eval_verify.py -n 200 --random-rules
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_joint import collect, score_verify  # noqa: E402


def run(n: int, seed: int, sample_every: int = 3, label_samples: int = 32) -> dict:
    t0 = time.time()
    bundle = collect(n, seed, sample_every=sample_every, label_samples=label_samples)
    out = score_verify(bundle["steps"])
    out["games"] = bundle["games"]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--games", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--label-samples", type=int, default=32,
                    help="seeded engine rollouts per move for approximate damage/KO labels")
    ap.add_argument("--random-rules", action="store_true", help="compatibility flag; rules are always sampled")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.label_samples < 1 or args.games < 1:
        ap.error("games and label samples must be positive")
    print(f"random rules / game  |  {args.games} games, seed {args.seed}\n")
    out = run(args.games, args.seed, max(1, args.every), args.label_samples)
    print(f"accuracy {100 * out['accuracy']:.1f}%  ({out['correct']}/{out['correct'] + out['wrong']})"
          f"  hidden-unknown {100 * out['hiddenUnknown']:.1f}%"
          f"  unknown-when-clear {100 * out['unknownWhenClear']:.1f}%"
          f"  score {out['score']:.3f}")
    print(f"{out['games']} games in {out['seconds']}s")
    for kind, row in out["byKind"].items():
        print(f"  {kind:6s} accuracy {100 * row['accuracy']:.1f}%  coverage {100 * row['coverage']:.1f}%"
              f"  unknown {100 * row['unknownRate']:.1f}%  ({row['samples']} claims;"
              f" {row['ambiguousLabels']} ambiguous engine labels skipped)")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
