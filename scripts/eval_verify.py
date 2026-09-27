"""Grade the process verifier (V) against engine-known labels.

The verifier only reads ``observe()``. This script peeks at the real Battle
afterwards to build true/false type, speed and legality claims.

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


def run(n: int, seed: int, sample_every: int = 3) -> dict:
    t0 = time.time()
    bundle = collect(n, seed, sample_every=sample_every)
    out = score_verify(bundle["steps"])
    out["games"] = bundle["games"]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--games", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    print(f"random rules / game  |  {args.games} games, seed {args.seed}\n")
    out = run(args.games, args.seed, max(1, args.every))
    print(f"accuracy {100 * out['accuracy']:.1f}%  ({out['correct']}/{out['correct'] + out['wrong']})"
          f"  hidden-unknown {100 * out['hiddenUnknown']:.1f}%"
          f"  unknown-when-clear {100 * out['unknownWhenClear']:.1f}%"
          f"  score {out['score']:.3f}")
    print(f"{out['games']} games in {out['seconds']}s")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
