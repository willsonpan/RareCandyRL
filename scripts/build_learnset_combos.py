"""Build data/gen<N>/illegal_move_combos.json: move combinations Showdown's validator rejects for learnset reasons.

The candidates are exactly the moves the random-team generator can draw for each species (usage moves inside the
engine's learnset pool). Showdown decides which combinations are illegal (egg-move chains, event-only moves), with
scripts/showdown_learnset_combos.js. engine/team.py uses the file when RARECANDY_SHOWDOWN_LEARNSETS=1.

    python scripts/build_learnset_combos.py                       # gens 2 and 3, the pinned Showdown checkout
    python scripts/build_learnset_combos.py --gens 3 --species tyranitar salamence --show-messages
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import Dex  # noqa: E402

SHOWDOWN = ROOT / "tests" / "showdown_differential" / "pokemon-showdown"
NODE_SCRIPT = ROOT / "scripts" / "showdown_learnset_combos.js"


def candidates(gen: int, only: list[str] | None) -> dict:
    """Every species the generators can draw, with its whole learnset pool (heuristic sets draw from the pool, not only
    from usage moves). Sketch users (Smeargle) may carry almost any move, so they are checked move by move over the dex."""
    dex = Dex.load(gen)
    species = {}
    for sid, sp in sorted(dex.species.items()):
        if only and sid not in only:
            continue
        if not sp.usage:
            continue
        # an ability this generation actually has (Showdown stops at an invalid ability and hides the move checks)
        usage_abilities = sorted((sp.usage.get("abilities") or {}).items(), key=lambda kv: -kv[1])
        ability = next((a for a, _ in usage_abilities if a in sp.abilities), sp.abilities[0] if sp.abilities else "")
        if sp.can_sketch:
            species[sid] = {"moves": sorted(dex.moves), "ability": ability, "sketch": True}
        else:
            species[sid] = {"moves": sorted(m for m in sp.learnset_pool if m in dex.moves), "ability": ability}
    return {"format": f"gen{gen}ou", "species": species}


def showdown_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(SHOWDOWN), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gens", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--species", nargs="*", help="only these species (a check; nothing is written)")
    ap.add_argument("--showdown", default=str(SHOWDOWN))
    ap.add_argument("--show-messages", action="store_true", help="print every validator message (to stderr)")
    a = ap.parse_args(argv)
    for gen in a.gens:
        cand = candidates(gen, a.species)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(cand, f)
        cmd = ["node", str(NODE_SCRIPT), a.showdown, f.name] + (["--show-messages"] if a.show_messages else [])
        combos = json.loads(subprocess.run(cmd, capture_output=False, stdout=subprocess.PIPE, text=True,
                                           check=True).stdout)
        n = sum(len(v) for v in combos.values())
        print(f"gen {gen}: {len(cand['species'])} species checked, {len(combos)} with illegal combinations, {n} combinations")
        if a.species:
            print(json.dumps(combos, indent=1))
            continue
        out = ROOT / "data" / f"gen{gen}" / "illegal_move_combos.json"
        out.write_text(json.dumps({"source": f"Pokemon Showdown team validator, {cand['format']}, commit {showdown_commit()}",
                                   "combos": combos}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
