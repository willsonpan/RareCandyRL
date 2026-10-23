"""Build the "modern move numbers" patch (rule ``move_numbers=modern``, R2 of the rule expansion).

    python scripts/build_move_patch.py                   # writes data/raw/move_patch_modern.json

For every move of the gen 1-3 pools (data/gen{1,2,3}/move) the current base power and accuracy come from Showdown's
current move data (data/raw/moves_current.json, matched by move id). A move enters the patch when its current base
power and/or accuracy differs from the stored value of at least one pool generation; only the differing field is
stored, as ``{"basePower": N}`` and/or ``{"accuracy": N | true}`` (``true`` = never misses).

Not patched (they have their own rules):
* Hidden Power (and its typed variants): ``hidden_power_power`` (R5);
* Knock Off: ``knock_off_rule`` (R6).
A current base power of 0 (Beat Up, Counter, Seismic Toss ...: power computed by the move itself) is never patched in;
only the accuracy of such a move can be.

The engine reads the table in ``engine.dex.move_patch``; the Dex is loaded and cached once, the patch is applied to a
move when it is used (``ActiveMove``) and by Greedy / the observation (``engine.dex.move_numbers``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SKIP_IDS = {"knockoff"}          # own rule (knock_off_rule); Hidden Power variants are skipped by id prefix
GENS = (1, 2, 3)


def load_pool_moves(data_dir: Path) -> dict[int, dict[str, dict]]:
    out: dict[int, dict[str, dict]] = {}
    for g in GENS:
        out[g] = {}
        for f in sorted((data_dir / f"gen{g}" / "move").glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            out[g][d["id"]] = d
    return out


def build(data_dir: Path) -> tuple[dict[str, dict], dict[int, int]]:
    current = json.loads((data_dir / "raw" / "moves_current.json").read_text(encoding="utf-8"))
    pools = load_pool_moves(data_dir)
    patch: dict[str, dict] = {}
    per_gen = {g: 0 for g in GENS}
    for g in GENS:
        for mid, d in pools[g].items():
            if mid in SKIP_IDS or mid.startswith("hiddenpower") or d.get("placeholderFor") == "Hidden Power":
                continue
            cur = current.get(mid)
            if cur is None:
                continue
            entry = patch.setdefault(mid, {})
            changed = False
            cur_bp = int(cur.get("basePower") or 0)
            # a current power of 0 on a move that has one stored (Beat Up, Counter, Seismic Toss ...) means "computed by the
            # move itself": the engine's own hook or fixed-damage logic stays, so those are not patched
            if cur_bp > 0 and cur_bp != int(d.get("basePower") or 0):
                entry["basePower"] = cur_bp
                changed = True
            cur_acc = cur.get("accuracy", True)
            if cur_acc != d.get("accuracy", True):
                entry["accuracy"] = cur_acc
                changed = True
            per_gen[g] += changed
    patch = {k: v for k, v in sorted(patch.items()) if v}
    return patch, per_gen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None, help="default: <data-dir>/raw/move_patch_modern.json")
    ap.add_argument("--list", action="store_true", help="print every patched move")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    out = Path(args.out) if args.out else data_dir / "raw" / "move_patch_modern.json"
    patch, per_gen = build(data_dir)
    pools = load_pool_moves(data_dir)
    for g in GENS:
        print(f"gen {g} pool: {per_gen[g]} of {len(pools[g])} moves differ from the current base power / accuracy")
    n_bp = sum("basePower" in v for v in patch.values())
    n_acc = sum("accuracy" in v for v in patch.values())
    print(f"patch: {len(patch)} distinct moves ({n_bp} base power, {n_acc} accuracy) -> {out}")
    if args.list:
        for mid, v in patch.items():
            print(f"  {mid}: {v}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(patch, sort_keys=True, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
