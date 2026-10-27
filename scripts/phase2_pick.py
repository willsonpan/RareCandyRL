"""Pick the V2 configuration with the lowest validation log-loss (V2, not V100k) and make it the V2 checkpoint.

    python scripts/phase2_pick.py --dir runs/phase2 cfg_calib cfg_head_lr1e-5 cfg_all_lr1e-5

Reads ``<dir>/<name>.json`` (the report of battle_bot.v2_train) and copies ``<dir>/<name>.pt`` to ``<dir>/v2_best.pt``.
Writes ``<dir>/selection.json``. Selection uses the validation games only; the test games are reported, not used.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def pick(directory: Path, names: list[str]) -> dict:
    scores = {}
    for name in names:
        rep = json.loads((directory / f"{name}.json").read_text())
        scores[name] = rep["validation"]["v2"]["logloss"]
    best = min(scores, key=scores.get)
    shutil.copyfile(directory / f"{best}.pt", directory / "v2_best.pt")
    chosen = json.loads((directory / f"{best}.json").read_text())
    out = {"chosen": best, "validation_logloss": scores, "chosen_report": chosen}
    (directory / "selection.json").write_text(json.dumps(out, indent=2))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("names", nargs="+")
    a = ap.parse_args(argv)
    out = pick(Path(a.dir), a.names)
    print(json.dumps({"chosen": out["chosen"], "validation_logloss": out["validation_logloss"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
