"""Run metamon.baselines.compete with only the teams today's Showdown accepts.

compete always plays Metamon's paper_replays team set, and a few of those old teams break current rules (e.g. Speed
Pass Clause); a rejected team makes the run wait forever for a battle that never starts. This wrapper checks every
team of the chosen set with Showdown's own validator (the same code the server runs), keeps the valid ones, and runs
compete with them. The valid teams are saved in $METAMON_CACHE_DIR/teams_valid/<set>/<format>/ and reused by later
runs and by the façade's calibration.

    python bridge/compete_ref.py --set paper_replays --battle_format gen3ou --player GymLeader --opponent Grunt --battles 300
"""

from __future__ import annotations

import argparse
import os
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHOWDOWN = Path(__file__).resolve().parents[1] / "vendor" / "metamon" / "server" / "pokemon-showdown"


def _is_valid(text: str, fmt: str) -> bool:
    r = subprocess.run(["node", "pokemon-showdown", "validate-team", fmt], cwd=SHOWDOWN, input=text,
                       capture_output=True, text=True)
    return r.returncode == 0 and not r.stderr.strip()


def valid_team_dir(set_name: str, fmt: str, workers: int = 8) -> tuple[Path, int]:
    """The directory of this set's teams that pass Showdown's validator for ``fmt`` (built once, then reused)."""
    from metamon.env import get_metamon_teams
    get_metamon_teams(fmt, set_name)                         # downloads and extracts the set if needed
    cache = Path(os.environ["METAMON_CACHE_DIR"])
    out = cache / "teams_valid" / set_name / fmt
    marker = out / ".validated"
    if marker.exists():
        return out, int(marker.read_text())
    files = sorted((cache / "teams" / set_name).rglob(f"*.{fmt}_team"))
    if not files:
        sys.exit(f"no {fmt} team files found under {cache / 'teams' / set_name}")
    print(f"validating {len(files)} {set_name} teams for {fmt} with Showdown's validator...", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        ok = list(pool.map(lambda f: _is_valid(f.read_text(errors="replace"), fmt), files))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    kept = 0
    for i, (f, good) in enumerate(zip(files, ok)):
        if good:
            shutil.copy(f, out / f"{i:05d}_{f.name}")
            kept += 1
    marker.write_text(str(kept))
    print(f"{set_name}/{fmt}: {kept} of {len(files)} teams pass today's validator -> {out}", flush=True)
    return out, kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", default="paper_replays", help="Metamon team set (paper_replays, competitive, ...)")
    a, rest = ap.parse_known_args()
    if "--battle_format" not in rest:
        sys.exit("pass --battle_format (and the other compete arguments)")
    fmt = rest[rest.index("--battle_format") + 1]
    team_dir, kept = valid_team_dir(a.set, fmt)
    if kept == 0:
        sys.exit(f"no {a.set} team passes the {fmt} validator")

    import metamon.env as env
    import metamon.env.wrappers as wrappers
    from metamon.env import TeamSet

    def validated_teams(battle_format, *args, **kwargs):
        print(f"using {kept} validated {a.set} teams from {team_dir}", flush=True)   # proves the patch took effect
        return TeamSet(str(team_dir), battle_format)

    env.get_metamon_teams = wrappers.get_metamon_teams = validated_teams
    sys.argv = ["metamon.baselines.compete"] + rest
    runpy.run_module("metamon.baselines.compete", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()