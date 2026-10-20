"""Team sets our engine can play: copies of Metamon's team sets keeping only the teams it builds.

    python -m bridge.rc_teams
    python -m bridge.rc_teams --sets paper_replays --formats gen2ou,gen3ou

    competitive           -> $METAMON_CACHE_DIR/teams/competitive_rc/<format>/     (Kakuna's eval set)
    paper_replays (valid) -> $METAMON_CACHE_DIR/teams/paper_replays_rc/<format>/   (GymLeader vs Grunt)

Metamon loads these by name (evaluate --team_set competitive_rc) and bridge/compete_ref.py takes
--set paper_replays_rc. Calibration runs real Showdown and the façade on the same sets, so both see
the same team mix. <format>_dropped.txt next to each format folder lists every dropped team and why.

Each folder is built in $METAMON_CACHE_DIR/teams/.rc_building/ and swapped in only when complete,
so a run reading the set never sees a half-built folder; a lock file stops two rebuilds at once.
Don't rebuild a set while a calibration run is using it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from bridge.engine_battle import _rules_and_dex, build_battle
from bridge.team_audit import missing_data, packed_from_file
from bridge.teams import unpack

SOURCES = {"competitive": "teams/competitive", "paper_replays": "teams_valid/paper_replays"}


def why_not(path: Path, fmt: str, dex, gen):
    """None if our engine builds this team, else the reason it can't."""
    try:
        team = unpack(packed_from_file(path))
        missing = missing_data(team, dex, gen)
    except Exception as exc:
        return f"unreadable: {type(exc).__name__}: {exc}"
    if missing:
        return "missing " + ", ".join(f"{kind} {key}" for kind, key in sorted(missing))
    try:
        build_battle(fmt, (team, team), seed=1)
    except Exception as exc:
        return f"build error: {type(exc).__name__}: {exc}"
    return None


def build_set(cache: Path, name: str, fmt: str) -> None:
    """Rebuild teams/<name>_rc/<fmt> from the source set, swapping it in only once complete."""
    _, dex, gen = _rules_and_dex(fmt)
    src = cache / SOURCES[name] / fmt
    files = sorted(src.glob(f"*.{fmt}_team"))
    if not files:
        print(f"{name}/{fmt}: no team files in {src} (use this set once on real Showdown first)")
        return
    out = cache / "teams" / f"{name}_rc" / fmt
    # staging lives outside teams/<name>_rc: TeamSet and compete_ref search that folder recursively
    tmp = cache / "teams" / ".rc_building" / f"{name}_rc" / fmt
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    dropped = {}
    for f in files:
        reason = why_not(f, fmt, dex, gen)
        if reason is None:
            shutil.copy(f, tmp / f.name)
        else:
            dropped[f.name] = reason
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)                                  # same filesystem: one quick rename
    (out.parent / f"{fmt}_dropped.txt").write_text(
        "".join(f"{n}\t{r}\n" for n, r in sorted(dropped.items())), encoding="utf-8")
    print(f"{name}_rc/{fmt}: kept {len(files) - len(dropped)} of {len(files)} teams -> {out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", default="gen1ou,gen2ou,gen3ou")
    ap.add_argument("--sets", default=",".join(SOURCES))
    args = ap.parse_args(argv)
    cache = Path(os.environ.get("METAMON_CACHE_DIR", Path.home() / "metamon_cache"))
    unknown = [s for s in args.sets.split(",") if s not in SOURCES]
    if unknown:
        sys.exit(f"unknown set(s) {unknown}; choose from {list(SOURCES)}")

    lock = cache / "teams" / ".rc_teams.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"another rc_teams run holds {lock}; if none is running (check: pgrep -af rc_teams), delete it")
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        for name in args.sets.split(","):
            for fmt in args.formats.split(","):
                build_set(cache, name, fmt)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()