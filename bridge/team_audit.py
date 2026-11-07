"""Which Metamon teams can our engine build? A coverage audit for the façade.

    python -m bridge.team_audit                       # every team set under ~/metamon_cache/teams*
    python -m bridge.team_audit --sets competitive --formats gen3ou

Teams go through exactly what a client sends: Metamon's team file -> poke_env's packing (/utm)
-> bridge.teams.unpack -> the engine builder. For each team set and format it reports how many
teams build, every species, move, item or ability missing from our engine's data (with the number
of teams it blocks), and any other build error.
"""
from __future__ import annotations

import argparse
import collections
import random
from pathlib import Path

from bridge.engine_battle import _rules_and_dex, build_battle, to_pokemon_set
from bridge.teams import unpack


def packed_from_file(path: Path) -> str:
    from poke_env.teambuilder import ConstantTeambuilder
    return ConstantTeambuilder(path.read_text(encoding="utf-8", errors="replace")).yield_team()


def missing_data(team, dex, gen) -> set:
    rng, out = random.Random(0), set()
    tables = {"species": getattr(dex, "species", None), "move": getattr(dex, "moves", None),
              "item": getattr(dex, "items", None), "ability": getattr(dex, "abilities", None)}
    for s in team:
        p = to_pokemon_set(s, dex, gen, rng)
        wanted = {"species": [p.species], "move": p.moves,
                  "item": [p.item] if p.item else [], "ability": [p.ability] if p.ability else []}
        for kind, keys in wanted.items():
            if tables[kind] is not None:
                out.update((kind, k) for k in keys if k not in tables[kind])
    return out


def audit(roots, formats, sets_filter, limit) -> None:
    total = collections.Counter()
    for fmt in formats:
        _, dex, gen = _rules_and_dex(fmt)
        for root in roots:
            for d in sorted(p for p in root.glob(f"**/{fmt}") if p.is_dir()):
                label = d.parent.relative_to(root.parent).as_posix()
                if sets_filter and not any(f in label for f in sets_filter):
                    continue
                files = sorted(d.rglob(f"*.{fmt}_team"))[: limit or None]
                ok, blockers, other = 0, collections.Counter(), collections.Counter()
                for path in files:
                    try:
                        team = unpack(packed_from_file(path))
                        missing = missing_data(team, dex, gen)
                    except Exception as exc:
                        other[f"unreadable ({type(exc).__name__}: {exc})"[:100]] += 1
                        continue
                    if missing:
                        blockers.update(missing)
                        continue
                    try:
                        build_battle(fmt, (team, team), seed=1)
                        ok += 1
                    except Exception as exc:
                        other[f"{type(exc).__name__}: {exc}"[:100]] += 1
                print(f"{label:34s} {fmt}: {ok:5d}/{len(files)} teams build")
                for (kind, key), n in blockers.most_common():
                    print(f"      missing {kind:8s} {key:22s} blocks {n} teams")
                    total[(fmt, kind, key)] += n
                for msg, n in other.most_common(8):
                    print(f"      {n:5d} x {msg}")
    if total:
        print("\nmissing from our engine, by teams blocked (all sets):")
        for (fmt, kind, key), n in total.most_common():
            print(f"  {fmt} {kind:8s} {key:22s} {n}")


def main(argv=None) -> None:
    home = Path.home() / "metamon_cache"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", default=f"{home / 'teams'},{home / 'teams_valid'}")
    ap.add_argument("--formats", default="gen1ou,gen2ou,gen3ou")
    ap.add_argument("--sets", default="", help="only team sets whose path contains one of these (comma list)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many teams per set (0 = all)")
    args = ap.parse_args(argv)
    roots = [Path(r).expanduser() for r in args.roots.split(",") if Path(r).expanduser().exists()]
    audit(roots, args.formats.split(","), [s for s in args.sets.split(",") if s], args.limit)


if __name__ == "__main__":
    main()