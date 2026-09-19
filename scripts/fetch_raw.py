"""Download the raw upstream sources into data/raw/.

Sources
-------
* poke-env static data (JSON exports of Pokemon Showdown's ``Dex.forGen(3)``):
  species, moves, type chart, learnsets, natures.
* Pokemon Showdown source data (TypeScript): items, abilities, descriptive text,
  the gen 3 mod (rule/mechanic overrides), and the format definitions.
* Smogon usage statistics ("chaos" JSON) for gen3ou at the 1500 and 1760
  rating cutoffs for a given month.

Nothing here is executed; the .ts files are parsed as data by
``scripts/tsparse.py``.

Usage:
    python scripts/fetch_raw.py [--month 2026-08] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Upstream repos are pinned to the commits the committed data was built from, so
# `fetch_raw.py` + `build_data.py` reproduce data/ byte-for-byte.  Pass
# --ref master to both to pull the latest upstream instead.
POKE_ENV_REF = "e3cb976d093008a0b5b8fffbc8db56c2b02ae6c2"   # hsahovic/poke-env, 2026-09
SHOWDOWN_REF = "2ddfa0476f8207e12e204b1c69f7c7683b17633c"   # smogon/pokemon-showdown, 2026-09-17

POKE_ENV = "https://raw.githubusercontent.com/hsahovic/poke-env/{ref}/src/poke_env/data/static"
SHOWDOWN = "https://raw.githubusercontent.com/smogon/pokemon-showdown/{ref}"
SMOGON = "https://www.smogon.com/stats"

# local relative path -> (url, required)
SOURCES: dict[str, tuple[str, bool]] = {
    # poke-env per-generation exports of Showdown's Dex
    **{f"poke_env/gen{g}{kind}.json": (f"{POKE_ENV}/{folder}/gen{g}{kind}.json", True)
       for g in (1, 2, 3) for kind, folder in (("moves", "moves"), ("pokedex", "pokedex"), ("typechart", "typechart"))},
    "poke_env/learnset.json": (f"{POKE_ENV}/learnset.json", True),
    "poke_env/natures.json": (f"{POKE_ENV}/natures.json", True),
    # Showdown gen 1 / gen 2 mods (mechanics reference, tiers, items)
    **{f"showdown/data/mods/gen{g}/{f}.ts": (f"{SHOWDOWN}/data/mods/gen{g}/{f}.ts", False)
       for g in (1, 2) for f in ("formats-data", "moves", "items", "conditions", "scripts", "rulesets", "pokedex", "typechart", "learnsets")},
    # Showdown base data
    "showdown/data/items.ts": (f"{SHOWDOWN}/data/items.ts", True),
    "showdown/data/abilities.ts": (f"{SHOWDOWN}/data/abilities.ts", True),
    "showdown/data/text/items.ts": (f"{SHOWDOWN}/data/text/items.ts", True),
    "showdown/data/text/abilities.ts": (f"{SHOWDOWN}/data/text/abilities.ts", True),
    "showdown/data/text/moves.ts": (f"{SHOWDOWN}/data/text/moves.ts", True),
    "showdown/config/formats.ts": (f"{SHOWDOWN}/config/formats.ts", True),
    # Showdown gen 3 mod (mechanics reference for the engine)
    "showdown/data/mods/gen3/formats-data.ts": (f"{SHOWDOWN}/data/mods/gen3/formats-data.ts", True),
    "showdown/data/mods/gen3/moves.ts": (f"{SHOWDOWN}/data/mods/gen3/moves.ts", True),
    "showdown/data/mods/gen3/items.ts": (f"{SHOWDOWN}/data/mods/gen3/items.ts", True),
    "showdown/data/mods/gen3/abilities.ts": (f"{SHOWDOWN}/data/mods/gen3/abilities.ts", True),
    "showdown/data/mods/gen3/conditions.ts": (f"{SHOWDOWN}/data/mods/gen3/conditions.ts", True),
    "showdown/data/mods/gen3/scripts.ts": (f"{SHOWDOWN}/data/mods/gen3/scripts.ts", True),
    "showdown/data/mods/gen3/rulesets.ts": (f"{SHOWDOWN}/data/mods/gen3/rulesets.ts", True),
}

# Later-gen mods sit between the base data and the gen 3 mod in Showdown's
# inheritance chain (gen3 -> gen4 -> ... -> gen8 -> base).  Only items and
# abilities need them here; moves/species already come pre-modded from poke-env.
for g in range(4, 9):
    for kind in ("items", "abilities"):
        SOURCES[f"showdown/data/mods/gen{g}/{kind}.ts"] = (f"{SHOWDOWN}/data/mods/gen{g}/{kind}.ts", False)


def usage_sources(month: str) -> dict[str, tuple[str, bool]]:
    out = {}
    for fmt in ("gen1ou", "gen2ou", "gen3ou"):
        for cutoff in (1500, 1630, 1760):
            out[f"usage/{fmt}-{cutoff}-{month}.json"] = (f"{SMOGON}/{month}/chaos/{fmt}-{cutoff}.json", fmt == "gen3ou" and cutoff != 1630)
    return out


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "pokemon_battle-data-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2026-08", help="Smogon stats month, YYYY-MM")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--poke-env-ref", default=POKE_ENV_REF, help="git ref for hsahovic/poke-env")
    ap.add_argument("--showdown-ref", default=SHOWDOWN_REF, help="git ref for smogon/pokemon-showdown")
    args = ap.parse_args()

    sources = {
        rel: (url.replace(POKE_ENV, POKE_ENV.format(ref=args.poke_env_ref))
                 .replace(SHOWDOWN, SHOWDOWN.format(ref=args.showdown_ref)), required)
        for rel, (url, required) in SOURCES.items()
    }
    sources.update(usage_sources(args.month))

    manifest_path = RAW / "MANIFEST.json"
    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    failures = []
    for rel, (url, required) in sources.items():
        dest = RAW / rel
        if dest.exists() and not args.force:
            print(f"skip   {rel}")
            continue
        try:
            data = fetch(url)
        except urllib.error.HTTPError as e:
            msg = f"{e.code} {url}"
            if required:
                failures.append(msg)
                print(f"FAIL   {rel}  ({msg})")
            else:
                print(f"absent {rel}  ({e.code})")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        manifest[rel] = {
            "url": url,
            "ref": args.showdown_ref if "/pokemon-showdown/" in url else args.poke_env_ref if "/poke-env/" in url else None,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "fetchedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(f"ok     {rel}  ({len(data):,} bytes)")

    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if failures:
        print("\nRequired downloads failed:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
