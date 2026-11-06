"""Human replay pipeline, stage 1 (idea 1): index, fetch and parse Pokemon Showdown replays of one format.

Stage 1 turns public replays into per-decision action records: for every turn, each side's choice (a move, a voluntary
switch, a forced switch after a faint, or the lead) with the active Pokemon on both sides. It does not yet build the
engine state a prior or value network needs (that needs a decision on hidden information; see README section 5/idea 1).

    python -m battle_bot.replays index --format gen3ou --pages 40 --min-rating 1500 --out data/replays/gen3ou/index.json
    python -m battle_bot.replays fetch --index data/replays/gen3ou/index.json --out data/replays/gen3ou/logs
    python -m battle_bot.replays parse --logs data/replays/gen3ou/logs --out data/replays/gen3ou/decisions.jsonl.gz
    python -m battle_bot.replays stats --decisions data/replays/gen3ou/decisions.jsonl.gz

The API (replay.pokemonshowdown.com): ``search.json?format=<formatid>&page=N`` lists replays (51 a page, with ratings);
``<id>.json`` returns the protocol log. Requests are paced and retried; fetching is resumable (existing files are kept).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

BASE = "https://replay.pokemonshowdown.com"
USER_AGENT = "RareCandyRL-research/1.0 (replay pipeline; contact: repository owner)"
PACE_SECONDS = 0.4          # between requests, so the replay site is not hammered
RETRIES = 4

_FORMAT_NAME = re.compile(r"^\[Gen (\d)\]")


def _get(url: str, timeout: float = 30.0) -> bytes:
    """GET with a user agent, pacing and retries (HTTP errors other than 429 / 5xx are not retried)."""
    last: Exception | None = None
    for attempt in range(RETRIES):
        time.sleep(PACE_SECONDS)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}: {last}")


# ----------------------------------------------------------------------------- index

def index_format(formatid: str, pages: int, min_rating: int = 0, start_page: int = 1) -> list[dict]:
    """The replays of one format (``gen3ou``), newest first, with rating >= ``min_rating``. Rated games only."""
    out: list[dict] = []
    seen: set[str] = set()
    for page in range(start_page, start_page + pages):
        rows = json.loads(_get(f"{BASE}/search.json?format={formatid}&page={page}"))
        if not rows:
            break
        for row in rows:
            rid = row.get("id")
            if not rid or rid in seen or row.get("private"):
                continue
            seen.add(rid)
            rating = row.get("rating")
            if rating is None or rating < min_rating:
                continue
            out.append({"id": rid, "format": row.get("format"), "players": row.get("players"),
                        "rating": rating, "uploadtime": row.get("uploadtime")})
    return out


# ----------------------------------------------------------------------------- fetch

def fetch_logs(index: list[dict], out_dir: Path, limit: int | None = None) -> dict:
    """Download ``<id>.json`` for each index entry into ``out_dir/<id>.json`` (kept if present). Returns counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"fetched": 0, "kept": 0, "failed": 0}
    todo = index[:limit] if limit else index
    for i, row in enumerate(todo, 1):
        path = out_dir / f"{row['id']}.json"
        if path.exists():
            counts["kept"] += 1
            continue
        try:
            data = json.loads(_get(f"{BASE}/{row['id']}.json"))
        except (RuntimeError, ValueError, urllib.error.HTTPError) as e:
            counts["failed"] += 1
            print(f"  {row['id']}: {e}", flush=True)
            continue
        keep = {"id": row["id"], "format": data.get("formatid") or row.get("format"),
                "players": data.get("players") or row.get("players"), "rating": data.get("rating", row.get("rating")),
                "uploadtime": data.get("uploadtime") or row.get("uploadtime"), "log": data.get("log", "")}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(keep), encoding="utf-8")
        tmp.replace(path)
        counts["fetched"] += 1
        if i % 100 == 0:
            print(f"  {i}/{len(todo)}: {counts}", flush=True)
    return counts


# ----------------------------------------------------------------------------- parse

def parse_log(log: str) -> dict:
    """Decisions and outcome of one protocol log (see :func:`battle_bot.replay_state.walk`), without the states."""
    from .replay_state import walk
    g = walk(log, with_states=False)
    return g


def decisions_from_files(logs_dir: Path) -> Iterator[dict]:
    """One record per replay that parses: id, rating, the parsed decisions and the outcome."""
    for path in sorted(Path(logs_dir).glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        try:
            parsed = parse_log(raw.get("log", ""))
        except ValueError as e:
            yield {"id": raw.get("id"), "error": str(e)}
            continue
        yield {"id": raw.get("id"), "rating": raw.get("rating"), "format": raw.get("format"),
               "uploadtime": raw.get("uploadtime"), **parsed}


def states_from_files(logs_dir: Path) -> Iterator[dict]:
    """One record per replay that parses, with each decision's public state (battle_bot/replay_state.py)."""
    from .replay_state import walk
    for path in sorted(Path(logs_dir).glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        try:
            g = walk(raw.get("log", ""), with_states=True)
        except ValueError as e:
            yield {"id": raw.get("id"), "error": str(e)}
            continue
        yield {"id": raw.get("id"), "rating": raw.get("rating"), "format": raw.get("format"),
               "uploadtime": raw.get("uploadtime"), "gen": g["gen"], "players": g["players"],
               "winner": g["winner"], "turns": g["turns"], "leads": g["leads"], "decisions": g["decisions"]}


def import_hf(parquet_dir: Path, out_dir: Path, formatid: str = "gen3ou", min_rating: int = 0) -> dict:
    """Copy the replays of one format from the Metamon raw-replay dataset (Parquet shards, jakegrigsby/metamon-raw-replays)
    into ``out_dir/<id>.json`` in the same shape the fetch writes. Keeps rated games with rating >= ``min_rating``; an id
    already present is kept as it is. The dataset holds every format, so the shards are filtered by ``formatid`` first."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"shards": 0, "matched": 0, "written": 0, "kept": 0, "low_rating": 0, "unrated": 0}
    for shard in sorted(Path(parquet_dir).glob("*.parquet")):
        counts["shards"] += 1
        table = pq.read_table(shard, columns=["id", "formatid", "players", "log", "uploadtime", "rating", "format"])
        table = table.filter(pc.equal(table["formatid"], formatid))
        for row in table.to_pylist():
            counts["matched"] += 1
            try:
                rating = int(float(row["rating"]))
            except (TypeError, ValueError):
                counts["unrated"] += 1
                continue
            if rating < min_rating:
                counts["low_rating"] += 1
                continue
            path = out_dir / f"{row['id']}.json"
            if path.exists():
                counts["kept"] += 1
                continue
            rec = {"id": row["id"], "format": row["format"] or formatid, "players": list(row["players"] or []),
                   "rating": rating, "uploadtime": row["uploadtime"], "log": row["log"] or ""}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec), encoding="utf-8")
            tmp.replace(path)
            counts["written"] += 1
    return counts


def write_jsonl_gz(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            n += 1
    return n


def read_jsonl_gz(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


# ----------------------------------------------------------------------------- stats

def stats(games: Iterable[dict]) -> dict:
    kinds: Counter = Counter()
    games_ok = games_err = games_done = 0
    ratings: list[int] = []
    turns: list[int] = []
    errors: Counter = Counter()
    for g in games:
        if "error" in g:
            games_err += 1
            errors[g["error"][:60]] += 1
            continue
        games_ok += 1
        if g.get("winner") in (0, 1):
            games_done += 1
        ratings.append(g["rating"] or 0)
        turns.append(g["turns"])
        for d in g["decisions"]:
            kinds[d["kind"]] += 1
    n = max(1, games_ok)
    return {"games_parsed": games_ok, "games_failed": games_err, "with_winner": games_done,
            "decisions": dict(kinds), "decisions_per_game": round(sum(kinds.values()) / n, 1),
            "turns_per_game": round(sum(turns) / n, 1) if turns else 0,
            "rating_median": sorted(ratings)[len(ratings) // 2] if ratings else None,
            "top_errors": errors.most_common(5)}


def pool_coverage(games: Iterable[dict], gen: int) -> dict:
    """How much of the replays our engine can play: species and moves inside its gen-N pool (engine data).

    A game is 'in pool' when every species it shows and every move it uses exists in the engine's data for that gen."""
    from engine import Dex
    dex = Dex.load(gen)
    species = {sp.name for sp in dex.species.values()}
    moves = {m.name for m in dex.moves.values()}
    games_in = games_total = 0
    move_in = move_total = 0
    for g in games:
        if "error" in g:
            continue
        games_total += 1
        ok = True
        for side_team in g.get("team", []):
            ok = ok and all(sp in species for sp in side_team)
        for d in g["decisions"]:
            if d["kind"] == "move":
                move_total += 1
                if d["action"] in moves or d["action"].startswith("Hidden Power"):
                    move_in += 1
                else:
                    ok = False
            for name in (d.get("active"), d.get("foe"), d["action"] if d["kind"] != "move" else None):
                if name and name not in species:
                    ok = False
        for lead in g.get("leads", []):
            if lead["species"] not in species:
                ok = False
        games_in += ok
    return {"gen": gen, "games": games_total, "games_in_pool": games_in,
            "games_in_pool_share": round(games_in / max(1, games_total), 3),
            "move_decisions_in_pool_share": round(move_in / max(1, move_total), 3),
            "engine_pool": {"species": len(species), "moves": len(moves)}}


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--format", default="gen3ou")
    p.add_argument("--pages", type=int, default=40)
    p.add_argument("--start-page", type=int, default=1)
    p.add_argument("--min-rating", type=int, default=1500)
    p.add_argument("--out", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--index", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p = sub.add_parser("parse")
    p.add_argument("--logs", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("import-hf", help="copy one format from the Metamon raw-replay Parquet shards")
    p.add_argument("--parquet", required=True, help="directory of the downloaded data/*.parquet shards")
    p.add_argument("--format", default="gen3ou")
    p.add_argument("--min-rating", type=int, default=1200)
    p.add_argument("--out", required=True)
    p = sub.add_parser("states")
    p.add_argument("--logs", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("stats")
    p.add_argument("--decisions", required=True)
    p.add_argument("--gen", type=int, help="also report how many games the engine's gen-N pool can play")
    a = ap.parse_args(argv)

    if a.cmd == "index":
        rows = index_format(a.format, a.pages, a.min_rating, a.start_page)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows), encoding="utf-8")
        print(f"{len(rows)} rated {a.format} replays with rating >= {a.min_rating} -> {a.out}")
    elif a.cmd == "fetch":
        rows = json.loads(Path(a.index).read_text(encoding="utf-8"))
        print(f"fetching {len(rows)} logs -> {a.out}")
        print(fetch_logs(rows, Path(a.out), a.limit))
    elif a.cmd == "parse":
        n = write_jsonl_gz(Path(a.out), decisions_from_files(Path(a.logs)))
        print(f"wrote {n} game records -> {a.out}")
    elif a.cmd == "import-hf":
        print(import_hf(Path(a.parquet), Path(a.out), a.format, a.min_rating))
    elif a.cmd == "states":
        n = write_jsonl_gz(Path(a.out), states_from_files(Path(a.logs)))
        print(f"wrote {n} game records with per-decision public states -> {a.out}")
    elif a.cmd == "stats":
        out = stats(read_jsonl_gz(Path(a.decisions)))              # streamed: the states files are large
        if a.gen:
            out["pool"] = pool_coverage(read_jsonl_gz(Path(a.decisions)), a.gen)
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
