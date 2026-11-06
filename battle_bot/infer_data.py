"""Training data for the opponent-set inference model (infer_net.py): what one side has seen of an opponent Pokemon,
and that Pokemon's true set.

    python -m battle_bot.infer_data --records data/rl/v1 --out data/inf/v1 --workers 10
    python -m battle_bot.infer_data --records data/rl/ou_inf --out data/inf/ou --workers 10

Game records (records.py) are replayed; at --steps random steps of each game and for each observing side (--sides both:
both, random: one), every opponent Pokemon that has been sent out and has not fainted becomes one example. Features use
only public information about it: species, the moves it has used, its item / ability if revealed, its HP fraction,
status and boosts, the other opponent Pokemon seen so far, the turn, and the rule vector. Labels are its true set:
moves, item, ability, nature and EV bins (0 / 4-99 / 100-199 / 200+). Heads that the rules switch off (items under
no-items rules, abilities when off, natures and EVs under the gen 1-2 stat formula) are labelled -1 and ignored.

Version 1 has no damage or speed evidence yet; it measures what a model learns from the public information above,
compared with species usage frequencies. One ``inf-XXXXX.npz`` per record shard (same numbers, so the validation split
matches rl_dataset's); resumable.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from engine.dex import STATS
from engine.observe import public_hp_pct, public_move_id

from .records import read_shard, replay, shard_paths
from .rl_dataset import _number
from .state_features import vocab

FORMAT = 1
N_REV, N_MATES = 4, 5
STATUS = ("brn", "par", "psn", "tox", "slp", "frz")
KEYS = ("species", "rmoves", "ritem", "rability", "mates", "num", "y_moves", "y_item", "y_ability", "y_nature",
        "y_ev", "rev_item", "rev_ability", "gen", "game")
DTYPES = {"species": np.int16, "rmoves": np.int16, "ritem": np.int16, "rability": np.int16, "mates": np.int16,
          "num": np.float16, "y_moves": np.int16, "y_item": np.int16, "y_ability": np.int16, "y_nature": np.int8,
          "y_ev": np.int8, "rev_item": np.int8, "rev_ability": np.int8, "gen": np.int8, "game": np.int64}


def vocabs() -> dict[str, dict[str, int]]:
    """id -> index (1-based, 0 = none) of species, moves, abilities and items: state_features' vocabulary."""
    v = vocab()
    out = {}
    for name, stem in (("species", "spec"), ("moves", "move"), ("abilities", "abil"), ("items", "item")):
        key = next((k for k in v if k.startswith(stem)), None)
        if key is None:
            raise KeyError(f"state_features.vocab() has no {name} table (keys: {sorted(v)})")
        out[name] = v[key]
    return out


def sizes() -> dict[str, int]:
    return {k: max(m.values(), default=0) + 1 for k, m in vocabs().items()}


def natures() -> list[str]:
    from engine import Dex
    return sorted(Dex.load().natures)


def ev_bin(v: int) -> int:
    return 0 if v < 4 else 1 if v < 100 else 2 if v < 200 else 3


def _pad(ids: Any, n: int) -> list[int]:
    ids = list(ids)[:n]
    return ids + [0] * (n - len(ids))


def _rule(rules: Any, key: str, default: Any) -> Any:
    try:
        return rules[key]
    except (KeyError, IndexError, TypeError):
        return default


def rules_vector(rules) -> np.ndarray:
    """The rule vector the model reads (empty if the Rules object has none)."""
    return np.asarray(rules.vector() if hasattr(rules, "vector") else [], np.float32).reshape(-1)


def examples_at(battle, me: int, voc: dict, nats: list[str], rules_vec: np.ndarray, game: int = 0) -> list[dict]:
    """The examples of one position from ``me``'s view: every opponent Pokemon sent out so far and not fainted,
    with features from public information and labels from its true set."""
    rules = battle.rules
    items_on, abil_on = bool(_rule(rules, "held_items", True)), bool(_rule(rules, "abilities", True))
    spread_on = _rule(rules, "stat_formula", "iv_ev_nature") == "iv_ev_nature"
    seen = [q for q in battle.sides[1 - me].team if q.revealed]
    out = []
    for p in seen:
        if p.fainted:
            continue
        ps = p.set
        # what observe() shows the other side (infer_analyzer reads it at play): open sheets count, a consumed item is
        # known but gone, and the current ability / item are shown, not the set's
        reveals = getattr(rules, "reveals", lambda _k: False)
        abil_known = bool(reveals("abilities") or p.revealed_ability)
        item_known = bool(reveals("items") or p.revealed_item or p.item_consumed)
        num = [public_hp_pct(p) / 100.0, float(p.is_active), float(abil_known), float(item_known),
               len(p.revealed_moves) / 4.0, min(battle.turn, 100) / 50.0, float(spread_on), float(items_on),
               float(abil_on)]
        num += [float(p.status == s) for s in STATUS]
        num += [b / 6.0 for b in p.boosts.values()]
        out.append({
            "species": voc["species"].get(ps.species, 0),
            # the moves as observe() shows them (a typed Hidden Power is the generic move to the other side)
            "rmoves": _pad(sorted({voc["moves"].get(public_move_id(battle.dex, m), 0) for m in p.revealed_moves}), N_REV),
            "ritem": voc["items"].get(p.item, 0) if (item_known and p.item) else 0,
            "rability": voc["abilities"].get(p.ability, 0) if (abil_known and p.ability) else 0,
            "mates": _pad([voc["species"].get(q.set.species, 0) for q in seen if q is not p], N_MATES),
            "num": np.concatenate([np.asarray(num, np.float32), rules_vec]),
            "y_moves": _pad([voc["moves"].get(m, 0) for m in ps.moves], 4),
            "y_item": (voc["items"].get(ps.item, 0) if ps.item else 0) if items_on else -1,
            "y_ability": voc["abilities"].get(ps.ability, 0) if abil_on else -1,
            "y_nature": nats.index(ps.nature) if spread_on and ps.nature in nats else -1,
            "y_ev": [ev_bin(ps.evs.get(s, 0)) for s in STATS] if spread_on else [-1] * 6,
            "rev_item": int(item_known), "rev_ability": int(abil_known),
            "gen": int(rules.gen), "game": game,
        })
    return out


def add_examples(rec, rows: dict[str, list], n_steps: int, sides: str, voc: dict, nats: list[str]) -> int:
    """Append the examples of one game record to ``rows``; returns how many (the same draws and values as before)."""
    n = len(rec.steps)
    if n < 2:
        return 0
    rng = random.Random(rec.seed * 1_000_003 + 41)
    chosen = set(rng.sample(range(1, n), min(n_steps, n - 1)))
    last, added, rules_vec = max(chosen), 0, None
    for step, battle in replay(rec):
        if step > last:
            break
        if step not in chosen:
            continue
        if rules_vec is None:
            rules_vec = rules_vector(battle.rules)
        observers = (0, 1) if sides == "both" else (rng.randrange(2),)
        for me in observers:
            for ex in examples_at(battle, me, voc, nats, rules_vec, rec.seed):
                for k in KEYS:
                    rows[k].append(ex[k])
                added += 1
    return added


def _arrays(rows: dict[str, list]) -> dict[str, np.ndarray]:
    if not rows["species"]:
        return {k: np.zeros((0,), dtype=DTYPES[k]) for k in KEYS}
    return {k: np.asarray(rows[k]).astype(DTYPES[k]) for k in KEYS}


def _work(job: tuple) -> tuple[str, int, float]:
    src, dst, n_steps, sides, nats = job
    t0 = time.time()
    voc = vocabs()
    rows: dict[str, list] = {k: [] for k in KEYS}
    for rec in read_shard(src):
        add_examples(rec, rows, n_steps, sides, voc, nats)
    arrays = _arrays(rows)
    tmp = Path(dst).with_name(Path(dst).name.replace(".npz", ".tmp.npz"))
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, dst)
    return Path(dst).name, len(arrays["species"]), time.time() - t0


def inf_files(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).glob("inf-*.npz") if not p.name.endswith(".tmp.npz"))


def split_files(folder: str | Path, val_every: int = 10) -> tuple[list[Path], list[Path]]:
    files = inf_files(folder)
    return [f for f in files if _number(f) % val_every != 0], [f for f in files if _number(f) % val_every == 0]


def load(files: list[Path]) -> dict[str, np.ndarray]:
    """All examples of ``files`` (files without examples are skipped)."""
    parts: dict[str, list] = {k: [] for k in KEYS}
    for f in files:
        with np.load(f) as z:
            if len(z["species"]) == 0:
                continue
            for k in KEYS:
                parts[k].append(z[k])
    if not parts["species"]:
        raise FileNotFoundError("no inference examples in these files")
    return {k: np.concatenate(v) for k, v in parts.items()}


def read_meta(folder: str | Path) -> dict[str, Any]:
    return json.loads((Path(folder) / "meta.json").read_text())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Examples for the opponent-set inference model")
    p.add_argument("--records", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--steps", type=int, default=3, help="random steps per game")
    p.add_argument("--sides", choices=["both", "random"], default="both", help="observing sides per step")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nats = natures()
    meta = {"format": FORMAT, "sizes": sizes(), "natures": nats, "steps": a.steps, "sides": a.sides}
    path = out / "meta.json"
    if path.exists():
        old = json.loads(path.read_text())
        if {k: old.get(k) for k in meta} != meta:
            raise SystemExit(f"{out} was built with other settings or another vocabulary: use a new --out")
    jobs = []
    for src in shard_paths(a.records):
        dst = out / src.name.replace("shard-", "inf-").replace(".jsonl.gz", ".npz")
        if not dst.exists():
            jobs.append((str(src), str(dst), a.steps, a.sides, nats))
    print(f"{len(jobs)} shards to encode with {a.workers} workers -> {out}", flush=True)
    t0, total = time.time(), 0
    if a.workers <= 1:
        results = (_work(j) for j in jobs)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(a.workers)
        results = pool.imap_unordered(_work, jobs, chunksize=1)
    num_dim = None
    for k, (name, n, _) in enumerate(results, 1):
        total += n
        if k % 50 == 0 or k == len(jobs):
            print(f"{k}/{len(jobs)} shards, {total} examples, {time.time() - t0:.0f}s", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    for f in inf_files(out):
        with np.load(f) as z:
            if len(z["species"]):
                num_dim = int(z["num"].shape[1])
                break
    path.write_text(json.dumps({**meta, "records": a.records, "num_dim": num_dim}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min ({total} new examples)")


if __name__ == "__main__":
    main()