"""Team-matchup games for the team model (team_net.py): two random usage-based teams under the same rules, so only the
teams differ.

Each game is one example: both teams encoded set by set (lead first), the rule vector, and the result for side 0
(1 win, 0 loss, 0.5 tie or step cap). Rules and teams come from h2h.new_game, the same random rules and random teams
as every other evaluation, so a game key fully determines the game. Seeds 22,000,000+ (training data).

Pilots. By default both sides are piloted by Greedy (v1: the data is the team, nothing else). With ``--pilots mix``
each side is piloted by a strong pilot drawn from PILOT_MIX (v2, Nov 1): the search bot, cheap search, strong
Greedy rating tiers and Max Damage. The result then reflects how the teams play under strong, varied pilots, and
the pilot of each side is recorded (``pilot_a`` / ``pilot_b``, indices into PILOT_KEYS).

    python -m battle_bot.team_data --games 200000 --workers 10 --out data/team/v1
    python -m battle_bot.team_data --games 40000 --workers 16 --pilots mix --seed 23000000 --out data/team/v2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .infer_data import natures, rules_vector, vocabs

N_MEMBERS = 6
EV_STATS = ("hp", "atk", "def", "spa", "spd", "spe")
TEAM_KEYS = ("species", "moves", "item", "ability", "nature", "evs", "mask")
INT_KEYS = ("species", "moves", "item", "ability", "nature")

# Strong pilots for v2 team games (each side draws one independently). No random or eps pilots: those are weak, and
# the point is the teams' strength under strong play. The search bot is the most expensive (about 10 s a game).
PILOT_MIX: dict[str, float] = {
    "search:sharp:checkpoints/vq100k.pt": 0.25,
    "search_fast": 0.15,
    "greedy_r1800": 0.20,
    "greedy_r1600": 0.15,
    "maxdamage": 0.15,
    "greedy": 0.10,
}
PILOT_KEYS = tuple(sorted(PILOT_MIX))
PILOT_FIELDS = ("pilot_a", "pilot_b")


def encode_team(team, voc: dict, nats: list[str]) -> dict[str, np.ndarray]:
    """One team as fixed-size arrays: 6 member slots in team order (the lead first), missing members masked out."""
    out = {"species": np.zeros(N_MEMBERS, np.int64), "moves": np.zeros((N_MEMBERS, 4), np.int64),
           "item": np.zeros(N_MEMBERS, np.int64), "ability": np.zeros(N_MEMBERS, np.int64),
           "nature": np.zeros(N_MEMBERS, np.int64), "evs": np.zeros((N_MEMBERS, 6), np.float32),
           "mask": np.zeros(N_MEMBERS, np.float32)}
    for i, ps in enumerate(list(team)[:N_MEMBERS]):
        out["species"][i] = voc["species"].get(ps.species, 0)
        ids = [voc["moves"].get(m, 0) for m in list(ps.moves)[:4]]
        out["moves"][i, :len(ids)] = ids
        out["item"][i] = voc["items"].get(ps.item, 0) if ps.item else 0
        out["ability"][i] = voc["abilities"].get(ps.ability, 0) if ps.ability else 0
        out["nature"][i] = nats.index(ps.nature) + 1 if ps.nature in nats else 0
        evs = ps.evs or {}
        out["evs"][i] = [evs.get(s, 0) / 252.0 for s in EV_STATS]
        out["mask"][i] = 1.0
    return out


def stack_teams(encoded: list[dict]) -> dict[str, np.ndarray]:
    return {k: np.stack([e[k] for e in encoded]) for k in TEAM_KEYS}


def winner_side(battle) -> int | None:
    """0 or 1 for a decided battle; None for a tie or an unfinished battle."""
    if not battle.ended:
        return None
    w = battle.winner
    if w is None or isinstance(w, bool):
        return None
    if isinstance(w, int):
        return w if w in (0, 1) else None
    for i, side in enumerate(battle.sides):
        if w is side or w in (getattr(side, "name", None), getattr(side, "id", None), f"p{i + 1}"):
            return i
    return None


def side0_score(battle) -> float:
    w = winner_side(battle)
    return 0.5 if w is None else float(w == 0)


def play_out(battle, rng: random.Random, max_steps: int, policy: str = "greedy") -> int:
    """Play ``battle`` to the end (or ``max_steps``) with ``policy`` on both sides; returns the steps taken."""
    from .search import base_action
    steps = 0
    while not battle.ended and steps < max_steps:
        battle.step({x: a for x in (0, 1) if (a := base_action(battle, x, policy, rng)) is not None})
        steps += 1
    return steps


def play_game(key: int, rr_share: float, preset: str, max_steps: int = 500):
    """One team game: (both teams as PokemonSets, the rules, side 0's score, steps)."""
    from .h2h import new_game
    battle, _, _ = new_game(preset, rr_share, key)
    teams = [[p.set for p in side.team] for side in battle.sides]
    steps = play_out(battle, random.Random(key * 1_000_003 + 17), max_steps)
    return teams, battle.rules, side0_score(battle), steps


def play_game_pilots(key: int, rr_share: float, preset: str, max_steps: int = 500, mix: dict[str, float] | None = None):
    """One team game with each side piloted by a pilot drawn from ``mix`` (PILOT_MIX by default).

    Returns (both teams, the rules, side 0's score, steps, the two pilot specs). The pilot draw is seeded by the game
    key, so a game is reproducible; each side's policy is seeded separately."""
    from .behavior import make_policy, pick_weighted
    from .h2h import new_game
    battle, _, _ = new_game(preset, rr_share, key)
    teams = [[p.set for p in side.team] for side in battle.sides]
    rng = random.Random(key * 1_000_003 + 31)
    specs = [pick_weighted(rng, mix or PILOT_MIX) for _ in (0, 1)]
    policies = [make_policy(specs[s], battle.dex, battle.rules, 2 * key + s + 1) for s in (0, 1)]
    steps = 0
    while not battle.ended and steps < max_steps:
        battle.step({x: a for x in (0, 1) if (a := policies[x](battle, x)) is not None})
        steps += 1
    return teams, battle.rules, side0_score(battle), steps, specs


def _shard(job) -> tuple[int, dict]:
    """One shard of games. ``mix``: None for Greedy-vs-Greedy (v1), else the pilot mix (v2)."""
    k, start, n, rr, preset, out, max_steps, mix = job
    Path(out).mkdir(parents=True, exist_ok=True)
    path = Path(out) / f"shard_{k:05d}.npz"
    if path.exists():
        return k, {"skipped": True}
    voc, nats = vocabs(), natures()
    rows: dict[str, list] = {f"{s}_{key}": [] for s in "ab" for key in TEAM_KEYS}
    rows.update(rules=[], y=[], seed=[], gen=[], steps=[])
    if mix is not None:
        rows.update(pilot_a=[], pilot_b=[])
    info = {"games": 0, "errors": 0, "wins0": 0, "wins1": 0, "ties": 0, "steps": 0, "seconds": 0.0}
    t0 = time.time()
    for g in range(start, start + n):
        try:
            if mix is None:
                teams, rules, y, steps = play_game(g, rr, preset, max_steps)
            else:
                teams, rules, y, steps, specs = play_game_pilots(g, rr, preset, max_steps, mix)
        except Exception:
            info["errors"] += 1
            continue
        for s, team in zip("ab", teams):
            enc = encode_team(team, voc, nats)
            for key in TEAM_KEYS:
                rows[f"{s}_{key}"].append(enc[key])
        if mix is not None:
            rows["pilot_a"].append(PILOT_KEYS.index(specs[0]) if specs[0] in PILOT_KEYS else -1)
            rows["pilot_b"].append(PILOT_KEYS.index(specs[1]) if specs[1] in PILOT_KEYS else -1)
        rows["rules"].append(rules_vector(rules))
        rows["y"].append(y)
        rows["seed"].append(g)
        rows["gen"].append(int(rules.gen))
        rows["steps"].append(steps)
        info["games"] += 1
        info["steps"] += steps
        info["wins0" if y == 1.0 else "wins1" if y == 0.0 else "ties"] += 1
    arrays = {}
    for key, v in rows.items():
        a = np.asarray(v)
        if key.endswith(INT_KEYS):
            a = a.astype(np.int16)
        elif key.endswith(("_evs", "rules")):
            a = a.astype(np.float16 if key.endswith("_evs") else np.float32)
        elif key.endswith("_mask"):
            a = a.astype(np.uint8)
        elif key == "y":
            a = a.astype(np.float32)
        else:
            a = a.astype(np.int64)
        arrays[key] = a
    tmp = Path(out) / f"shard_{k:05d}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    info["seconds"] = time.time() - t0
    return k, info


def load(dirs) -> dict[str, np.ndarray]:
    """All shards of one or more data directories, concatenated."""
    parts = []
    for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
        for f in sorted(Path(d).glob("shard_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            with np.load(f) as z:
                part = {k: z[k] for k in z.files}
            if part["y"].size:
                parts.append(part)
    if not parts:
        raise SystemExit(f"no team games in {dirs}")
    # v1 shards have no pilot keys; v2 shards do. Missing pilot indices are -1 (unknown pilot), so both can be mixed.
    keys = {k for p in parts for k in p}
    out = {}
    for k in sorted(keys):
        pieces = []
        for p in parts:
            if k in p:
                pieces.append(p[k])
            elif k in PILOT_FIELDS:
                pieces.append(np.full(p["y"].shape[0], -1, np.int64))
            else:
                raise SystemExit(f"shard data is missing {k!r} (mixed incompatible shard formats in {dirs})")
        out[k] = np.concatenate(pieces)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--games", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=22_000_000)
    ap.add_argument("--random-rules-share", type=float, default=0.5)
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--pilots", choices=("greedy", "mix"), default="greedy",
                    help="greedy: both sides Greedy (v1); mix: strong pilots drawn from PILOT_MIX (v2)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_shards = -(-a.games // a.shard_size)
    mix = PILOT_MIX if a.pilots == "mix" else None
    jobs = [(k, a.seed + k * a.shard_size, min(a.shard_size, a.games - k * a.shard_size), a.random_rules_share,
             a.preset, str(out), a.max_steps, mix) for k in range(n_shards)]
    (out / "meta.json").write_text(json.dumps({**vars(a), "n_shards": n_shards,
                                               "pilot_keys": list(PILOT_KEYS) if mix else None,
                                               "pilot_mix": mix}, indent=1))
    print(f"{a.games} team games in {n_shards} shards with {a.workers} workers -> {out}", flush=True)
    tot = {"games": 0, "errors": 0, "wins0": 0, "wins1": 0, "ties": 0, "steps": 0, "seconds": 0.0}
    t0, done = time.time(), 0
    with Pool(a.workers) as pool:
        for k, info in pool.imap_unordered(_shard, jobs):
            done += 1
            if not info.get("skipped"):
                for key in tot:
                    tot[key] += info[key]
            if done % 10 == 0 or done == n_shards:
                rate = tot["games"] / max(1e-9, time.time() - t0) * 60
                print(f"{done}/{n_shards} shards, {tot['games']} games, {rate:.0f} games/min, "
                      f"{tot['errors']} errors", flush=True)
    g = max(1, tot["games"])
    print(f"done in {(time.time() - t0) / 60:.1f} min: {tot['games']} games, {tot['errors']} errors")
    print(f"  side 0 {100 * tot['wins0'] / g:.1f}%, side 1 {100 * tot['wins1'] / g:.1f}%, "
          f"ties / capped {100 * tot['ties'] / g:.1f}%; {tot['steps'] / g:.1f} steps per game")
    print(f"  compute: {tot['seconds'] / 3600:.2f} core-hours ({tot['seconds'] / g:.2f} core-s per game)")


if __name__ == "__main__":
    main()