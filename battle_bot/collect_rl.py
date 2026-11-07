"""RL training data: replayable games under random rule sets with oracle branch labels (records.py, oracle.py).

    python -m battle_bot.collect_rl --games 20000 --workers 10 --out data/rl/v1        # first part (~2 h)
    python -m battle_bot.collect_rl --games 100000 --workers 10 --out data/rl/v1       # extend the same folder
    python -m battle_bot.collect_rl --summary data/rl/v1                               # totals of what is on disk

    # On-policy games (RL stage): the trained search bot on one seat, an opponent from the mix on the other
    python -m battle_bot.collect_rl --player "search:sharp:checkpoints/vq100k.pt" --opponents "greedy=75,search:sharp=25" \
        --games 10000 --workers 10 --out data/rl/onp_r1

Every game (fixed by its key = --seed + game index): a fresh sampled rule set (rulesets.py, bag items off), both teams,
and each side's policy drawn independently from the behaviour mix (behavior.py). With --player, the player's policy
takes seat key % 2 (so it alternates) and the other seat's policy is drawn from --opponents; the record stores the
player's seat, and the summary reports the player's score per opponent, so the collection doubles as an evaluation.
After the game, --labels-per-game decisions with at least two legal actions are picked at random (a random side each)
and labelled with the oracle value of every legal action (oracle.py: the action, then Greedy for both sides to the end,
--label-rollouts common-seed rollouts). Every record is replayed and checked against its recorded result (mismatches
must stay 0).

Shards of --shard-games games are written atomically next to a stats file; a re-run skips finished shards, so the same
command resumes after a crash or a reboot, and a larger --games extends the folder. The settings that shape the data are
stored in meta.json and must match on every later run (--force overrides). No PyTorch needed, except for a --player or
opponent search that scores rollout ends with a value network.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from pathlib import Path
from typing import Any

from .behavior import DEFAULT_MIX, check_spec, make_policy, pick_weighted, sample_spec, spec_family
from .oracle import decision_actions, oracle_q
from .records import FORMAT_VERSION, GameRecord, action_to_list, play_game, replay, write_shard
from .rulesets import setup_game

SETTING_KEYS = ("seed", "shard_games", "preset", "random_rules_share", "mix", "labels_per_game", "label_rollouts",
                "label_max_steps", "format_version", "player", "opponents")
SEED_DEFAULT, SEED_ON_POLICY = 20_000_000, 40_000_000


def parse_mix(text: str) -> dict[str, float]:
    """``greedy=25,greedy_r=30,...`` -> weights (empty: behavior.DEFAULT_MIX)."""
    if not text:
        return dict(DEFAULT_MIX)
    mix: dict[str, float] = {}
    for part in text.split(","):
        name, _, weight = part.partition("=")
        name = name.strip()
        if name not in DEFAULT_MIX or not weight.strip():
            raise SystemExit(f"--mix {text!r}: use family=weight pairs from {', '.join(DEFAULT_MIX)}")
        mix[name] = float(weight)
    return mix


def parse_opponents(text: str) -> dict[str, float]:
    """``greedy=75,search:sharp=25`` -> {behaviour spec: weight}. A spec may contain '=' (search overrides) but no
    comma; the weight is what follows its last '='."""
    weights: dict[str, float] = {}
    for part in text.split(","):
        spec, _, weight = part.strip().rpartition("=")
        if not spec or not weight:
            raise SystemExit(f"--opponents {text!r}: use spec=weight pairs, e.g. greedy=75,search:sharp=25")
        try:
            check_spec(spec)
            w = float(weight)
        except ValueError as e:
            raise SystemExit(f"--opponents {text!r}: {e}")
        if w <= 0:
            raise SystemExit(f"--opponents {text!r}: weights must be positive")
        weights[spec] = w
    return weights


def config(a: argparse.Namespace) -> dict[str, Any]:
    """The settings that shape the data (stored in meta.json)."""
    player = a.player or None
    if player:
        try:
            check_spec(player)
        except ValueError as e:
            raise SystemExit(f"--player: {e}")
    return {"seed": a.seed, "shard_games": a.shard_games, "preset": a.preset, "random_rules_share": a.random_rules_share,
            "mix": parse_mix(a.mix), "labels_per_game": a.labels_per_game, "label_rollouts": a.label_rollouts,
            "label_max_steps": a.label_max_steps, "format_version": FORMAT_VERSION, "player": player,
            "opponents": parse_opponents(a.opponents) if player else None}


def collect_game(key: int, cfg: dict[str, Any]) -> tuple[GameRecord, dict[str, Any]]:
    """Play, label and verify the game of ``key``; returns its record and a few facts for the shard stats. In
    on-policy games, every search the player runs is recorded in ``record.search`` (change 1's ranking targets);
    recording only reads the search's result, so the game is the same as without it."""
    rules, dex, teams = setup_game(cfg["preset"], cfg["random_rules_share"], key * 1_000_003, key)
    srng = random.Random(key * 1_000_003 + 11)
    player = None
    if cfg.get("player"):
        player = key % 2                                  # the trained policy alternates seats game by game
        opponent = pick_weighted(srng, cfg["opponents"])
        specs = [cfg["player"], opponent] if player == 0 else [opponent, cfg["player"]]
    else:
        specs = [sample_spec(srng, cfg["mix"]) for _ in (0, 1)]
    current = {"step": 0}
    searches: list[dict] = []

    def on_search(battle, side, res):                     # the player's comparisons of its candidate moves
        if res is None or res.skipped or len(res.actions) < 2:
            return
        searches.append({"step": current["step"], "side": side,
                         "actions": [action_to_list(a) for a in res.actions],
                         "q": [round(float(x), 6) for x in res.q], "se": [round(float(x), 6) for x in res.se],
                         "n": res.rollouts, "best": res.actions.index(res.best),
                         "default": res.actions.index(res.default)})

    policies = [make_policy(spec, dex, rules, 2 * key + side, on_search=on_search if side == player else None)
                for side, spec in enumerate(specs)]
    eligible: list[tuple[int, int]] = []

    def note(battle, side, step):                         # runs before every step: also keeps the step for on_search
        current["step"] = step
        if len(decision_actions(battle, side)) > 1:       # a real choice: a position worth labelling
            eligible.append((step, side))
        return None

    rec = play_game(rules, teams, key, policies, specs, label=note, player=player)
    rec.search = searches
    lrng = random.Random(key * 1_000_003 + 17)
    picks = sorted(lrng.sample(eligible, min(cfg["labels_per_game"], len(eligible))))
    wanted: dict[int, list[int]] = {}
    for step, side in picks:
        wanted.setdefault(step, []).append(side)
    labels, final = [], None
    for step, battle in replay(rec):
        for side in wanted.get(step, ()):
            res = oracle_q(battle, side, rollouts=cfg["label_rollouts"], seed=lrng.randrange(2 ** 31),
                           max_steps=cfg["label_max_steps"])
            if res is not None:
                labels.append({"step": step, "side": side, "actions": [action_to_list(x) for x in res.actions],
                               "q": [round(x, 6) for x in res.q], "se": [round(x, 6) for x in res.se],
                               "n": res.n, "capped": res.capped})
        final = battle
    rec.labels = labels
    ok = (final is not None and final.ended == rec.ended and final.winner == rec.winner and final.turn == rec.turns
          and [[p.hp for p in s.team] for s in final.sides] == rec.final_hp)
    return rec, {"ok": ok, "families": [spec_family(s) for s in specs]}

def _new_stats(shard: int, planned: int, player: str | None = None) -> dict[str, Any]:
    return {"shard": shard, "planned": planned, "games": 0, "errors": 0, "error_keys": [], "mismatches": 0,
            "unfinished": 0, "steps": 0, "labels": 0, "label_actions": 0, "label_rollouts": 0, "capped": 0,
            "families": {}, "winners": {"0": 0, "1": 0, "none": 0}, "seconds": 0.0,
            "player": None if player is None else {"spec": player, "games": 0, "wins": 0, "losses": 0, "ties": 0,
                                                   "by_opponent": {}}}


def _count_player(ps: dict[str, Any], rec: GameRecord) -> None:
    """Add one on-policy game to the player's results ([games, wins, losses, ties] per opponent spec)."""
    res = 3 if rec.winner is None else (1 if rec.winner == rec.player else 2)
    row = ps["by_opponent"].setdefault(rec.policies[1 - rec.player], [0, 0, 0, 0])
    row[0] += 1
    row[res] += 1
    ps["games"] += 1
    ps[("wins", "losses", "ties")[res - 1]] += 1


def _work(job: tuple) -> dict[str, Any]:
    """Collect one shard in a worker process; returns its stats (also written next to the shard)."""
    shard, first, n, out, cfg = job
    t0 = time.time()
    stats = _new_stats(shard, n, cfg.get("player"))
    records = []
    for g in range(first, first + n):
        key = cfg["seed"] + g
        try:
            rec, info = collect_game(key, cfg)
        except Exception as e:                            # an engine error must not stop an overnight run
            stats["errors"] += 1
            stats["error_keys"].append([key, repr(e)[:300]])
            continue
        records.append(rec)
        stats["games"] += 1
        stats["mismatches"] += int(not info["ok"])
        stats["unfinished"] += int(not rec.ended)
        stats["steps"] += len(rec.steps)
        stats["labels"] += len(rec.labels)
        for lab in rec.labels:
            stats["label_actions"] += len(lab["actions"])
            stats["label_rollouts"] += lab["n"] * len(lab["actions"])
            stats["capped"] += lab["capped"]
        for fam in info["families"]:
            stats["families"][fam] = stats["families"].get(fam, 0) + 1
        stats["winners"]["none" if rec.winner is None else str(rec.winner)] += 1
        if rec.player is not None and stats["player"] is not None:
            _count_player(stats["player"], rec)
    stats["seconds"] = time.time() - t0
    out = Path(out)
    (out / f"shard-{shard:05d}.stats.json").write_text(json.dumps(stats))   # first: the shard file marks it done
    write_shard(out / f"shard-{shard:05d}.jsonl.gz", records)
    return stats


def _done(out: Path, shard: int, planned: int) -> bool:
    stats, data = out / f"shard-{shard:05d}.stats.json", out / f"shard-{shard:05d}.jsonl.gz"
    return data.exists() and stats.exists() and json.loads(stats.read_text()).get("planned") == planned


def summarize(out: Path) -> dict[str, Any]:
    """Totals over every finished shard on disk (so a run resumed over several sessions is counted whole)."""
    total = _new_stats(-1, 0)
    total["shards"] = 0
    for f in sorted(out.glob("shard-*.stats.json")):
        if not f.with_name(f.name.replace(".stats.json", ".jsonl.gz")).exists():
            continue
        s = json.loads(f.read_text())
        total["shards"] += 1
        for k in ("planned", "games", "errors", "mismatches", "unfinished", "steps", "labels", "label_actions",
                  "label_rollouts", "capped", "seconds"):
            total[k] += s[k]
        total["error_keys"] += s["error_keys"]
        for fam, c in s["families"].items():
            total["families"][fam] = total["families"].get(fam, 0) + c
        for w, c in s["winners"].items():
            total["winners"][w] += c
        ps = s.get("player")
        if ps:
            tp = total["player"] or {"spec": ps["spec"], "games": 0, "wins": 0, "losses": 0, "ties": 0,
                                     "by_opponent": {}}
            for k in ("games", "wins", "losses", "ties"):
                tp[k] += ps[k]
            for opp, row in ps["by_opponent"].items():
                acc = tp["by_opponent"].setdefault(opp, [0, 0, 0, 0])
                for i in range(4):
                    acc[i] += row[i]
            total["player"] = tp
    return total


def _score(row: list[int]) -> str:
    """'p +- ci (W-L-T)' of a [games, wins, losses, ties] row, ties counted as half."""
    g, w, l, t = row
    p = (w + 0.5 * t) / max(1, g)
    return f"{p:.1%} +- {1.96 * math.sqrt(max(p * (1 - p), 1e-9) / max(1, g)):.1%} ({w}-{l}-{t})"


def describe(s: dict[str, Any]) -> str:
    g, fams = max(1, s["games"]), max(1, sum(s["families"].values()))
    lines = [
        f"{s['games']} games in {s['shards']} shards: {s['errors']} errors, {s['mismatches']} replay mismatches, "
        f"{s['unfinished']} unfinished",
        f"  {s['steps'] / g:.1f} steps per game; {s['labels']} labelled positions ({s['labels'] / g:.2f} per game, "
        f"{s['label_actions'] / max(1, s['labels']):.1f} actions each, {s['capped'] / max(1, s['label_rollouts']):.1%} "
        f"of label rollouts capped)",
        "  policies: " + ", ".join(f"{k} {v / fams:.0%}" for k, v in sorted(s["families"].items())),
        f"  results: side 0 {s['winners']['0'] / g:.1%}, side 1 {s['winners']['1'] / g:.1%}, "
        f"ties {s['winners']['none'] / g:.1%}",
        f"  compute: {s['seconds'] / 3600:.2f} core-hours ({s['seconds'] / g:.2f} core-s per game)",
    ]
    ps = s.get("player")
    if ps and ps["games"]:
        lines.append(f"  player {ps['spec']}: scores {_score([ps['games'], ps['wins'], ps['losses'], ps['ties']])}; "
                     + ", ".join(f"vs {opp} {_score(row)}" for opp, row in sorted(ps["by_opponent"].items())))
    if s["error_keys"]:
        lines.append("  first errors: " + "; ".join(f"key {k}: {e}" for k, e in s["error_keys"][:3]))
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect RL training games (random rule sets, oracle branch labels)")
    p.add_argument("--games", type=int, default=20_000, help="total games in the folder (raise it to extend)")
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--out", default="data/rl/v1")
    p.add_argument("--shard-games", type=int, default=50)
    p.add_argument("--seed", type=int, default=None,
                   help=f"game keys start here (default {SEED_DEFAULT:,}; {SEED_ON_POLICY:,} with --player; apart from "
                        f"every eval / QBench span)")
    p.add_argument("--preset", default="gen3_ou")
    p.add_argument("--random-rules-share", type=float, default=1.0)
    p.add_argument("--mix", default="", help="behaviour mix, e.g. greedy=25,greedy_r=30,eps=15,maxdamage=10,random=5,"
                                             "search_fast=15 (default: behavior.DEFAULT_MIX)")
    p.add_argument("--player", default=None,
                   help='on-policy games: the policy being trained, on seat key %% 2, e.g. '
                        '"search:sharp:checkpoints/vq100k.pt"')
    p.add_argument("--opponents", default="greedy=75,search:sharp=25",
                   help="with --player: the other seat's policies as spec=weight pairs")
    p.add_argument("--labels-per-game", type=int, default=None, help="oracle-labelled decisions per game "
                                                                     "(default 2; 0 with --player)")
    p.add_argument("--label-rollouts", type=int, default=8)
    p.add_argument("--label-max-steps", type=int, default=400)
    p.add_argument("--force", action="store_true", help="allow settings that differ from the folder's meta.json")
    p.add_argument("--summary", default=None, help="only print the totals of this folder")
    a = p.parse_args(argv)
    if a.seed is None:
        a.seed = SEED_ON_POLICY if a.player else SEED_DEFAULT
    if a.labels_per_game is None:
        a.labels_per_game = 0 if a.player else 2
    return a


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    if a.summary:
        print(describe(summarize(Path(a.summary))))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = config(a)
    meta_path = out / "meta.json"
    if meta_path.exists() and not a.force:
        old = json.loads(meta_path.read_text())
        changed = [k for k in SETTING_KEYS if old.get(k) != cfg[k]]
        if changed:
            raise SystemExit(f"{out} was collected with other settings ({', '.join(changed)}): use the same flags, "
                             f"another --out, or --force")
    meta_path.write_text(json.dumps({**cfg, "games": a.games}, indent=2))
    jobs = []
    for shard in range(math.ceil(a.games / a.shard_games)):
        first = shard * a.shard_games
        n = min(a.shard_games, a.games - first)
        if not _done(out, shard, n):
            jobs.append((shard, first, n, str(out), cfg))
    total = sum(j[2] for j in jobs)
    mode = (f"on-policy: {cfg['player']} on one seat vs {cfg['opponents']}" if cfg["player"] else "behaviour mix")
    print(f"{len(jobs)} shards / {total} games to collect with {a.workers} workers -> {out} "
          f"({mode}; {a.labels_per_game} labels per game x {a.label_rollouts} rollouts; keys from {a.seed:,})", flush=True)
    t0, games, labels, bad, errors = time.time(), 0, 0, 0, 0

    def report(s: dict[str, Any]) -> None:
        nonlocal games, labels, bad, errors
        games, labels = games + s["planned"], labels + s["labels"]
        bad, errors = bad + s["mismatches"], errors + s["errors"]
        rate = games / max(1e-9, time.time() - t0)
        print(f"shard {s['shard']:5d}: {games}/{total} games, {rate * 60:.0f} games/min, {labels} labels, "
              f"{bad} mismatches, {errors} errors, ETA {(total - games) / max(rate, 1e-9) / 60:.0f} min", flush=True)

    if a.workers <= 1:
        for job in jobs:
            report(_work(job))
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for s in pool.imap_unordered(_work, jobs, chunksize=1):
                report(s)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    print(describe(summarize(out)))


if __name__ == "__main__":
    main()