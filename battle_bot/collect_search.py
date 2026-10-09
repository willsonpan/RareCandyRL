"""Search labels for training (expert iteration): games against Greedy in which one side picks its moves by rollout
search (search.py); that side's real decisions are recorded with the search's soft targets.

    python -m battle_bot.collect_search --games 1000 --workers 8 --out data/search/it1
    python -m battle_bot.collect_search --games 1000 --workers 8 --base-checkpoint checkpoints/search_it1.pt --out data/search/it2
    python -m battle_bot.collect_search --search-preset sharp --random-rules-share 1.0 --games 1000 --out data/search/r1 \
        --json runs/labels_r1.json          # random rule sets; the games double as a paired-comparable evaluation

Every label also records the default move it was compared against (``default_index``: Greedy's, or the base
network's). The share of labels that differ from it is the part distillation can learn beyond its starting policy;
it is printed at the end and written to ``--json``.

The search is fair by default (determinize.py: the opponent's unseen Pokemon, moves, item and ability are re-drawn
before every rollout), so its labels only use what our side has seen. Each recorded decision: the usual features,
``action_index`` / ``target_probs`` (one-hot) = the search's choice - the default move (Greedy's, or the base
network's) unless another candidate is better by at least ``--min-gap`` - and ``search_value`` = its searched value,
plus the game result on the side's last recorded decision. ``train_bc --init <clone> --data <folder>`` trains on it.
``--base-checkpoint`` (iteration 2+): our side's rollouts continue with that network instead of Greedy, so each
iteration improves on the previous network rather than on Greedy again. Re-running resumes.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from engine import Battle, Dex, Rules, observe, random_team
from heuristics.bots import GreedyBot

from battle_bot import rulesets
from battle_bot.data import save_shard
from battle_bot.features import OBS_DIM, ActionIndexer, build_features
from battle_bot.rollout import Transition
from battle_bot.search import Policy, SearchConfig, add_search_arguments, config_from_args, search_action


_BOTS: dict[str, Any] = {}          # per process: loaded networks (loading is slow, re-targeting a game is not)


def own_policy_from(checkpoint: str | None, dex: Dex, rules: Rules, seed: int) -> Policy | None:
    """Our side's policy for this game: the network at ``checkpoint`` (most likely action), or None for Greedy.
    Call once per game: the network reads the game's rules as input, so it must be set up for each one."""
    if not checkpoint:
        return None
    if checkpoint not in _BOTS:
        import torch
        torch.set_num_threads(1)                         # one thread per worker process
        from battle_bot.agent import LearnedBot
        _BOTS[checkpoint] = LearnedBot(checkpoint, seed=seed, deterministic=True)
    bot = copy.copy(_BOTS[checkpoint])                   # shares the (read-only) network, not the game it is set up for
    bot.rng = random.Random(seed)
    bot.team(dex, rules)                                 # sets the bot's dex / rules; the team itself is unused

    def policy(battle: Battle, side: int) -> Any:
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        return bot.choose(observe(battle, side), req)
    return policy


def label_game(dex: Dex, indexer: ActionIndexer, rules: Rules, seed: int, search_side: int, cfg: SearchConfig,
               own_policy: Policy | None = None, soft: bool = True, play_network: bool = False,
               teams: list | None = None,
               defaults: list[int] | None = None) -> tuple[list[Transition], list[np.ndarray], list[float], int | None]:
    """One game: search on ``search_side``, Greedy on the other. Returns the recorded transitions, their target
    distributions and searched values, and the winner. ``teams``: both teams (default: drawn from ``seed``);
    ``defaults``: filled with the index of the default move (Greedy's, or the base network's) of every label, -1 when
    the layout can not express it - how often the label differs from it is what distillation can learn."""
    if teams is None:
        rng = random.Random(seed)
        teams = [random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules)]
    battle = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    battle.start()
    greedy = GreedyBot(seed=seed + 1)
    greedy.team(dex, rules)
    srng = random.Random(seed + 2)
    trs: list[Transition] = []
    targets: list[np.ndarray] = []
    values: list[float] = []
    while not battle.ended:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind in ("wait", "end"):
                continue
            if side != search_side:
                choices[side] = greedy.choose(observe(battle, side), req)
                continue
            action, res = search_action(battle, side, cfg, seed=srng.randrange(2 ** 31), rng=srng,
                                        own_policy=own_policy)
            # play_network (DAgger): the network plays and the search only labels, so the labels cover the
            # positions the network itself reaches, mistakes included. Asked directly: with policy_role "proposer"
            # the search's default is Greedy's move, not the network's
            mine = own_policy(battle, side) if (play_network and res is not None and own_policy is not None) else None
            choices[side] = mine if mine is not None else action
            best = indexer.try_index(res.best) if res is not None else None
            if best is None:
                continue                                 # no real choice (or an action this layout cannot express)
            target = np.zeros(indexer.n_actions, dtype=np.float32)
            if soft and len(res.actions) > 1:            # softmax of the searched values: noise averages out
                for a, p in zip(res.actions, res.probs):
                    i = indexer.try_index(a)
                    if i is not None:
                        target[i] += p
                target /= max(1e-9, float(target.sum()))
            else:
                target[best] = 1.0                       # the search's choice (default unless clearly beaten)
            f = build_features(observe(battle, side), req, dex, indexer, rules)
            f.legal_actions = []
            trs.append(Transition(obs={"side": side}, rules=None, action=res.best, action_index=best, features=f))
            targets.append(target)
            values.append(float(res.value))
            if defaults is not None:
                d = indexer.try_index(res.default) if res.default is not None else None
                defaults.append(-1 if d is None else d)
        battle.step(choices)
    if trs:
        trs[-1].done = True
        trs[-1].reward = 0.0 if battle.winner is None else (1.0 if battle.winner == search_side else -1.0)
    return trs, targets, values, battle.winner


def _work(job: tuple) -> tuple[int, int, int, int, int]:
    """Play and label one shard's games in a worker process; returns (shard, games, decisions, search wins, labels
    that differ from the default move). Each game's results go to ``shard-XXXXX.games.json`` next to the shard, so a
    resumed run still has every game for the paired comparison."""
    shard, first, n_games, out, preset, seed, cfg_values, base_checkpoint, soft, play_network, random_share = job
    cfg = SearchConfig(**cfg_values)
    trs: list[Transition] = []
    game_ids: list[int] = []
    targets: list[np.ndarray] = []
    values: list[float] = []
    defaults: list[int] = []
    games: list[dict[str, Any]] = []
    wins = 0
    n_actions = ActionIndexer(Dex.load()).n_actions      # the layout does not depend on the generation
    for g in range(first, first + n_games):
        side = g % 2                                     # pairs of games: same teams and rules, search on each side
        game_seed = seed * 1_000_003 + g // 2
        rules, dex, teams = rulesets.setup_game(preset, random_share, game_seed * 1_000_003, game_seed)
        indexer = ActionIndexer(dex)
        own = own_policy_from(base_checkpoint, dex, rules, seed + shard)       # this game's rules, every game
        got, tg, vs, winner = label_game(dex, indexer, rules, game_seed, side, cfg, own, soft, play_network,
                                         teams=teams, defaults=defaults)
        wins += winner == side
        games.append({"seed": game_seed, "side": side,
                      "score": 0.5 if winner is None else (1.0 if winner == side else 0.0)})
        trs += got
        game_ids += [g] * len(got)
        targets += tg
        values += vs
    extra = {"target_probs": np.stack(targets).astype(np.float16) if targets
             else np.zeros((0, n_actions), np.float16),
             "search_value": np.asarray(values, dtype=np.float32),
             "default_index": np.asarray(defaults, dtype=np.int16)}
    # the games first: the shard file marks the shard as done, so it must not exist without them
    (Path(out) / f"shard-{shard:05d}.games.json").write_text(json.dumps(games))
    n = save_shard(Path(out) / f"shard-{shard:05d}.npz", trs, game_ids, extra=extra)
    differs = sum(1 for t, d in zip(trs, defaults) if t.action_index != d)
    return shard, n_games, n, wins, differs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect rollout-search labels (expert iteration) against Greedy")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() or 1))
    p.add_argument("--shard-games", type=int, default=20, help="games per shard (search games are slow)")
    add_search_arguments(p)
    p.add_argument("--value", type=str, default="",
                   help="learned position value (train_value.py) to score rollout ends; default: the HP rule")
    p.add_argument("--privileged", action="store_true",
                   help="search the real battle (knows the opponent's hidden team and move): labels are not learnable")
    p.add_argument("--play", choices=["search", "network"], default="search",
                   help="who plays our side while the search labels: the search, or the --base-checkpoint network "
                        "(DAgger: labels on the positions the network reaches)")
    p.add_argument("--targets", choices=["soft", "choice"], default="soft",
                   help="soft: softmax of the searched values (noisy gains average out over many labels); "
                        "choice: one-hot on the search's choice")
    p.add_argument("--temperature", type=float, default=0.03, help="soft targets: softmax(Q / temperature)")
    p.add_argument("--base-checkpoint", type=str, default=None,
                   help="our side's rollout policy (iteration 2+: the network trained on the previous labels)")
    p.add_argument("--preset", type=str, default="gen3_ou")
    p.add_argument("--random-rules-share", type=float, default=0.0,
                   help="share of games under a freshly sampled rule set (rulesets.py: bag items off) instead of "
                        "--preset; 1.0 = all random")
    p.add_argument("--json", type=str, default=None,
                   help="also write the games (search_eval format, so battle_bot.paired can compare two label runs "
                        "with the same --seed) and the label statistics to this file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--part", type=str, default="0/1",
                   help="I/N: play only the shards with number %% N == I, so N processes or Slurm array tasks can fill "
                        "the same --out folder side by side (every task needs the same --games / --seed)")
    p.add_argument("--out", type=str, default="data/search/it1")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.play == "network" and not args.base_checkpoint:
        raise SystemExit("--play network needs --base-checkpoint (the network that plays)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rules = Rules(preset=args.preset)
    indexer = ActionIndexer(Dex.load(rules.gen, rules.chart))
    cfg = config_from_args(args, fair=not args.privileged, temperature=args.temperature, value_path=args.value)
    meta = {"preset": args.preset, "obs_dim": OBS_DIM, "rules_dim": Rules.vector_size(),
            "n_actions": indexer.n_actions, "bag_item_kinds": None, "games": args.games,
            "shard_games": args.shard_games, "seed": args.seed, "random_rules_share": args.random_rules_share,
            "teacher": "search", "search": asdict(cfg), "base_checkpoint": args.base_checkpoint,
            "targets": args.targets, "play": args.play}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    jobs = []
    for shard, first in enumerate(range(0, args.games, args.shard_games)):
        if (out / f"shard-{shard:05d}.npz").exists():
            continue                                     # resume: already done
        jobs.append((shard, first, min(args.shard_games, args.games - first), str(out), args.preset, args.seed,
                     asdict(cfg), args.base_checkpoint, args.targets == "soft", args.play == "network",
                     args.random_rules_share))
    part, parts = (int(x) for x in args.part.split("/"))
    if not 0 <= part < parts:
        raise SystemExit(f"--part {args.part}: need 0 <= I < N")
    jobs = [j for j in jobs if j[0] % parts == part]
    total = sum(j[2] for j in jobs)
    who = "network" if args.play == "network" else "search"
    print(f"{len(jobs)} shards / {total} games with {args.workers} workers -> {out} ({'privileged' if args.privileged else 'fair'} "
          f"search: {cfg.rollouts} rollouts x {cfg.depth} steps, top {cfg.candidates}, min gap {cfg.min_gap}, "
          f"base {args.base_checkpoint or 'Greedy'} as {cfg.policy_role}, belief {cfg.belief}, "
          f"{args.random_rules_share:.0%} random rules)", flush=True)
    t0, games, decisions, wins, differs = time.time(), 0, 0, 0, 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for shard, g, n, w, dif in pool.imap_unordered(_work, jobs):
            games, decisions, wins, differs = games + g, decisions + n, wins + w, differs + dif
            rate = games / max(1e-9, time.time() - t0)
            print(f"shard {shard:5d}: {games}/{total} games, {decisions} labeled decisions "
                  f"({differs / max(1, decisions):.1%} not the default move), {who} won {wins / max(1, games):.1%}, "
                  f"{rate * 60:.1f} games/min, ETA {(total - games) / max(rate, 1e-9) / 60:.0f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    summary = summarize(out, who)
    print(f"all shards: {summary['labels']} labels, {summary['differs_share']:.1%} differ from the default move "
          f"(what distillation can learn beyond it); {who} won {summary['win_rate']:.1%} +- {summary['ci95']:.1%} "
          f"over {summary['games']} games", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({**summary, "seed": args.seed, "config": asdict(cfg),
                                               "random_rules_share": args.random_rules_share,
                                               "base_checkpoint": args.base_checkpoint, "value": args.value}, indent=2))


def summarize(out: Path, player: str = "search") -> dict[str, Any]:
    """Every finished shard of a label folder: its games (search_eval format, for battle_bot.paired) and how many
    labels differ from the default move. Read from disk, so a run resumed over several sessions is counted whole."""
    per_game: list[dict[str, Any]] = []
    labels = known = differs = 0
    for f in sorted(out.glob("shard-*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        g = f.with_name(f.name.replace(".npz", ".games.json"))
        if g.exists():
            per_game += json.loads(g.read_text())
        with np.load(f) as z:
            labels += len(z["action_index"])
            if "default_index" in z.files:                 # shards from before it was recorded do not count
                known += len(z["action_index"])
                differs += int((z["action_index"] != z["default_index"]).sum())
    n = len(per_game)
    wins = sum(1 for x in per_game if x["score"] == 1.0)
    ties = sum(1 for x in per_game if x["score"] == 0.5)
    rate = wins / max(1, n)
    return {"player": player, "games": n, "wins": wins, "losses": n - wins - ties, "ties": ties, "win_rate": rate,
            "ci95": 1.96 * (rate * (1 - rate) / max(1, n)) ** 0.5, "per_game": per_game, "labels": labels,
            "differs": differs, "differs_share": differs / known if known else float("nan")}


if __name__ == "__main__":
    main()
