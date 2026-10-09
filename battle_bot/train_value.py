"""Train the search's position value by reinforcement learning (value.py). No PyTorch needed.

    python -m battle_bot.train_value --games 3000 --workers 8 --out checkpoints/value_it0.json
    python -m battle_bot.train_value --games 1000 --workers 8 --source search --value checkpoints/value_it0.json \\
        --data data/value/it0.npz --save-data data/value/it1.npz --out checkpoints/value_it1.json

Plays games, describes every position with ``value.position_features`` and labels it with the game's result for
that side (+1 / -1; ties are left out): Monte Carlo evaluation of the policy that played. ``--source greedy`` plays
Greedy against Greedy (fast; iteration 0). ``--source search`` lets one side play the search, scoring rollout ends
with ``--value`` (the previous model), against Greedy: the next model is learned from the improved policy's games
(policy iteration). ``--data`` adds earlier games' positions.

``--model neural`` learns the neural judge (value.py: an MLP on 91 numbers, a *.npz file) instead of the 12-number logistic model
(a *.json file). ``--td-lambda 0.9`` (with ``--value``, the previous judge) is temporal-difference learning: a position's target
mixes the real result with the previous judge's predictions at the following decisions (1.0 = plain result, Monte Carlo). Prints, on held-out games, how well the model and the
fixed HP rule predict the winner, then refits on everything and writes the model.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from engine import Battle, Dex, Rules, observe, random_team
from heuristics.bots import GreedyBot

from .search import SearchConfig, add_search_arguments, config_from_args, search_action
from .value import (FEATURES, RICH_DIM, fit_neural, fit_value, load_judge, outcome_loss, position_features,
                    predict_array, rich_features, td_lambda_targets)

_DEX: dict[tuple, Dex] = {}


def play_game(spec: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, int | None]:
    """Positions (features, result for that side) of one game. ``source`` greedy: Greedy vs Greedy; search: the
    search on one side (alternating with the seed), Greedy on the other."""
    seed, source, cfg_values, preset, *rest = spec
    model = rest[0] if rest else "logistic"
    features = rich_features if model == "neural" else position_features
    width = RICH_DIM if model == "neural" else len(FEATURES)
    rules = Rules(preset=preset)
    key = (rules.gen, rules.chart)
    if key not in _DEX:
        _DEX[key] = Dex.load(rules.gen, rules.chart)
    dex = _DEX[key]
    rng = random.Random(seed)
    battle = Battle(dex, random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules),
                    seed=seed, rules=rules)
    battle.start()
    bots = {s: GreedyBot(seed=seed * 2 + s) for s in (0, 1)}
    for b in bots.values():
        b.team(dex, rules)
    search_side = seed % 2 if source == "search" else None
    cfg = SearchConfig(**cfg_values)
    srng = random.Random(seed + 7)
    xs: list[np.ndarray] = []
    sides: list[int] = []
    while not battle.ended:
        choices = {}
        for s in (0, 1):
            req = battle.request(s)
            if req.kind in ("wait", "end"):
                continue
            xs.append(features(battle, s))
            sides.append(s)
            if s == search_side:
                choices[s], _ = search_action(battle, s, cfg, seed=srng.randrange(2 ** 31), rng=srng)
            else:
                choices[s] = bots[s].choose(observe(battle, s), req)
        battle.step(choices)
    w = battle.winner
    z = np.array([0.0 if w is None else (1.0 if s == w else -1.0) for s in sides])
    return np.asarray(xs, dtype=np.float32).reshape(-1, width), z, np.asarray(sides, dtype=np.int8), w


def collect(games: int, source: str, cfg: SearchConfig, workers: int, seed: int, preset: str,
            model: str = "logistic") -> dict[str, np.ndarray]:
    specs = [(seed + g, source, asdict(cfg), preset, model) for g in range(games)]
    xs, zs, gids, sds = [], [], [], []
    t0 = time.time()

    def add(k: int, res: tuple) -> None:
        x, z, sd, _ = res
        xs.append(x), zs.append(z), gids.append(np.full(len(z), k)), sds.append(sd)
        if (k + 1) % max(1, games // 10) == 0 or k + 1 == games:
            print(f"{k + 1}/{games} games, {sum(len(v) for v in zs)} positions, {time.time() - t0:.0f}s", flush=True)

    if workers <= 1:
        for k, spec in enumerate(specs):
            add(k, play_game(spec))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for k, res in enumerate(ex.map(play_game, specs, chunksize=4)):
                add(k, res)
    return {"x": np.concatenate(xs), "z": np.concatenate(zs), "game": np.concatenate(gids), "side": np.concatenate(sds)}


def report(data: dict[str, np.ndarray], model_kind: str, target: np.ndarray, holdout: float = 0.1, seed: int = 0) -> dict:
    """Held-out comparison on games the fit never sees: the learned judge, the 12-number logistic judge and the HP rule."""
    games = np.unique(data["game"])
    rng = np.random.default_rng(seed)
    val = set(rng.choice(games, size=max(1, int(len(games) * holdout)), replace=False).tolist())
    is_val = np.array([g in val for g in data["game"]])
    tr, va = ~is_val, is_val
    x, z = data["x"], data["z"]
    n12 = len(FEATURES)
    hp_only = fit_value(x[tr][:, :1], z[tr])
    # the logistic judge is fitted to the same targets as the saved one (TD targets when it is the learned judge)
    logistic = fit_value(x[tr][:, :n12], z[tr], target=target[tr] if model_kind == "logistic" else None)
    h_ll, h_acc = outcome_loss(predict_array(hp_only, x[va][:, :1]), z[va])
    l_ll, l_acc = outcome_loss(predict_array(logistic, x[va][:, :n12]), z[va])
    line = f"held-out games ({len(val)}): "
    out = {"games": len(val), "logistic_ll": l_ll, "logistic_acc": l_acc, "hp_ll": h_ll, "hp_acc": h_acc}
    if model_kind == "neural":
        net = fit_neural(x[tr], target[tr], data["game"][tr])
        m_ll, m_acc = outcome_loss(predict_array(net, x[va]), z[va])
        line += f"neural judge log loss {m_ll:.4f}, predicts the winner {m_acc:.1%} | "
        out.update(neural_ll=m_ll, neural_acc=m_acc)
    print(line + f"12-number logistic judge {l_ll:.4f}, {l_acc:.1%} | HP rule {h_ll:.4f}, {h_acc:.1%}  (lower log loss = better judge)",
          flush=True)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the search's position value from game results (RL)")
    p.add_argument("--games", type=int, default=3000)
    p.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    p.add_argument("--source", choices=["greedy", "search"], default="greedy",
                   help="who plays the games: Greedy vs Greedy (fast), or the search (with --value) vs Greedy")
    p.add_argument("--value", type=str, default="", help="--source search: model scoring the search's rollout ends")
    add_search_arguments(p)
    p.add_argument("--model", choices=["logistic", "neural"], default="logistic",
                   help="logistic: 12 numbers, a .json file, no PyTorch; neural: MLP on 91 numbers, a .npz file")
    p.add_argument("--td-lambda", type=float, default=1.0,
                   help="1.0: learn from the game result alone (Monte Carlo); < 1: temporal-difference learning, mixing in "
                        "the previous judge's (--value) predictions at the following decisions")
    p.add_argument("--data", nargs="*", default=[], help="earlier positions (.npz from --save-data) to train on too")
    p.add_argument("--metrics-json", type=str, default="", help="write the held-out comparison (log loss, accuracy) here")
    p.add_argument("--save-data", type=str, default="", help="write this run's positions here (.npz)")
    p.add_argument("--preset", type=str, default="gen3_ou")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="checkpoints/value_it0.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    if a.model == "neural" and not a.out.endswith(".npz"):
        a.out = str(Path(a.out).with_suffix(".npz"))
        print(f"neural judges are .npz files: writing {a.out}", flush=True)
    cfg = config_from_args(a, value_path=a.value)
    print(f"{a.games} games ({a.source}{f', {a.search_preset} search' if a.source == 'search' else ''}"
          f"{', rollout ends scored by ' + a.value if a.source == 'search' and a.value else ''}), {a.model} judge, "
          f"{a.workers} workers -> {a.out}", flush=True)
    data = collect(a.games, a.source, cfg, a.workers, a.seed * 1_000_003 + (1 if a.source == "search" else 0), a.preset,
                   a.model)
    if a.save_data:
        Path(a.save_data).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save_data, **data)
    for path in a.data:
        with np.load(path) as old:
            if old["x"].shape[1] != data["x"].shape[1]:
                raise SystemExit(f"{path} has {old['x'].shape[1]} features per position, this run {data['x'].shape[1]}: "
                                 f"collect the earlier data with --model {a.model} as well")
            offset = int(data["game"].max()) + 1
            data = {"x": np.concatenate([data["x"], old["x"]]), "z": np.concatenate([data["z"], old["z"]]),
                    "game": np.concatenate([data["game"], old["game"] + offset]),
                    "side": np.concatenate([data["side"], old["side"] if "side" in old.files else np.full(len(old["z"]), -1, np.int8)])}
    print(f"{len(data['z'])} positions from {len(np.unique(data['game']))} games", flush=True)
    target = data["z"].astype(np.float64)
    n12 = len(FEATURES)
    if a.td_lambda < 1.0 and bool((data["side"] >= 0).all()):
        # TD needs a judge to bootstrap from: the previous one (--value), else (neural) a logistic judge fitted on these games
        # - a neural judge trained on results alone is worse than the logistic one (too few games per parameter), TD fixes that
        ext = ".npz" if a.model == "neural" else ".json"
        if a.value and a.value.endswith(ext):
            prev = load_judge(a.value)
            v, src = predict_array(prev, data["x"] if a.model == "neural" else data["x"][:, :n12]), a.value
        elif a.model == "neural":
            prev = fit_value(data["x"][:, :n12], data["z"])
            v, src = predict_array(prev, data["x"][:, :n12]), "a logistic judge fitted on these games"
        else:
            v, src = None, ""
        if v is not None:
            target = td_lambda_targets(v, data["z"], data["game"], data["side"], a.td_lambda)
            print(f"TD({a.td_lambda}) targets bootstrapped from {src}: mean |target - result| = "
                  f"{np.abs(target - data['z']).mean():.3f}", flush=True)
        else:
            print("TD learning needs a previous judge of this kind (--value): using the plain results", flush=True)
    elif a.td_lambda < 1.0:
        print("TD learning needs recorded sides (data from an older run lacks them): using the plain results", flush=True)
    metrics = report(data, a.model, target)
    if a.metrics_json:
        import json
        Path(a.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.metrics_json).write_text(json.dumps({**metrics, "positions": int(len(data["z"])), "td_lambda": a.td_lambda,
                                                    "model": a.model}, indent=2))
    if a.model == "neural":
        model = fit_neural(data["x"], target, data["game"], verbose=False)
        model.save(a.out)
        print(f"saved {a.out}")
        return
    model = fit_value(data["x"], data["z"], target=target)
    model.save(a.out)
    print("weights: " + ", ".join(f"{f} {w:+.2f}" for f, w in zip(FEATURES, model.weights)))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
