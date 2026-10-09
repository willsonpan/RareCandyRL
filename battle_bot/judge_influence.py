"""How often does the learned judge change what the search plays? (cheap: minutes, not hours)

    python -m battle_bot.judge_influence --value runs/phase1_quick/checkpoints/value_it0.npz --games 200 --workers 8

The gate (``pipeline.py`` stage ``judge_gate``) compares two arms by playing separate games, so a verdict of "no clear
difference" has two very different explanations: the judge is no better than the HP rule, or the judge almost never
gets to change a decision in the first place. This tells them apart.

One game is played out normally; at every decision of the search side *both* judges search the same position with the
same rollout seeds. The judge only scores the ends of rollouts, so the two searches walk identical worlds and
identical rollout trajectories - the only thing that differs is the leaf score. That makes the comparison exact:
every difference in Q comes from the judge. Reported:

  * reach     - decisions the judge can influence at all (``skip_gap`` hands the rest straight to Greedy);
  * ranking   - of those, how often the judge puts a different candidate on top;
  * changed   - how often the action actually played would differ (``min_gap`` blocks the rest);
  * noise     - the standard error of the best candidate's gain over the default, next to ``min_gap``: if the noise is
                much larger than the gap, the search departs from Greedy on rollout luck and a better judge cannot show.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import Any

from engine import Battle, Dex, Rules, observe, random_team
from heuristics.bots import GreedyBot

from .search import SearchConfig, add_search_arguments, base_action, config_from_args, search

_DEX: dict[tuple, Dex] = {}

# Counters summed over games. "contested" = searched and not skipped, i.e. the judge had a say.
KEYS = (
    "decisions", "one_action", "past_cap", "searched", "skipped", "contested",
    "rank_differs", "action_differs", "hp_leaves_greedy", "judge_leaves_greedy",
    "noisy_gaps", "gain_sum", "se_sum", "qdiff_sum",
)


def _dex(rules: Rules) -> Dex:
    key = (rules.gen, rules.chart)
    if key not in _DEX:
        _DEX[key] = Dex.load(rules.gen, rules.chart)
    return _DEX[key]


def play_game(spec: tuple[int, int, dict[str, Any], str, str, str]) -> dict[str, float]:
    """One game, counting how often the judge arm would play something other than the HP arm.
    ``spec`` = (seed, search side, SearchConfig values, value path, preset, driver): ``driver`` ("hp" / "judge")
    decides which arm's choice is actually played, i.e. whose trajectory the positions come from."""
    seed, search_side, cfg_values, value_path, preset, driver = spec
    rules = Rules(preset=preset)
    dex = _dex(rules)
    rng = random.Random(seed)
    teams = [random_team(dex, rng=rng, rules=rules), random_team(dex, rng=rng, rules=rules)]
    battle = Battle(dex, teams[0], teams[1], seed=seed, rules=rules)
    battle.start()
    greedy = GreedyBot(seed=seed + 1)
    greedy.team(dex, rules)                              # sets up the bot; its own team is not used
    cfg_hp = SearchConfig(**{**cfg_values, "value_path": ""})
    cfg_judge = replace(cfg_hp, value_path=value_path)
    srng = random.Random(seed + 2)
    c = dict.fromkeys(KEYS, 0.0)
    while not battle.ended:
        choices = {}
        for side in (0, 1):
            req = battle.request(side)
            if req.kind in ("wait", "end"):
                continue
            if side != search_side:
                choices[side] = greedy.choose(observe(battle, side), req)
                continue
            c["decisions"] += 1
            if len(req.actions) < 2:                     # forced (locked move, last Pokemon, only Struggle left)
                c["one_action"] += 1
                choices[side] = base_action(battle, side, cfg_hp.base_mode, srng)
                continue
            if cfg_hp.max_turn and battle.turn >= cfg_hp.max_turn:
                c["past_cap"] += 1                       # stalled game: no search from here on, Greedy plays
                choices[side] = base_action(battle, side, cfg_hp.base_mode, srng)
                continue
            s = srng.randrange(2 ** 31)
            hp = search(battle, side, cfg_hp, seed=s)
            judge = search(battle, side, cfg_judge, seed=s)
            if hp is None or judge is None:
                choices[side] = base_action(battle, side, cfg_hp.base_mode, srng)
                continue
            c["searched"] += 1
            _record(c, hp, judge, cfg_hp.min_gap)
            choices[side] = (judge if driver == "judge" else hp).best
        battle.step(choices)
    return c


def _record(c: dict[str, float], hp: Any, judge: Any, min_gap: float) -> None:
    """Add one decision to the counters. Both searches see the same candidate list (it comes from Greedy's scores)."""
    if hp.skipped or judge.skipped or len(hp.q) != len(judge.q):
        c["skipped"] += 1                                # skip_gap depends only on Greedy, so both arms skip together
        return
    c["contested"] += 1
    d = hp.actions.index(hp.default)
    top_hp = max(range(len(hp.q)), key=lambda i: (hp.q[i], -i))
    top_j = max(range(len(judge.q)), key=lambda i: (judge.q[i], -i))
    c["rank_differs"] += top_hp != top_j
    c["action_differs"] += hp.best != judge.best
    c["hp_leaves_greedy"] += hp.best != hp.default
    c["judge_leaves_greedy"] += judge.best != judge.default
    gain, se = judge.q[top_j] - judge.q[d], judge.se[top_j] if judge.se else 0.0
    c["gain_sum"] += gain
    c["se_sum"] += se
    c["noisy_gaps"] += se >= min_gap                     # rollout noise alone can clear min_gap
    c["qdiff_sum"] += sum(abs(a - b) for a, b in zip(hp.q, judge.q)) / len(hp.q)


def run(games: int, cfg: SearchConfig, value_path: str, workers: int, seed: int, preset: str) -> dict[str, float]:
    specs = []
    for i in range((games + 1) // 2):
        for side in (0, 1):                              # same teams and seed, search on each side in turn
            # alternate which arm plays, so the positions are not all from one arm's trajectory
            specs.append((seed + i, side, asdict(cfg), value_path, preset, "hp" if i % 2 == 0 else "judge"))
    specs = specs[:games]
    total = dict.fromkeys(KEYS, 0.0)
    t0 = time.time()

    def record(c: dict[str, float], done: int) -> None:
        for k, v in c.items():
            total[k] += v
        if done % 20 == 0 or done == len(specs):
            n = max(1.0, total["contested"])
            print(f"{done}/{len(specs)} games: {int(total['contested'])} contested decisions, judge changes the action "
                  f"on {total['action_differs'] / n:.1%}, {time.time() - t0:.0f}s", flush=True)

    if workers <= 1:
        for k, spec in enumerate(specs, 1):
            record(play_game(spec), k)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for k, c in enumerate(ex.map(play_game, specs, chunksize=1), 1):
                record(c, k)
    total["games"] = len(specs)
    total["seconds"] = time.time() - t0
    return total


def describe(t: dict[str, float], min_gap: float) -> str:
    """The summary: what share of decisions the judge reaches, changes, and how that compares to the rollout noise."""
    dec, con = max(1.0, t["decisions"]), max(1.0, t["contested"])
    free = max(1.0, t["decisions"] - t["one_action"] - t["past_cap"])
    lines = [
        f"{int(t['games'])} games, {int(t['decisions'])} decisions of the search side: "
        f"{int(t['one_action'])} forced ({t['one_action'] / dec:.1%}), "
        f"{int(t['past_cap'])} past the turn cap ({t['past_cap'] / dec:.1%}), {int(free)} real choices",
        f"  reach:   {int(t['contested'])} contested = {t['contested'] / free:.1%} of real choices "
        f"({t['contested'] / dec:.1%} of all); {int(t['skipped'])} skipped by skip_gap "
        f"({t['skipped'] / free:.1%}) - the judge cannot change those",
        f"  ranking: the judge puts a different candidate on top on {t['rank_differs'] / con:.1%} of contested decisions",
        f"  changed: the action actually played differs on {t['action_differs'] / con:.1%} of contested decisions "
        f"({t['action_differs'] / dec:.1%} of all)",
        f"  leaving Greedy: HP rule {t['hp_leaves_greedy'] / con:.1%}, judge {t['judge_leaves_greedy'] / con:.1%} "
        f"of contested decisions",
        f"  noise:   mean best-candidate gain over the default {t['gain_sum'] / con:+.3f}, "
        f"mean standard error {t['se_sum'] / con:.3f} (min_gap {min_gap:.3f}); "
        f"the noise alone clears min_gap on {t['noisy_gaps'] / con:.1%} of contested decisions",
        f"  the two judges' Q values differ by {t['qdiff_sum'] / con:.3f} on average per candidate",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Does the learned judge change what the search plays?")
    p.add_argument("--value", type=str, required=True, help="learned position value (train_value.py) to compare to the HP rule")
    p.add_argument("--games", type=int, default=100, help="games (even: each team pair is played from both sides)")
    p.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    add_search_arguments(p)
    p.add_argument("--preset", type=str, default="gen3_ou")
    p.add_argument("--seed", type=int, default=9000000, help="not a training or evaluation seed span")
    p.add_argument("--json", type=str, default=None, help="also write the counters to this file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = config_from_args(a, value_path="")
    print(f"judge {a.value} vs the HP rule on the same positions ({cfg.rollouts} rollouts x {cfg.depth} steps, top "
          f"{cfg.candidates} actions, min gap {cfg.min_gap}, skip gap {cfg.skip_gap}), {a.games} games, "
          f"{a.workers} workers, {a.preset}", flush=True)
    total = run(a.games, cfg, a.value, a.workers, a.seed, a.preset)
    print(describe(total, cfg.min_gap))
    print(f"{total['seconds'] / 60:.1f} min")
    if a.json:
        import json
        from pathlib import Path
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({**total, "value": a.value, "config": asdict(cfg)}, indent=2))


if __name__ == "__main__":
    main()
