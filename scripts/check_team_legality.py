"""Check that every team builder produces teams Pokemon Showdown accepts.

For each generation, every builder (engine random teams, the Heuristic builder, the Heuristic metagame sampler, the
learned team model when its checkpoint exists) builds teams under the default rules. Each team must pass our
``validate_team`` and Showdown's validator (run through tests/showdown_differential/bridge.js). A stress test also
draws random 1-4 move sets straight from each species' learnset pool, so a gap in the illegal-combination table shows
up even when no builder happens to draw it.

    python scripts/check_team_legality.py --teams 300 --stress 3000
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import Dex, Rules, random_team  # noqa: E402
from engine.state import PokemonSet  # noqa: E402
from engine.team import TeamValidationError, validate_set, validate_team  # noqa: E402
from heuristics.meta import sample_team  # noqa: E402
from heuristics.select import build_team  # noqa: E402

HARNESS = ROOT / "tests" / "showdown_differential"
PRESETS = {1: ("gen1ou", "gen1_ou"), 2: ("gen2ou", "gen2_ou"), 3: ("gen3ou", "gen3_ou")}
LEARNSET_MSG = re.compile(r"egg move combination|incompatible|can't learn|can't be sketched|can't be transferred|"
                          r"only obtainable|can only be obtained|from an event")


def _load_harness():
    spec = importlib.util.spec_from_file_location("sd_run", HARNESS / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def builders(dex, rules, gen: int, n: int, rng: random.Random):
    yield "random", [random_team(dex, rng=rng, rules=rules) for _ in range(n)]
    yield "heuristic", [build_team(dex, rules=rules, rng=rng) for _ in range(n)]
    yield "meta", [sample_team(dex, rules, rng) for _ in range(n)]
    if gen == 3:
        from heuristics.select import ModelSelector
        if ModelSelector.is_available():
            yield "model", [ModelSelector().build(dex, rules, rng) for _ in range(max(1, n // 10))]


def stress_sets(dex, n: int, rng: random.Random):
    """Random 1-4 move sets from each species' full learnset pool (no team builder involved)."""
    species = [s for s, sp in dex.species.items() if sp.usage and not sp.can_sketch and sp.learnset_pool]
    for _ in range(n):
        sid = rng.choice(species)
        pool = sorted(m for m in dex.species[sid].learnset_pool if m in dex.moves)
        if not pool:
            continue
        moves = rng.sample(pool, min(len(pool), rng.randint(1, 4)))
        sp = dex.species[sid]
        atk = "atk" if sp.base_stats["atk"] >= sp.base_stats["spa"] else "spa"
        evs = {s: 0 for s in ("hp", "atk", "def", "spa", "spd", "spe")}
        evs.update({"hp": 252, atk: 252, "spe": 4})
        yield PokemonSet(species=sid, moves=moves, ability=(sp.abilities or [""])[0], item=None, nature="hardy", evs=evs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gens", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--teams", type=int, default=300, help="teams per builder per generation")
    ap.add_argument("--stress", type=int, default=3000, help="random move sets per generation")
    ap.add_argument("--seed", type=int, default=31102026)
    ap.add_argument("--showdown", default=str(HARNESS / "pokemon-showdown"))
    a = ap.parse_args(argv)

    harness = _load_harness()
    summary = {}
    for gen in a.gens:
        fmt, preset = PRESETS[gen]
        rules = Rules(preset=preset)
        dex = Dex.load(rules.gen, rules.chart)
        rng = random.Random(a.seed + gen)
        bridge = harness.Bridge(Path(a.showdown))
        hpivs = bridge.call(cmd="hpivs", gen=rules.gen)      # Hidden Power IVs per type, from Showdown
        rows = {}

        def check(label, team):
            ours = "ok"
            try:
                validate_team(dex, team, rules)
            except TeamValidationError:
                ours = "rejected by us"
            t = [p for p in team]
            for p in t:
                harness.normalise_hidden_power(dex, [p], hpivs, rules.gen)
            sd = bridge.call(cmd="validate", p1=[harness.to_showdown_set(dex, p, rules) for p in t],
                             p2=[harness.to_showdown_set(dex, p, rules) for p in t], format=fmt)
            problems = (sd["p1"] or [])
            r = rows.setdefault(label, Counter())
            r["teams"] += 1
            if ours != "ok":
                r["rejected by our validator"] += 1
            if problems:
                r["refused by Showdown"] += 1
                for pr in problems:
                    r["msg: " + pr[:80]] += 1

        for label, teams in builders(dex, rules, gen, a.teams, rng):
            for team in teams:
                check(label, team)

        stress = Counter()
        for pset in stress_sets(dex, a.stress, rng):
            ours_legal = not validate_set(dex, pset, rules)
            harness.normalise_hidden_power(dex, [pset], hpivs, rules.gen)
            sd = bridge.call(cmd="validate", p1=[harness.to_showdown_set(dex, pset, rules)],
                             p2=[harness.to_showdown_set(dex, pset, rules)], format=fmt)
            learnset_refusal = [m for m in sd["p1"] or [] if LEARNSET_MSG.search(m) and "Hidden Power type" not in m]
            stress["sets"] += 1
            if learnset_refusal:
                stress["Showdown refuses for learnset reasons"] += 1
                if ours_legal:
                    stress["table gap: we accept, Showdown refuses"] += 1
                    if stress["table gap: we accept, Showdown refuses"] <= 5:
                        print(f"  gap gen{gen}: {pset.species} {pset.moves}: {learnset_refusal[0][:110]}", file=sys.stderr)
        bridge.proc.kill()
        rows["stress (random move sets)"] = stress
        summary[f"gen{gen}"] = {k: dict(v) for k, v in rows.items()}

    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
