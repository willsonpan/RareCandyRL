"""Record the current (v1) random-rule draws, so tests can prove later changes leave them byte-identical.

    python scripts/make_rules_golden.py                 # writes tests/fixtures/rules_v1_golden.json

Contents: ``Rules.sample`` values for seeds 0-99, the rule-vector length and the Gen 3 OU vector, and the sweep's draws
(changed rules and both teams) of pairs 0-199 for 1 flip, 2 flips and ``all`` at the development seed. Run it only on a
tree whose draws are the reference (the frozen v1 behaviour); ``tests/test_rules_v1_golden.py`` compares against it.

The team lists are re-recorded when the team generator changes on purpose (Oct 31: the Showdown learnset check, see
engine/team.py). The rule draws (sample, vector, changed rules) are the guarded part and must not change.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bridge.rule_sweep import RuleSweep                      # noqa: E402
from engine.rules import Rules                               # noqa: E402

SAMPLE_SEEDS = 100
SWEEP_PAIRS = 200
SWEEP_LABELS = ("1", "2", "all")


def team_record(team) -> list:
    return [[str(s.species), [str(m) for m in s.moves], str(s.item), str(s.ability)] for s in team]


def build() -> dict:
    sample = {str(i): Rules.sample(random.Random(i)).values for i in range(SAMPLE_SEEDS)}
    sweep: dict = {}
    for label in SWEEP_LABELS:
        sw = RuleSweep(label)
        rows = []
        for pair in range(SWEEP_PAIRS):
            rules, changed, _, team_a, team_b = sw.draw(pair)
            rows.append({"changed": {k: rules.values[k] for k in changed}, "a": team_record(team_a),
                         "b": team_record(team_b)})
        sweep[label] = rows
    return {"vector_size": Rules.vector_size(), "gen3_ou_vector": Rules(preset="gen3_ou").vector(),
            "sample": sample, "sweep": sweep}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join("tests", "fixtures", "rules_v1_golden.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data = build()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, separators=(",", ":"))
    print(f"wrote {args.out}: vector size {data['vector_size']}, {len(data['sample'])} samples, "
          f"{sum(len(v) for v in data['sweep'].values())} sweep draws")


if __name__ == "__main__":
    main()
