"""Which seat got which team in a RARECANDY_MODEL_TEAM / RARECANDY_OPP_TEAM_SET run?

    python scripts/check_model_team.py runs/bench/kakuna_vs_b_step5o_kall.jsonl

Compares the recorded teams (assignment.model_team, assignment.opp_team_species) with the species each seat brought
(the row's "species" field: [p1's, p2's]) and counts the team-set draws (as-is, repaired by kind, sweep-fallback).
Exit code 0: every recorded team went to its intended seat (model team: p2, team-set team: p1); 3: the model team
went to p1; 5: the team-set team did not go to p1; 4: nothing recorded or undecided.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter


def norm(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def names(v) -> set[str]:
    if isinstance(v, (list, tuple)):
        return {norm(s) for s in v}
    if isinstance(v, str):
        return {norm(s) for s in re.split(r"[,/|;]", v)}
    return set()


def seat(team: set[str], species) -> str:
    if not team or len(species or []) < 2:
        return "undecided"
    o1, o2 = len(team & names(species[0])), len(team & names(species[1]))
    return "p1" if o1 > o2 else "p2" if o2 > o1 else "undecided"


def main(argv=None) -> int:
    path = os.path.expanduser((argv if argv is not None else sys.argv[1:])[0])
    model, opp, draws, kinds = Counter(), Counter(), Counter(), Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            a = r.get("assignment") or {}
            if a.get("model_team"):
                model[seat({norm(s) for s in a["model_team"]}, r.get("species"))] += 1
            if a.get("opp_team"):
                draws["sweep-fallback" if a["opp_team"] == "sweep-fallback" else
                      "repaired" if a.get("opp_team_repaired") else "as-is"] += 1
                kinds.update(a.get("opp_team_repairs") or [])
                if a.get("opp_team_species"):
                    opp[seat({norm(s) for s in a["opp_team_species"]}, r.get("species"))] += 1
    print(f"{path}")
    code = 4
    if model:
        print(f"  model team: p2 (house) {model['p2']}, p1 (opponent) {model['p1']}, undecided {model['undecided']}")
        code = 0 if model["p2"] > max(model["p1"], model["undecided"]) else 3 if model["p1"] > model["p2"] else 4
    if draws:
        total = sum(draws.values())
        print(f"  team-set team (opponent): as-is {draws['as-is']}, repaired {draws['repaired']}, "
              f"sweep-fallback {draws['sweep-fallback']} ({draws['sweep-fallback'] / total:.0%}); seat: p1 {opp['p1']}, "
              f"p2 {opp['p2']}, undecided {opp['undecided']}")
        if kinds:
            print("  repairs (games): " + ", ".join(f"{k} {c}" for k, c in kinds.most_common()))
        ok = opp["p1"] > max(opp["p2"], opp["undecided"])
        code = (0 if code in (0, 4) else code) if ok else 5
    if not model and not draws:
        print("  no recorded teams")
    return code


if __name__ == "__main__":
    sys.exit(main())