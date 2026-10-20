"""Check the student's option convention against real Kakuna decisions (no engine needed).

For every matched decision, the sent action's option is recomputed from the logged Showdown request with the same
rule the student player uses (battle_bot/student_policy.py), and compared with Kakuna's own label (chosen % 9).
Agreement near 100% means the player maps the network's outputs to the same actions Kakuna meant.

Usage:
    python scripts/check_student_mapping.py CLIENT.jsonl FACADE.jsonl
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from battle_bot.student_policy import clean_name, move_key  # noqa: E402
from phase2_join import canon_client, join, load, to_id  # noqa: E402


def option_from_request(req: dict, kind: str, name: str):
    """The option (0-8) of the sent action, from the logged request, or None if it is not in the request."""
    active = (req.get("active") or [{}])[0]
    if kind == "move":
        names = [m.get("move", "") for m in active.get("moves", [])]     # request order = slot order
        keyed = sorted(range(len(names)), key=lambda j: move_key(names[j]))
        for k, j in enumerate(keyed[:4]):
            if move_key(names[j]) == move_key(name):      # "hiddenpower" in the order, "Hidden Power Fire" in the request
                return k
        return None
    if kind == "switch":
        bench = []
        for p in (req.get("side") or {}).get("pokemon", []):
            if p.get("active") or str(p.get("condition", "")).endswith("fnt"):
                continue
            species = str(p.get("details", "")).split(",")[0]
            bench.append((clean_name(species), species))
        bench.sort(key=lambda t: t[0])                                  # stable, as the player sorts
        for j, (_, species) in enumerate(bench[:5]):
            if to_id(species) == name:
                return 4 + j
    return None


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    pairs, stats = join(load(sys.argv[1]), load(sys.argv[2]))
    tally, examples = collections.Counter(), []
    for p in pairs:
        if not p["match"]:
            continue
        c = p["client"]
        kind, name = canon_client(c["order"])
        if kind not in ("move", "switch"):
            tally["other"] += 1
            continue
        if name == "struggle":                 # forced move: Metamon's labels for it are arbitrary
            tally["struggle_skipped"] += 1
            continue
        want = c["chosen"] % 9
        got = option_from_request(p["facade"].get("request") or {}, kind, name)
        if got is None:
            tally["not_found"] += 1
            if len(examples) < 8:
                examples.append(f"not found: {c['tag']} turn {c['turn']}: sent {kind} {name}")
        elif got == want:
            tally["agree"] += 1
        else:
            tally["disagree"] += 1
            tally[f"disagree_{kind}"] += 1
            if len(examples) < 8:
                examples.append(f"{c['tag']} turn {c['turn']}: sent {kind} {name}, label {want}, mapped {got}")
    total = tally["agree"] + tally["disagree"]
    print(f"matched decisions checked: {total}")
    if total:
        print(f"option agreement: {tally['agree'] / total:.2%} ({tally['disagree']} disagree, "
              f"{tally['disagree_move']} on moves, {tally['disagree_switch']} on switches)")
    print(f"not found in request: {tally['not_found']}, struggle skipped: {tally['struggle_skipped']}, "
          f"other orders skipped: {tally['other']}")
    for line in examples:
        print("  ", line)


if __name__ == "__main__":
    main()
