"""Fidelity check for the real-Showdown bot client: does the view the client rebuilt match the engine's truth?

    python -m bridge.bot_check truth.jsonl view.jsonl [--examples 5]

truth.jsonl is written by the façade (bridge.server --state-log): the engine's observe() view of each side at each
request. view.jsonl is written by the client (bridge.bot_client --view-log): the observe() view of the Battle it rebuilt
from poke-env at each decision. Rows pair up by (room, user, turn), in order. Each pair is compared field by field;
a field differs when the client's view would make the bot decide on different facts.

Tolerances: opponent HP is compared to within 2 points (Showdown reports it as a percentage). Everything else must
match exactly. Weather turns and volatile counters are not compared (Showdown does not report them).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _group(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Rows per (room, user), in order. Pairing is by order, not by turn: the engine counts turns from 0 at the
    lead and poke-env from 1, so the turn numbers of the two logs differ by a constant."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        out[(r["room"], r["user"])].append(r)
    return out


def _moves_public(names: list[str] | None) -> list[str] | None:
    """Move names as Showdown shows them to the other player: a foe's Hidden Power is just "Hidden Power" (its
    type is not shown; the engine's observe() does show it, see the notes in the research summary in README.md)."""
    if names is None:
        return None
    return sorted("Hidden Power" if n.startswith("Hidden Power ") else n for n in names)


def _volatile_ids(p: dict) -> list[str]:
    return sorted(v["id"] for v in p.get("volatiles", []))


def compare(t: dict, v: dict) -> list[tuple[str, object, object]]:
    """The differences between the truth view ``t`` and the rebuilt view ``v`` (both observe() dicts of one side)."""
    diffs: list[tuple[str, object, object]] = []

    def chk(field, a, b):
        if a != b:
            diffs.append((field, a, b))

    chk("weather", t.get("weather"), v.get("weather"))
    chk("me.conditions", sorted(t["me"]["conditions"]), sorted(v["me"]["conditions"]))
    for k in set(t["me"]["conditions"]) & set(v["me"]["conditions"]):
        chk(f"me.conditions.{k}.layers", t["me"]["conditions"][k].get("layers"), v["me"]["conditions"][k].get("layers"))
    own_t = {p["species"]: p for p in t["me"]["team"]}
    own_v = {p["species"]: p for p in v["me"]["team"]}
    chk("me.team", sorted(own_t), sorted(own_v))
    for sp, a in own_t.items():
        b = own_v.get(sp)
        if b is None:
            continue
        for f in ("hp", "fainted", "isActive", "item"):
            chk(f"me.{f}", a.get(f), b.get(f))
        if not a.get("fainted"):             # Showdown clears a fainted Pokemon's status; the engine keeps it
            chk("me.status", a.get("status"), b.get("status"))
        chk("me.boosts", a.get("boosts"), b.get("boosts"))
        chk("me.volatiles", _volatile_ids(a), _volatile_ids(b))
        chk("me.pp", [(m["id"], m["pp"]) for m in a["moves"]], [(m["id"], m["pp"]) for m in b["moves"]])
    chk("opp.conditions", sorted(t["opp"]["conditions"]), sorted(v["opp"]["conditions"]))
    for k in set(t["opp"]["conditions"]) & set(v["opp"]["conditions"]):
        chk(f"opp.conditions.{k}.layers", t["opp"]["conditions"][k].get("layers"), v["opp"]["conditions"][k].get("layers"))
    foe_t = {p["species"]: p for p in t["opp"]["team"] if p.get("revealed")}
    foe_v = {p["species"]: p for p in v["opp"]["team"] if p.get("revealed")}
    chk("opp.revealed", sorted(foe_t), sorted(foe_v))
    for sp, a in foe_t.items():
        b = foe_v.get(sp)
        if b is None:
            continue
        if abs(a["hpPct"] - b["hpPct"]) > 2.0:
            diffs.append(("opp.hpPct", a["hpPct"], b["hpPct"]))
        for f in ("fainted", "isActive"):
            chk(f"opp.{f}", a.get(f), b.get(f))
        if not a.get("fainted"):             # Showdown clears a fainted Pokemon's status; the engine keeps it
            chk("opp.status", a.get("status"), b.get("status"))
        chk("opp.boosts", a.get("boosts"), b.get("boosts"))
        chk("opp.volatiles", _volatile_ids(a), _volatile_ids(b))
        chk("opp.revealedMoves", _moves_public(a.get("revealedMoves")), _moves_public(b.get("revealedMoves")))
    return diffs


def check(truth_rows: list[dict], view_rows: list[dict], examples: int = 5) -> dict:
    truth, view = _group(truth_rows), _group(view_rows)
    fields: Counter = Counter()
    shown: list[dict] = []
    decisions = mismatched = 0
    for key in view:
        ts, vs = truth.get(key, []), view[key]
        for i, (t_row, v_row) in enumerate(zip(ts, vs)):
            decisions += 1
            diffs = compare(t_row["observe"], v_row["observe"])
            if diffs:
                mismatched += 1
            for field, a, b in diffs:
                fields[field] += 1
                if len(shown) < examples:
                    shown.append({"room": key[0], "user": key[1], "decision": i, "turn": v_row["turn"],
                                  "field": field, "truth": a, "client": b})
    # rows the comparison could not pair: client decisions without a truth row, and truth rows of the same clients
    # without a decision (the other side's rows are not compared at all)
    clients = {k[1] for k in view}
    unpaired = sum(max(0, len(view[k]) - len(truth.get(k, []))) for k in view)
    unpaired += sum(max(0, len(truth[k]) - len(view.get(k, []))) for k in truth if k[1] in clients)
    return {"decisions": decisions, "mismatched_decisions": mismatched, "unpaired_client_rows": unpaired,
            "fields": dict(fields.most_common()), "examples": shown}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth")
    ap.add_argument("view")
    ap.add_argument("--examples", type=int, default=5)
    a = ap.parse_args(argv)
    result = check(load(a.truth), load(a.view), a.examples)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
