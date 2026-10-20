"""Phase 2 data gate: is one run's log good enough to learn from?

Inputs, both from one run:
  --client  OUT.jsonl from scripts/probe_kakuna_probs.py
  --facade  decision log from bridge/server.py --decision-log

Gates (all must pass):
  join      sent moves that found their façade record (same battle, turn, and choice)
  match     paired moves where the façade's choice is the one Metamon sent
  legal     Kakuna's probability is on legal indices
  features  façade decisions with an encoded engine state

Reported, not gated: unpaired records on each side, duplicate mass on indices 9-12,
and throughput.
"""

import argparse
from statistics import mean

from phase2_join import join, load

GATES = {"join": 0.98, "match": 0.98, "legal": 0.95, "features": 0.99}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", required=True)
    ap.add_argument("--facade", required=True)
    args = ap.parse_args()

    client = load(args.client)
    facade = load(args.facade)
    pairs, st = join(client, facade)

    sent = max(st["sent"], 1)
    paired = max(st["pairs"], 1)
    legal_mass = mean(sum(c["raw"][i] for i in c["valid"]) for c in client) if client else 0.0
    dup_mass = mean(sum(c["raw"][9:13]) for c in client) if client else 0.0
    feat_rate = sum(1 for f in facade if f.get("features") is not None) / max(len(facade), 1)
    feat_dims = next(([len(a) for a in f["features"]] for f in facade if f.get("features")), None)
    times = [f["t"] for f in facade]
    minutes = (max(times) - min(times)) / 60 if len(times) > 1 else 0.0
    per_min = len(facade) / minutes if minutes > 0 else float("nan")

    measured = {
        "join": st["pairs"] / sent,
        "match": st["matched"] / paired,
        "legal": legal_mass,
        "features": feat_rate,
    }
    print(f"client decisions: {st['client_decisions']} ({st['sent']} sent)   façade decisions: {st['facade_decisions']}")
    print(f"paired: {st['pairs']}   matched: {st['matched']}   mismatched: {st['mismatched']}")
    print(f"unpaired: {st['unpaired_client']} sent without a façade record, {st['unpaired_facade']} façade records without a sent move")
    for name, value in measured.items():
        status = "PASS" if value >= GATES[name] else "FAIL"
        print(f"  {name:9s} {value:7.2%}   gate >= {GATES[name]:.0%}   {status}")
    print(f"probability on indices 9-12 (duplicates in gen 3): {dup_mass:.2%}")
    print(f"engine state features per decision: {feat_dims}")
    print(f"façade throughput: {per_min:.1f} decisions per minute over {minutes:.1f} min")
    bad = [p for p in pairs if not p["match"]][:5]
    if bad:
        print("first mismatches (battle, turn, client order, façade arg):")
        for p in bad:
            print(f"  {p['client']['tag']} {p['client']['turn']}  {p['client']['order']!r}  {p['facade']['arg']!r}")
    verdict = all(v >= GATES[k] for k, v in measured.items())
    print("PHASE 2 DATA GATE:", "PASS" if verdict else "FAIL")


if __name__ == "__main__":
    main()
