"""L9 teacher data, join: one chunk of Kakuna's critic values, paired with the state the façade encoded.

    python scripts/l9_join.py --probe runs/l9/chunks/rows3.jsonl --facade runs/l9/chunks/facade3.jsonl \
        --out runs/l9/chunks/joined3.npz

--probe   rows from scripts/probe_kakuna_critic.py (Kakuna's critic Q for each of the 13 actions, its safe action
          probabilities, the legal actions, and the game's result)
--facade  the façade's decision log for Kakuna, written WITHOUT --decision-value: each record carries "features", the
          engine state encoded for Kakuna's side (battle_bot.state_features.encode_state: num, ids, glob), which is the
          input of the value network (VQNet) that L9 trains.

A probe row and a façade record are the same decision when they have the same battle, turn and choice (the same join
as the I2 probe and the Phase 2 data gate, scripts/phase2_join.py). Gates: the join rate and the match rate must be
>= 98%; exit status 1 when a gate fails (the file is still written so the failure can be looked at). Rows without a
result (ties, unfinished games) and rows without features or without critic values are dropped and counted.

Output (.npz): num [N, 12, MON_DIM], ids [N, 12, 3 + MAX_MOVES], glob [N, GLOB_DIM] (the encoded state, Kakuna's side);
q [N, 13] (Kakuna's critic), safe [N, 13] (its sampling probabilities), valid [N, 13] (legal actions), chosen [N],
won [N] (1 Kakuna won, 0 lost), turn [N], game [N] (the battle tag: one string per game).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_join import join, load  # noqa: E402

GATES = {"join": 0.98, "match": 0.98}
N_ACTIONS = 13


def build_arrays(pairs: list[dict]) -> tuple[dict, dict]:
    """Stack the usable pairs into arrays. Returns (arrays, counts)."""
    counts = {"pairs": len(pairs), "mismatch": 0, "no_result": 0, "no_features": 0, "no_critic": 0, "kept": 0}
    keep = []
    for p in pairs:
        c, f = p["client"], p["facade"]
        if not p["match"]:
            counts["mismatch"] += 1
        elif c.get("won") is None:
            counts["no_result"] += 1
        elif f.get("features") is None:
            counts["no_features"] += 1
        elif c.get("critic") is None or len(c["critic"]) != N_ACTIONS or len(c["safe"]) != N_ACTIONS:
            counts["no_critic"] += 1
        else:
            keep.append(p)
    counts["kept"] = len(keep)
    if not keep:
        return {}, counts

    num = np.stack([np.asarray(p["facade"]["features"][0], dtype=np.float32) for p in keep])
    ids = np.stack([np.asarray(p["facade"]["features"][1], dtype=np.int32) for p in keep])
    glob = np.stack([np.asarray(p["facade"]["features"][2], dtype=np.float32) for p in keep])
    q = np.stack([np.asarray(p["client"]["critic"], dtype=np.float32) for p in keep])
    safe = np.stack([np.asarray(p["client"]["safe"], dtype=np.float32) for p in keep])
    valid = np.zeros((len(keep), N_ACTIONS), dtype=bool)
    for i, p in enumerate(keep):
        valid[i, [j for j in p["client"]["valid"] if 0 <= j < N_ACTIONS]] = True
    arrays = {
        "num": num, "ids": ids, "glob": glob, "q": q, "safe": safe, "valid": valid,
        "chosen": np.array([p["client"]["chosen"] for p in keep], dtype=np.int32),
        "won": np.array([float(p["client"]["won"]) for p in keep], dtype=np.float32),
        "turn": np.array([int(p["client"]["turn"] or 0) for p in keep], dtype=np.int32),
        "game": np.array([str(p["client"]["tag"]) for p in keep]),
    }
    return arrays, counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--facade", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    client, facade = load(a.probe), load(a.facade)
    pairs, st = join(client, facade)
    sent = max(st["sent"], 1)
    paired = max(st["pairs"], 1)
    measured = {"join": st["pairs"] / sent, "match": st["matched"] / paired}
    ok = True
    print(f"probe rows: {st['client_decisions']} ({st['sent']} sent)   façade decisions: {st['facade_decisions']}")
    for name, value in measured.items():
        status = "PASS" if value >= GATES[name] else "FAIL"
        ok &= value >= GATES[name]
        print(f"  {name:6s} {value:7.2%}   gate >= {GATES[name]:.0%}   {status}")

    arrays, counts = build_arrays(pairs)
    print("usable: " + "  ".join(f"{k} {v}" for k, v in counts.items()))
    if arrays:
        np.savez_compressed(a.out, **arrays)
        print(f"wrote {counts['kept']} decisions to {a.out}")
    else:
        print("no usable decisions in this chunk")
        ok = False
    if not ok:
        print("L9 JOIN GATE: FAIL (the probe and the façade disagree, or the chunk has no usable decisions)")
        return 1
    print("L9 JOIN GATE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
