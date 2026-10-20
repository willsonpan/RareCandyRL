"""Join Kakuna's distributions (probe log) with the façade's decision log, for Phase 2.

Used by scripts/phase2_check.py (gates), scripts/phase2_learn.py (learnability test).

A sent choice and a façade choice are paired inside the same (battle, turn) key, by matching
their canonical form (kind, name). Pairing is by content, not by position, so the order in
which the two logs recorded the same choices cannot create false mismatches.
"""

import json
import re
from collections import defaultdict

import numpy as np


def to_id(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def canon_client(order: str):
    """'/choose move Thunderbolt' -> ('move', 'thunderbolt')."""
    text = order.replace("/choose ", "").strip()
    kind, _, rest = text.partition(" ")
    return (kind, to_id(rest))


def canon_facade(arg: str, req):
    """The façade's choice as (kind, name). Slot numbers are resolved with the request it answered."""
    kind, _, rest = arg.strip().partition(" ")
    rest = rest.strip()
    if not rest.isdigit():
        return (kind, to_id(rest))
    n = int(rest)
    if kind == "move":
        moves = ((req or {}).get("active") or [{}])[0].get("moves", [])
        return (kind, to_id(moves[n - 1].get("move", "")) if 0 < n <= len(moves) else f"slot{n}")
    if kind == "switch":
        pokes = ((req or {}).get("side") or {}).get("pokemon", [])
        if 0 < n <= len(pokes):
            return (kind, to_id(pokes[n - 1].get("ident", "").split(": ", 1)[-1]))
        return (kind, f"slot{n}")
    return (kind, str(n))


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def join(client_rows: list[dict], facade_rows: list[dict]) -> tuple[list[dict], dict]:
    """Pair sent choices with façade records. Returns (pairs, stats).

    Each pair: {"client": row, "facade": row, "match": bool}. match is True when the two
    choices are the same move or switch. Rows that cannot be paired at all are counted in stats.
    """
    sent = [c for c in client_rows if c["order"] is not None]
    by_client, by_facade = defaultdict(list), defaultdict(list)
    for c in sent:
        by_client[(c["tag"], c["turn"])].append(c)
    for f in facade_rows:
        by_facade[(f["room"], f["turn"])].append(f)

    pairs = []
    unpaired_client = unpaired_facade = 0
    # sorted, not set(): set order depends on the per-process string hash seed, which made row order
    # (and so training results) change between runs with the same seed.
    for key in sorted(set(by_client) | set(by_facade), key=repr):
        cs, fs = by_client.get(key, []), by_facade.get(key, [])
        canon = [canon_facade(f["arg"], f["request"]) for f in fs]
        used = [False] * len(fs)
        leftover = []
        for c in cs:                                    # 1) same choice on both sides
            want = canon_client(c["order"])
            hit = next((i for i in range(len(fs)) if not used[i] and canon[i] == want), None)
            if hit is None:
                leftover.append(c)
            else:
                used[hit] = True
                pairs.append({"client": c, "facade": fs[hit], "match": True})
        free = [f for i, f in enumerate(fs) if not used[i]]
        for c in leftover:                              # 2) different choices, same state: a mismatch
            if free:
                pairs.append({"client": c, "facade": free.pop(0), "match": False})
            else:
                unpaired_client += 1
        unpaired_facade += len(free)

    matched = sum(p["match"] for p in pairs)
    stats = {
        "client_decisions": len(client_rows),
        "sent": len(sent),
        "facade_decisions": len(facade_rows),
        "pairs": len(pairs),
        "matched": matched,
        "mismatched": len(pairs) - matched,
        "unpaired_client": unpaired_client,
        "unpaired_facade": unpaired_facade,
    }
    return pairs, stats


def dataset(pairs: list[dict]) -> dict:
    """Training rows from matched pairs with engine features.

    Teacher target: Kakuna's probabilities merged over the 9 engine-level options (moves 0-3, switches 4-8;
    indices 9-12 are the same moves with Terastal, which gen 3 doesn't have). Restricted to legal options
    and renormalised.
    """
    X, Y, M, S, G, T = [], [], [], [], [], []
    for p in pairs:
        if not p["match"] or p["facade"].get("features") is None:
            continue
        c = p["client"]
        raw = np.asarray(c["raw"], dtype=float)
        merged = np.zeros(9)
        for i in range(13):
            merged[i % 9] += raw[i]
        legal = sorted({i % 9 for i in c["valid"]})
        mass = merged[legal].sum()
        if mass <= 0:
            continue
        target = np.zeros(9)
        target[legal] = merged[legal] / mass
        mask = np.zeros(9, dtype=bool)
        mask[legal] = True
        feats = np.concatenate([np.asarray(a, dtype=float).ravel() for a in p["facade"]["features"]])
        X.append(np.nan_to_num(feats))
        Y.append(target)
        M.append(mask)
        S.append(c["chosen"] % 9)
        G.append(f"{c['tag']}")
        T.append(c["turn"])
    if not X:
        return {"X": np.zeros((0, 0)), "Y": np.zeros((0, 9)), "M": np.zeros((0, 9), bool),
                "S": np.zeros(0, int), "G": np.array([]), "T": np.zeros(0, int)}
    return {"X": np.stack(X), "Y": np.stack(Y), "M": np.stack(M), "S": np.array(S),
            "G": np.array(G), "T": np.array(T)}
