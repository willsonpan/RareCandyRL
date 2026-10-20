"""The learned opponent analyzer (the lobby's "Model analyzer", slot C): infer_net.py's predictions from what a player
can see.

The model was trained on infer_data.py examples built from the battle's public attributes; ``features`` builds the
same inputs from ``engine.observe.observe`` (a test checks they match), and ``beliefs`` turns the outputs into per-Pokemon
move and item probabilities that heuristics.analysis shows in place of usage frequencies. Trained on simulated games,
whose teams come from the usage-based generator; real players' teams are more structured.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from engine.dex import BOOSTABLE

from .infer_data import N_MATES, N_REV, STATUS, _pad, _rule, rules_vector, vocabs

TOP_MOVES, TOP_ITEMS = 24, 12
_NETS: dict[str, Any] = {}


@lru_cache(maxsize=1)
def _vocabs() -> tuple[dict, dict]:
    voc = vocabs()
    return voc, {k: {i: name for name, i in m.items()} for k, m in voc.items()}


def features(obs: dict[str, Any], rules: Any, dex: Any) -> tuple[dict[str, np.ndarray], list[int]]:
    """Model inputs for every opponent Pokemon the observation shows and that has not fainted, and their positions."""
    voc, _ = _vocabs()
    names = {mv.name: mid for mid, mv in dex.moves.items()}
    rules_vec = rules_vector(rules)
    items_on, abil_on = bool(_rule(rules, "held_items", True)), bool(_rule(rules, "abilities", True))
    spread_on = _rule(rules, "stat_formula", "iv_ev_nature") == "iv_ev_nature"
    turn = int(obs.get("turn") or 0)
    seen = [e for e in ((obs.get("opp") or {}).get("team") or []) if e.get("revealed")]
    rows: dict[str, list] = {k: [] for k in ("species", "rmoves", "ritem", "rability", "mates", "num")}
    positions: list[int] = []
    for e in seen:
        if e.get("fainted"):
            continue
        used = [names[n] for n in (e.get("usedMoves") or []) if n in names]
        boosts, status = e.get("boosts") or {}, e.get("status")
        num = [float(e.get("hpPct") or 0.0) / 100.0, float(bool(e.get("isActive"))), float("ability" in e),
               float("item" in e), len(used) / 4.0, min(turn, 100) / 50.0, float(spread_on), float(items_on),
               float(abil_on)]
        num += [float(status == s) for s in STATUS]
        num += [float(boosts.get(b, 0)) / 6.0 for b in BOOSTABLE]
        rows["species"].append(voc["species"].get(e.get("species"), 0))
        rows["rmoves"].append(_pad(sorted(voc["moves"].get(m, 0) for m in used), N_REV))
        rows["ritem"].append(voc["items"].get(e.get("item"), 0) if e.get("item") else 0)
        rows["rability"].append(voc["abilities"].get(e.get("ability"), 0) if e.get("ability") else 0)
        rows["mates"].append(_pad([voc["species"].get(q.get("species"), 0) for q in seen if q is not e], N_MATES))
        rows["num"].append(np.concatenate([np.asarray(num, np.float32), rules_vec]))
        positions.append(e.get("position"))
    return {k: np.asarray(v) for k, v in rows.items()}, positions


def beliefs(obs: dict[str, Any], dex: Any, rules: Any, path: str) -> dict[int, dict] | None:
    """{position: {"moves": {id: P(in its set)}, "items": {id: P(held)}}} from the model at ``path``; None when the
    model cannot read these rules (no Rules object, or a rule vector of another length)."""
    if rules is None:
        return None
    import torch

    from .infer_net import InferNet
    net = _NETS.get(path)
    if net is None:
        net = _NETS[path] = InferNet.load(path).eval()
    x, positions = features(obs, rules, dex)
    if not positions:
        return {}
    if x["num"].shape[1] != net.config["num_dim"]:
        return None

    def ids(key: str):
        return torch.from_numpy(np.asarray(x[key], np.int64))

    with torch.no_grad():
        out = net(ids("species"), ids("rmoves"), ids("ritem"), ids("rability"), ids("mates"),
                  torch.from_numpy(x["num"].astype(np.float32)))
        pm = torch.sigmoid(out["moves"]).numpy()
        pi = torch.softmax(out["item"], 1).numpy()
    _, inv = _vocabs()
    res: dict[int, dict] = {}
    for k, pos in enumerate(positions):
        res[pos] = {
            "moves": {inv["moves"][int(j)]: float(pm[k, j]) for j in np.argsort(-pm[k])[:TOP_MOVES] if int(j) in inv["moves"]},
            "items": {inv["items"][int(j)]: float(pi[k, j]) for j in np.argsort(-pi[k])[:TOP_ITEMS] if int(j) in inv["items"]},
        }
    return res