#!/usr/bin/env python3
"""Static data parity: the engine's species, move, item, ability and type-chart data against the pinned Showdown dex.

For every entry of a generation's pool, compares the fields the engine reads (base stats, types, abilities, weight,
gender ratio; type, category, power, accuracy, PP, priority, target, flags, secondary effects, boosts, statuses,
drain, recoil, multi-hit, crit ratio, healing, switching, self-destruct, OHKO, fixed damage, Sleep Talk use,
stalling, weather, side conditions) and the type chart with its status / weather immunities.

    python3 tests/showdown_differential/data_diff.py --gen 3      # 1 2 3; exits 1 on any difference
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from engine import Dex, Rules  # noqa: E402
from run import Bridge  # noqa: E402

PRESET = {3: "gen3_ou", 2: "gen2_ou", 1: "gen1_ou"}


def _plain(v):
    """JSON round trip: tuples -> lists, frozensets -> sorted lists, so both sides compare as Showdown data."""
    if isinstance(v, (set, frozenset)):
        return sorted(v)
    return json.loads(json.dumps(v, default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o)))


def _secondaries(m) -> list:
    secs = list(m.secondaries or ([m.secondary] if m.secondary else []))
    return [{k: v for k, v in s.items() if k != "handlers"} for s in secs]


def engine_move(m) -> dict:
    return _plain({
        "type": m.type, "category": m.category, "basePower": m.base_power, "accuracy": m.accuracy, "pp": m.pp,
        "priority": m.priority, "target": m.target, "flags": sorted(m.flags), "secondaries": _secondaries(m) or None,
        "boosts": m.boosts, "status": m.status, "volatileStatus": m.volatile_status,
        "self": {k: v for k, v in m.self_effect.items() if k != "handlers"} if m.self_effect else None,
        "drain": list(m.drain) if m.drain else None, "recoil": list(m.recoil) if m.recoil else None,
        "multihit": list(m.multihit) if isinstance(m.multihit, tuple) else m.multihit, "critRatio": m.crit_ratio,
        "heal": list(m.heal) if m.heal else None, "selfSwitch": m.self_switch or None, "forceSwitch": m.force_switch,
        "selfdestruct": m.selfdestruct, "ohko": m.ohko, "damage": m.damage, "sleepUsable": m.sleep_usable,
        "stallingMove": m.stalling_move, "weather": m.weather, "sideCondition": m.side_condition,
    })


def showdown_move(sm: dict) -> dict:
    out = dict(sm)
    if out["secondaries"]:
        out["secondaries"] = [{k: v for k, v in s.items() if v is not None} for s in out["secondaries"]]
    return _plain(out)


def diff(gen: int, bridge: Bridge) -> list[str]:
    rules = Rules(preset=PRESET[gen])
    dex = Dex.load(rules.gen, rules.chart)
    sd = bridge.call(cmd="dex", gen=gen, species=sorted(dex.species), moves=sorted(dex.moves), items=sorted(dex.items),
                     abilities=sorted(dex.abilities))
    out = []
    for sid, sp in sorted(dex.species.items()):
        s = sd["species"][sid]
        if s is None:
            out.append(f"species {sid}: not in Showdown")
            continue
        mine = {"types": list(sp.types), "baseStats": dict(sp.base_stats), "abilities": sorted(sp.abilities),
                "weightkg": sp.weightkg}
        theirs = {"types": s["types"], "baseStats": s["baseStats"], "abilities": sorted(s["abilities"]) if gen == 3 else [],
                  "weightkg": s["weightkg"]}
        for k in mine:
            if _plain(mine[k]) != _plain(theirs[k]):
                out.append(f"species {sid}.{k}: {mine[k]} vs {theirs[k]}")
        ratio = {} if s["gender"] == "N" else ({"M": 1.0, "F": 0.0} if s["gender"] == "M" else
                                               {"M": 0.0, "F": 1.0} if s["gender"] == "F" else s["genderRatio"])
        if sp.gender_ratio and ratio and {k: float(v) for k, v in ratio.items()} != \
                {k: float(v) for k, v in sp.gender_ratio.items()}:
            out.append(f"species {sid}.genderRatio: {sp.gender_ratio} vs {ratio}")
    for mid, mv in sorted(dex.moves.items()):
        s = sd["moves"][mid]
        if s is None:
            out.append(f"move {mid}: not in Showdown")
            continue
        mine, theirs = engine_move(mv), showdown_move(s)
        if theirs.get("weather"):
            theirs["weather"] = "".join(c for c in theirs["weather"].lower() if c.isalnum())   # name -> id
        for k in mine:
            if mine[k] != theirs.get(k):
                out.append(f"move {mid}.{k}: {mine[k]} vs {theirs.get(k)}")
    for iid in sorted(dex.items):
        if sd["items"][iid] is None:
            out.append(f"item {iid}: not in Showdown")
    for aid in sorted(dex.abilities):
        if not sd["abilities"][aid]:
            out.append(f"ability {aid}: not in Showdown")
    from engine.battle import GEN2_NO_STATUS_IMMUNITY
    for t, row in sorted(dex.typechart.items()):
        theirs = sd["types"].get(t)
        if theirs is None:
            out.append(f"type {t}: not in Showdown gen {gen}")
            continue
        row = dict(row)
        if rules["gen2_status_immunities"]:     # the engine drops these immunities under the gen 2 preset
            for status, typ in GEN2_NO_STATUS_IMMUNITY.items():
                if typ == t:
                    row.pop(status, None)
        for k in sorted(set(row) | set(theirs)):
            if k[:1].isupper() and k not in dex.typechart:
                continue    # Showdown's per-generation charts also list types that do not exist yet (Fairy, ...)
            if k == "hail" and gen < 3:
                continue    # no Hail before gen 3
            if row.get(k, 0) != theirs.get(k, 0):
                out.append(f"typechart {t} <- {k}: {row.get(k, 0)} vs {theirs.get(k, 0)}")
    return out


def main(argv=None):
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--showdown", default=os.environ.get("SHOWDOWN_DIR", str(HERE / "pokemon-showdown")))
    args = ap.parse_args(argv)
    bridge = Bridge(Path(args.showdown))
    bad = 0
    for g in args.gen:
        d = diff(g, bridge)
        print(f"gen {g}: {len(d)} difference(s)")
        for line in d:
            print("  " + line)
        bad += len(d)
    bridge.close()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
