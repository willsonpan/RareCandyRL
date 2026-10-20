"""Phase 2 probe, client side: Kakuna's move distribution at every decision.

For each decision this logs:
  raw, safe   the 13 action probabilities (raw softmax, and the clipped version Kakuna samples from)
  chosen      the sampled action index
  valid       the indices that Metamon turns into a legal Showdown order in this battle
  order       the order string Metamon sent for the chosen index (None if invalid)
  tag, turn   the battle tag and turn, to join with the façade's decision log

scripts/phase2_check.py joins this with the façade log (bridge/server.py --decision-log),
which records the choice the façade received and the engine state behind it.

Some Metamon agents (Minikazam, Abra, ...) take a code path in metamon/env/wrappers.py that names PokeAgentPlayer
without importing it (NameError before the first battle). _patch_missing_player() finds where the class is defined
(metamon or poke_env) and adds it to that module before the client starts.

Usage (metamon env, façade running on port 8000 with --decision-log):
    python scripts/probe_kakuna_probs.py OUT.jsonl <metamon.rl.evaluate args...>
"""

import importlib
import importlib.util
import json
import os
import re
import runpy
import sys

import amago.nets.policy_dists as policy_dists
from metamon import interface
from metamon.rl import metamon_to_amago


def _patch_missing_player() -> None:
    import metamon.env.wrappers as wrappers
    if hasattr(wrappers, "PokeAgentPlayer"):
        return
    pattern = re.compile(r"^\s*class\s+PokeAgentPlayer\b|^\s*PokeAgentPlayer\s*=", re.M)
    for pkg in ("metamon", "poke_env"):
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            continue
        root = list(spec.submodule_search_locations)[0]
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                try:
                    with open(path, encoding="utf-8") as f:
                        if not pattern.search(f.read()):
                            continue
                except OSError:
                    continue
                mod_name = os.path.relpath(path, os.path.dirname(root))[:-3].replace(os.sep, ".")
                if mod_name.endswith(".__init__"):
                    mod_name = mod_name[: -len(".__init__")]
                try:
                    wrappers.PokeAgentPlayer = getattr(importlib.import_module(mod_name), "PokeAgentPlayer")
                    print(f"probe: patched metamon.env.wrappers.PokeAgentPlayer from {mod_name}", flush=True)
                    return
                except Exception as exc:
                    print(f"probe: PokeAgentPlayer found in {mod_name} but could not be imported: {exc}", flush=True)
    print("probe: PokeAgentPlayer is not defined in metamon or poke_env; agents on that code path cannot run",
          flush=True)


_patch_missing_player()

out_path = sys.argv[1]
sys.argv = ["metamon.rl.evaluate"] + sys.argv[2:]

N_ACTIONS = 13
original_forward = metamon_to_amago.MetamonDiscrete.forward
original_sample = policy_dists._Categorical.sample
original_order = interface.UniversalAction.action_idx_to_BattleOrder

pending = None  # (raw, safe) from the latest forward, waiting for its sample()
current = None  # one decision, waiting for the order the environment builds from it
rows = []
stats = {"forward": 0, "sample": 0, "sample_without_order": 0, "orders": 0, "shapes": None}


def current_step(t):
    """Last sequence position of the policy output: shape (batch, n_actions)."""
    if t.dim() >= 3:
        t = t[..., -1, :]
    return t.reshape(-1, t.shape[-1])


def recording_forward(self, vec, log_dict=None):
    global pending
    stats["forward"] += 1
    raw_dist = policy_dists._Categorical(logits=vec / self.temperature)
    result = original_forward(self, vec, log_dict)
    if stats["shapes"] is None:
        stats["shapes"] = {"vec": list(vec.shape), "safe": list(result.probs.shape)}
    pending = (current_step(raw_dist.probs)[0].tolist(), current_step(result.probs)[0].tolist())
    return result


def recording_sample(self, *args, **kwargs):
    global pending, current
    out = original_sample(self, *args, **kwargs)
    stats["sample"] += 1
    if pending is not None:
        if current is not None:
            stats["sample_without_order"] += 1
        raw, safe = pending
        chosen = int(out[..., -1, :].reshape(-1)[0]) if out.dim() >= 3 else int(out.reshape(-1)[0])
        current = {"raw": raw, "safe": safe, "chosen": chosen}
        pending = None
    return out


def recording_order(battle, action_idx=0):
    global current
    order = original_order(battle, action_idx=action_idx)
    if current is not None:
        stats["orders"] += 1
        valid = [i for i in range(N_ACTIONS) if original_order(battle, action_idx=i) is not None]
        message = None
        if order is not None:
            message = getattr(order, "message", None) or str(order)
        rows.append(
            {
                **current,
                "order_index": action_idx,
                "valid": valid,
                "order": message,
                "tag": getattr(battle, "battle_tag", None),
                "turn": getattr(battle, "turn", None),
            }
        )
        current = None
    return order


metamon_to_amago.MetamonDiscrete.forward = recording_forward
policy_dists._Categorical.sample = recording_sample
interface.UniversalAction.action_idx_to_BattleOrder = recording_order
try:
    runpy.run_module("metamon.rl.evaluate", run_name="__main__", alter_sys=True)
finally:
    print(f"stats: {json.dumps(stats)}")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} decisions to {out_path}")