"""N5: a learned rollout policy. The search's rollouts play the base policy (Greedy's scoring) for every side that no
model or policy plays; this network plays those sides instead, distilled from the opponent model (battle_bot/n5_distill.py).

It is the same network and checkpoint format as the I1 and L10 priors (student_policy.Student, raw_state features, the
9-option numbering of student_policy.option_actions), so it is chosen by the same rules: the highest-scoring legal option.

``choose(battle, side, cheap, fallback)``: when ``cheap`` (rollout_switches = "forced"), a normal move request skips the
voluntary switches, as base_action(moves_only=True) does; a forced replacement is still a switch. Falls back to
``fallback()`` (Greedy's base_action) where the request has no option the network can name.
"""
from __future__ import annotations

import numpy as np
import torch

from .student_policy import N_OPTIONS, Student, option_actions, raw_state, standardise

_ROLLOUT: dict = {}           # checkpoint path -> RolloutStudent, loaded once per process


class RolloutStudent:
    def __init__(self, path: str) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if int(ck.get("own_history", 0)):
            raise ValueError(f"{path}: a rollout policy must not use own history (own_history 0)")
        self.mean = np.asarray(ck["mean"], dtype=float)
        self.std = np.asarray(ck["std"], dtype=float)
        self.net = Student(int(ck["d_in"]), int(ck["hidden"]))
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        torch.set_num_threads(1)

    def choose(self, battle, side: int, cheap: bool, fallback):
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        if len(req.actions) == 1:                        # forced (recharge, struggle, only one legal action)
            return req.actions[0]
        if req.kind not in ("move", "switch"):
            return fallback()
        options = option_actions(battle, side)
        if cheap and req.kind == "move":                 # rollout_switches = "forced": no voluntary switches
            options = {k: a for k, a in options.items() if a.kind != "switch"}
        if not options:
            return fallback()
        x = torch.tensor(standardise(raw_state(battle, side), self.mean, self.std), dtype=torch.float32)[None]
        mask = torch.zeros(1, N_OPTIONS, dtype=torch.bool)
        mask[0, list(options)] = True
        with torch.no_grad():
            logp = self.net(x, mask)[0]
        best = max(options, key=lambda k: float(logp[k]))
        return options[best]


def rollout_student(path: str) -> RolloutStudent:
    """The learned rollout policy at ``path``, loaded once per process."""
    model = _ROLLOUT.get(path)
    if model is None:
        model = _ROLLOUT[path] = RolloutStudent(path)
    return model
