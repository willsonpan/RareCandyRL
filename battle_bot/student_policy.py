"""Phase 2 student as a player: the network distilled from Kakuna (scripts/phase2_learn.py) chooses in the engine.

The network outputs 9 scores, one per engine-level option, in Kakuna's own convention (the training labels are
built that way; see scripts/phase2_join.py and the Metamon interface, UniversalAction.action_idx_to_BattleOrder):

    option k in 0..3   the k-th move of the active Pokemon, moves sorted by name (metamon's move_name)
    option 4+j         the j-th bench Pokemon (not fainted, not active), sorted by species name (pokemon_name)

The policy takes the argmax over the options that are legal now, so it never sends an illegal choice. Options
that have no legal engine action are masked out. If the state gives no legal option at all, or the request is not
a normal move/switch request, the policy hands the decision to a fallback (Greedy), like the house player does.
"""
from __future__ import annotations

import re

import numpy as np
import torch
from torch import nn

from engine.actions import Action

N_OPTIONS = 9
CLIP = 10.0


class Student(nn.Module):
    """Same architecture as the one scripts/phase2_learn.py trains (state_dict keys are "net.*")."""

    def __init__(self, d_in: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_OPTIONS),
        )

    def forward(self, x, mask):
        logits = self.net(x).masked_fill(~mask, -1e9)
        return torch.log_softmax(logits, dim=-1)


def clean_name(text: str) -> str:
    """metamon's clean_name: lowercase letters and digits only (used for species names)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def move_key(move_id: str) -> str:
    """metamon's move_name: letters only, lowercase; every Hidden Power is one name; vicegrip -> visegrip."""
    key = "".join(c for c in str(move_id) if c.isalpha()).lower()
    if key.startswith("hiddenpower"):
        return "hiddenpower"
    if key == "vicegrip":
        return "visegrip"
    if key.startswith("return"):
        return "return"
    if key.startswith("frustration"):
        return "frustration"
    return key


def option_actions(battle, side: int) -> dict[int, Action]:
    """The legal engine action of each option that is legal now: {option: Action}."""
    req = battle.request(side)
    me = battle.sides[side]
    legal = set(req.actions)
    options: dict[int, Action] = {}
    active = me.active
    if active is not None and req.kind == "move":
        slots = sorted(range(len(active.moves)), key=lambda j: move_key(active.moves[j].id))
        for k, j in enumerate(slots[:4]):
            action = Action.move(j, active.moves[j].id)
            if action in legal:
                options[k] = action
    bench = [p for p in me.team if not p.fainted and p is not active]
    bench.sort(key=lambda p: clean_name(p.species.name))        # stable: ties keep team order
    for j, p in enumerate(bench[:5]):
        action = Action.switch(p.position)
        if action in legal:
            options[4 + j] = action
    return options


def raw_state(battle, side: int) -> np.ndarray:
    """The engine features of one decision, as phase2_learn.py builds them (before any standardisation)."""
    from battle_bot.state_features import encode_state
    feats = np.concatenate([np.asarray(a, dtype=float).ravel() for a in encode_state(battle, side)])
    return np.nan_to_num(feats)


def history_vector(recent: list[int], k: int) -> np.ndarray:
    """Own-side history: one-hot option of the last k decisions, most recent in the last block, zeros when missing.
    Same layout as scripts/phase2_learn.py's own_history()."""
    h = np.zeros(N_OPTIONS * k)
    last = recent[-k:] if k > 0 else []
    for j, option in enumerate(last):
        h[(k - len(last) + j) * N_OPTIONS + option] = 1.0
    return h


def standardise(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((raw - mean) / std, -CLIP, CLIP)


class StudentPolicy:
    """policy(battle, side) -> Action | None, with the same signature as the search and behaviour policies."""

    def __init__(self, path: str, fallback):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.mean = np.asarray(ck["mean"], dtype=float)
        self.std = np.asarray(ck["std"], dtype=float)
        self.net = Student(int(ck["d_in"]), int(ck["hidden"]))
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.history = int(ck.get("own_history", 0))     # how many of its own past choices the network sees
        self.recent: list[int] = []                      # this game's own chosen options, oldest first
        self.fallback = fallback
        self.decisions = 0
        self.fallbacks = 0

    def _remember(self, options: dict[int, Action], action: Action) -> None:
        for k, a in options.items():
            if a == action:
                self.recent.append(k)
                del self.recent[:-max(self.history, 1)]
                return

    def __call__(self, battle, side: int, step: int | None = None):
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        if len(req.actions) == 1:                        # forced (recharge, struggle, only one legal action)
            if self.history:
                self._remember(option_actions(battle, side), req.actions[0])
            return req.actions[0]
        options = option_actions(battle, side) if req.kind in ("move", "switch") else {}
        if not options:
            self.fallbacks += 1
            return self.fallback(battle, side)
        raw = raw_state(battle, side)
        if self.history:
            raw = np.concatenate([raw, history_vector(self.recent, self.history)])
        x = torch.tensor(standardise(raw, self.mean, self.std), dtype=torch.float32)[None]
        mask = torch.zeros(1, N_OPTIONS, dtype=torch.bool)
        mask[0, list(options)] = True
        with torch.no_grad():
            logp = self.net(x, mask)[0]
        self.decisions += 1
        best = max(options, key=lambda k: float(logp[k]))
        if self.history:
            self.recent.append(best)
            del self.recent[:-self.history]
        return options[best]

    def option_distribution(self, battle, side: int) -> dict[Action, float]:
        """The network's probability of each legal action of this decision, {action: p}, summing to 1 (for use as a
        modelled opponent in search). {} when the decision has no option; the caller falls back. Needs no own history."""
        if self.history:
            raise ValueError("option_distribution does not track own history: use a checkpoint with own_history 0")
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return {}
        if len(req.actions) == 1:
            return {req.actions[0]: 1.0}
        options = option_actions(battle, side) if req.kind in ("move", "switch") else {}
        if not options:
            return {}
        x = torch.tensor(standardise(raw_state(battle, side), self.mean, self.std), dtype=torch.float32)[None]
        mask = torch.zeros(1, N_OPTIONS, dtype=torch.bool)
        mask[0, list(options)] = True
        with torch.no_grad():
            p = self.net(x, mask)[0].exp()
        probs = {options[k]: float(p[k]) for k in options}
        total = sum(probs.values()) or 1.0
        return {action: q / total for action, q in probs.items()}
