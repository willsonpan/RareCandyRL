"""I3, small test (README section 16): search-distillation rows for our own decisions.

A recorder wraps the search bot and plays exactly like it. For each of its own decisions it writes one row with
  - the features of its own view (public_features, as the opponent model reads them), its legal slots and hints,
  - the target: the search's visit-style distribution over the 12 action slots (SearchResult.probs, softmax(q / T)),
    not the single action it played. Training on these targets distils the search into a policy (AlphaZero-style
    policy targets without the value part, which needs game outcomes).

    rec = SearchTeacherRecorder(teacher, path, seed)      # teacher: an adaptive bot policy
    policy(battle, side, step) -> the teacher's action; a row is appended to path.
"""
from __future__ import annotations

import random
import sys
import uuid

import numpy as np

from .opp_record import SEED_MOD, heuristic_slot, public_features, public_history, write_row
from .opp_model import HINT_MODES
from .state_features import N_SLOTS, action_slot, legal_mask

FORMAT_VERSION = 1


def target_vector(res) -> np.ndarray | None:
    """The search's distribution over the 12 slots, normalised; None when the result has no usable targets."""
    if res is None or getattr(res, "skipped", False) or not res.actions or not res.probs:
        return None
    t = np.zeros(N_SLOTS, dtype=np.float32)
    for a, p in zip(res.actions, res.probs):
        s = action_slot(a)
        if s is not None and p > 0:
            t[s] += float(p)
    total = float(t.sum())
    return t / total if total > 0 else None


class SearchTeacherRecorder:
    """policy(battle, side, step): the teacher's action, and one target row per decision of its own."""

    def __init__(self, teacher, path: str, seed: int):
        self.teacher, self.path, self.seed = teacher, path, int(seed)
        self.game, self.idx, self._bid, self.errors = uuid.uuid4().hex[:12], 0, None, 0

    def __call__(self, battle, side: int, step: int):
        if id(battle) != self._bid:
            self._bid = id(battle)
            self.game = uuid.uuid4().hex[:12]
        action = self.teacher(battle, side, step)
        res = getattr(self.teacher, "last_result", None)
        try:
            target = target_vector(res)
            if target is not None:
                self._record(battle, side, target)
        except Exception as exc:                  # recording must never change or stop the game
            self.errors += 1
            if self.errors <= 3:
                print(f"[selfplay record] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return action

    def _record(self, battle, side: int, target: np.ndarray) -> None:
        rng = random.Random((self.seed * 1_000_003 + self.idx * 7919 + 41) % SEED_MOD)
        num, ids, glob_ = public_features(battle, side, rng)
        mask = legal_mask(battle, side)
        hint = np.zeros((N_SLOTS, len(HINT_MODES)), dtype=np.float32)
        for c, mode in enumerate(HINT_MODES):
            s = heuristic_slot(battle, side, battle.request(side), mode)
            if s is not None:
                hint[s, c] = 1.0
        row = {"v": FORMAT_VERSION, "kind": "selfplay", "game": self.game, "idx": self.idx,
               "turn": int(battle.turn), "side": side,
               "num": num.astype(np.float16), "ids": ids.astype(np.int32), "glob": glob_.astype(np.float32),
               "mask": mask, "hint": hint, "target": target, "hist": public_history(battle, side)}
        write_row(self.path, row)
        self.idx += 1


# ---------------------------------------------------------------- the distilled policy as the search's prior (I3 variant)
import torch  # noqa: E402

from .opp_model import batch_tensors, encode_hist, load_net  # noqa: E402
from .opp_record import public_features as _public_features  # noqa: E402


def is_selfplay_checkpoint(path: str) -> bool:
    """True for a checkpoint written by scripts/selfplay_train.py (its info kind)."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, EOFError):
        return False
    return isinstance(ck, dict) and (ck.get("info") or {}).get("kind") == "selfplay_policy"


def inputs_for(battle, side: int, rng: random.Random) -> dict:
    """One decision's network inputs, batched to size 1: the same features the training rows carry (public view of
    ``side``, legal slots, history, hints)."""
    num, ids, glob_ = _public_features(battle, side, rng)
    req = battle.request(side)
    g = heuristic_slot(battle, side, req, "greedy")
    m = heuristic_slot(battle, side, req, "maxdamage")
    return {"num": np.asarray(num, dtype=np.float32)[None],
            "ids": np.asarray(ids, dtype=np.int64)[None],
            "glob": np.asarray(glob_, dtype=np.float32)[None],
            "hist": encode_hist(public_history(battle, side), battle.turn)[None],
            "mask": np.asarray(legal_mask(battle, side), dtype=bool)[None],
            "greedy": np.asarray([-1 if g is None else g], dtype=np.int64),
            "maxdamage": np.asarray([-1 if m is None else m], dtype=np.int64)}


class SelfplayPrior:
    """The distilled policy as a prior for the search, with the interface of the other priors:
    ``option_distribution(battle, side)`` -> {action: p} over our legal actions (candidate ordering), and
    ``__call__(battle, side)`` -> its most likely action (a rollout policy), the fallback when it has none."""

    def __init__(self, path: str, fallback=None):
        self.net = load_net(path)
        self.fallback = fallback
        self.fallbacks = 0

    def _slot_probs(self, battle, side: int) -> dict[int, float]:
        data = inputs_for(battle, side, random.Random((battle.turn * 7919 + side) & 0x7FFFFFFF))
        with torch.no_grad():
            logits = self.net(*batch_tensors(data, np.array([0]), "cpu"))[0].numpy()
        legal = [s for s in range(N_SLOTS) if data["mask"][0][s]]
        if not legal:
            return {}
        z = np.asarray([logits[s] for s in legal], dtype=np.float64)
        z -= z.max()
        p = np.exp(z) / np.exp(z).sum()
        return {s: float(q) for s, q in zip(legal, p)}

    def option_distribution(self, battle, side: int) -> dict:
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return {}
        if len(req.actions) == 1:
            return {req.actions[0]: 1.0}
        probs = self._slot_probs(battle, side)
        out = {}
        for a in req.actions:
            s = action_slot(a)
            if s is not None and s in probs:
                out[a] = probs[s]
        total = sum(out.values())
        return {a: p / total for a, p in out.items()} if total > 0 else {}

    def __call__(self, battle, side: int, step=None):
        dist = self.option_distribution(battle, side)
        if not dist:
            self.fallbacks += 1
            return self.fallback(battle, side) if self.fallback else None
        return max(dist, key=dist.get)
