"""Step 3: record the opponent's decisions, from what the opponent itself could see, for the learned opponent model.

A recorder wraps any house bot (battle_bot.h2h.make_bot spec) and plays exactly like it. Each time it is asked to
move, it first records the opponent's previous decision:
    num, ids, glob   encode_state of the opponent's own view: a guessed world (determinize.py) in which everything
                     the opponent had not seen about us is re-drawn, so the features carry nothing it did not know
    mask             the opponent's legal action slots (state_features.N_SLOTS = 12: moves 0-3, Struggle, recharge,
                     switch to team position 0-5)
    label            the slot it chose (read from battle.action_log)
    greedy, maxdamage   the slots Greedy / MaxDamage would have chosen there (agreement baselines)
    hist             the last HIST public actions of the game: (who, kind, id, turn), who 0 = the opponent itself
plus source, game id, decision index, turn, side and request kind. Decisions the house never sees (the opponent's
forced replacements while we wait) are not recorded.

Spec: record@source=NAME[,out=DIR]:<house spec>, e.g. record@source=kakuna:greedy or
      record@source=style7:search_fast. Output: DIR (default $RARECANDY_OPP_LOG)/NAME.<pid>.rec: one compressed record
per decision, appended as it happens (safe to stop at any time). read_dir() / read_rows() load them.
"""
from __future__ import annotations

import glob
import os
import pickle
import random
import re
import math
import struct
import sys
import threading
import uuid
import zlib
from typing import Iterator

import numpy as np

from engine import observe
from engine.observe import public_move_id
from heuristics.score import score_legal_actions

from .adaptive import match_action
from .determinize import determinize
from .spec_split import split_spec
from .state_features import N_SLOTS, action_slot, encode_state, legal_mask

FORMAT_VERSION = 1
HIST = 12
SEED_MOD = 2_147_483_647
LOG_ENV = "RARECANDY_OPP_LOG"
_LOCK = threading.Lock()                 # the façade's house runs several games in threads of one process
_NAME = re.compile(r"[A-Za-z0-9_\-]+")


def parse_spec(spec: str) -> tuple[str, dict, str]:
    """'record@source=NAME[,out=DIR]:<house spec>' -> (source, options, house spec)."""
    head, sep, inner = split_spec(spec)
    name, _, opts_text = head.partition("@")
    if name.strip() != "record" or not sep or not inner:
        raise ValueError(f"{spec!r}: use record@source=NAME[,out=DIR]:<house spec>")
    opts: dict[str, str] = {}
    for part in filter(None, (x.strip() for x in opts_text.split(","))):
        key, eq, val = part.partition("=")
        if not eq or key.strip() not in ("source", "out", "opp", "prior"):
            raise ValueError(f"{spec!r}: bad option {part!r} (source=NAME, out=DIR, opp=CKPT, prior=CKPT)")
        opts[key.strip()] = val.strip()
    source = opts.get("source", "")
    if not _NAME.fullmatch(source):
        raise ValueError(f"{spec!r}: source=NAME is required (letters, digits, _ or -)")
    return source, opts, inner


def out_dir(opts: dict) -> str:
    d = opts.get("out") or os.environ.get(LOG_ENV, "")
    return os.path.expanduser(d) if d else ""


def public_features(battle, side: int, rng: random.Random):
    """encode_state from ``side``'s own view: what it has not seen about the other side is re-drawn."""
    world = determinize(battle, side, rng, keep="none")
    return encode_state(world, side)


def public_history(battle, side: int, k: int = HIST) -> list[tuple]:
    """The last k public actions of the game: (who, kind, id, turn); who 0 = ``side``, 1 = the other side."""
    out = []
    for e in battle.action_log:
        if len(e) < 4 or e[0] not in ("move", "switch"):
            continue
        who = 0 if e[2] == side else 1
        if e[0] == "switch":
            try:
                name = battle.sides[e[2]].team[e[3]].species.id
            except (IndexError, AttributeError, TypeError):
                name = str(e[3])
        else:
            name = public_move_id(battle.dex, str(e[3]))      # a typed Hidden Power shows as the generic move
        out.append((who, e[0], name, int(e[1])))
    return out[-k:]


def heuristic_slot(battle, side: int, req, mode: str) -> int | None:
    """The slot the heuristic ``mode`` would choose for ``side`` (from its own observation)."""
    scored = score_legal_actions(observe(battle, side), req, battle.dex, mode=mode, rules=battle.rules)
    if not scored:
        return None
    return action_slot(max(scored, key=lambda t: t[1])[0])


def write_row(path: str, row: dict) -> None:
    blob = zlib.compress(pickle.dumps(row, protocol=4), 3)
    with _LOCK:
        with open(path, "ab") as f:
            f.write(struct.pack("<I", len(blob)) + blob)


def read_rows(path: str) -> Iterator[dict]:
    """Every complete record of one .rec file (a record cut by a crash at the end is skipped)."""
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    while pos + 4 <= len(data):
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if pos + n > len(data):
            break
        try:
            yield pickle.loads(zlib.decompress(data[pos:pos + n]))
        except Exception:
            break
        pos += n


def read_dir(path) -> Iterator[dict]:
    for f in sorted(glob.glob(os.path.join(glob.escape(os.path.expanduser(str(path))), "*.rec"))):
        yield from read_rows(f)


class RecordingBot:
    """policy(battle, side, step): plays like ``inner`` and records the opponent's decisions (one object per game;
    it starts a new game record when the battle changes)."""

    def __init__(self, source: str, inner, path: str, seed: int, opp_model=None, prior=None):
        self.source, self.inner, self.path, self.seed = source, inner, path, int(seed)
        self.opp_model, self.prior = opp_model, prior          # optional: scored at each recorded decision
        self._battle_id = None
        self.errors = 0
        self.reset()

    def reset(self) -> None:
        self.game = uuid.uuid4().hex[:12]
        self.idx, self.snap, self.snap_log, self.last_turn = 0, None, 0, -1

    def __call__(self, battle, side: int, step: int):
        if id(battle) != self._battle_id or battle.turn < self.last_turn:
            self.reset()
            self._battle_id = id(battle)
        self.last_turn = battle.turn
        try:
            self._record(battle, side)
            oreq = battle.request(1 - side)       # remember the position the opponent decides in now
            self.snap = battle.clone() if oreq.kind not in ("wait", "end") and len(oreq.actions) > 1 else None
            self.snap_log = len(battle.action_log)
        except Exception as exc:                  # recording must never change or stop the game
            self.snap = None
            self.errors += 1
            if self.errors <= 3:
                print(f"[record {self.source}] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return self.inner(battle, side, step)

    def _model_logp(self, snap, opp: int) -> dict:
        """Both models' log-probabilities over the 12 action slots of this decision (NaN off the legal slots)."""
        out = {}
        if self.opp_model is not None:
            rng = random.Random((self.seed * 1_000_003 + self.idx * 7919 + 29) % SEED_MOD)
            dist = self.opp_model.distributions([(snap, opp)], rng)[0]
            out["opp_logp"] = _slot_logp({action_slot(a): float(p) for a, p in dist.items()
                                          if action_slot(a) is not None})
        if self.prior is not None:
            logits = self.prior._logits(snap, opp)
            by_slot = {}
            for cls, act in self.prior._legal_classes(snap, opp).items():
                slot = action_slot(act)
                if slot is not None:
                    by_slot[slot] = float(logits[cls])
            out["prior_logp"] = _slot_logp_from_logits(by_slot)
        return out

    def _record(self, battle, side: int) -> None:
        snap, self.snap = self.snap, None
        if snap is None:
            return
        opp = 1 - side
        entry = next((e for e in battle.action_log[self.snap_log:]
                      if len(e) >= 4 and e[0] in ("move", "switch") and e[2] == opp), None)
        if entry is None:
            return                                # asleep, flinched, ...: the choice left no trace
        action = match_action(snap, opp, entry)
        slot = action_slot(action) if action is not None else None
        if slot is None:
            return
        mask = legal_mask(snap, opp)
        if not mask[slot]:
            return
        rng = random.Random((self.seed * 1_000_003 + self.idx * 7919 + 17) % SEED_MOD)
        num, ids, glob_ = public_features(snap, opp, rng)
        req = snap.request(opp)
        row = {"v": FORMAT_VERSION, "source": self.source, "game": self.game, "idx": self.idx,
               "turn": int(snap.turn), "side": opp, "kind": req.kind,
               "num": num.astype(np.float16), "ids": ids.astype(np.int32), "glob": glob_.astype(np.float32),
               "mask": mask, "label": int(slot),
               "greedy": heuristic_slot(snap, opp, req, "greedy"),
               "maxdamage": heuristic_slot(snap, opp, req, "maxdamage"),
               "hist": public_history(snap, opp)}
        if self.opp_model is not None or self.prior is not None:
            row.update(self._model_logp(snap, opp))
        write_row(self.path, row)
        self.idx += 1


def _slot_logp(p_by_slot: dict) -> list:
    """log of the probabilities over the legal slots, renormalised over them; NaN for every other slot."""
    out = [float("nan")] * N_SLOTS
    total = sum(p_by_slot.values())
    if total <= 0:
        return out
    for slot, p in p_by_slot.items():
        out[slot] = math.log(max(p, 1e-12) / total)
    return out


def _slot_logp_from_logits(logit_by_slot: dict) -> list:
    """log-softmax over the legal slots of a model's logits (the replay prior's class logits, per legal slot)."""
    out = [float("nan")] * N_SLOTS
    if not logit_by_slot:
        return out
    top = max(logit_by_slot.values())
    lse = top + math.log(sum(math.exp(v - top) for v in logit_by_slot.values()))
    for slot, v in logit_by_slot.items():
        out[slot] = v - lse
    return out


def make_recorder(spec: str, dex, rules, seed: int) -> RecordingBot:
    from battle_bot.h2h import make_bot
    source, opts, inner = parse_spec(spec)
    d = out_dir(opts)
    if not d:
        raise ValueError(f"{spec!r}: set {LOG_ENV} or out=DIR")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{source}.{os.getpid()}.rec")
    opp_model = prior = None
    if opts.get("opp"):
        from battle_bot.opp_model import OpponentModel
        opp_model = OpponentModel(opts["opp"])
    if opts.get("prior"):
        from battle_bot.replay_prior import ReplayPrior
        prior = ReplayPrior(opts["prior"])
    return RecordingBot(source, make_bot(inner, dex, rules, seed), path, seed, opp_model=opp_model, prior=prior)