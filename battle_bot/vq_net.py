"""The RL value / Q network: a full-information position evaluator for the search. Needs PyTorch.

V(s): the chance that ``me`` wins from s, reported in [-1, 1] as 2p - 1 (like the HP rule and search.leaf_value).
Q(s, a): the value of action slot a: the oracle's "this action, then Greedy" (oracle.py).

Architecture: one shared Pokemon encoder (numbers + species / ability / item / move embeddings) for all 12 Pokemon; our and
their active Pokemon, the mean and max of each bench, and the mechanics / field / rules block feed a trunk MLP -> V head.
The Q head scores each move slot from that move's own numbers and each switch slot from that team member's embedding.
``id_dropout`` (training only) blanks random ids, so the network cannot recognise a game by its species and memorise it.
``mech`` (Phase A ablation): which part of the two mechanics blocks the network reads - "full", "nobench" (without the
switch-in numbers) or "none". The dropped part is masked inside forward(), so training data needs no re-encoding, and
VQEvaluator encodes positions without computing it (the cheaper encoder).
Training: train_vq.py. Inference: ``VQEvaluator`` (batched, CPU by default).
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # Windows + Anaconda: MKL numpy / PyTorch OpenMP clash

import numpy as np
import torch
import torch.nn as nn

from .costs import COUNTS
from .mech import MECH_BENCH_START, MECH_DIM
from .oracle import decision_actions
from .state_features import (ACTIVE_COL, ENC_VERSION, GLOB_DIM, MAX_MOVES, MON_DIM, MOVE_DIM, MOVE_OFF, PRESENT_COL,
                             action_slot, encode_state, vocab_sizes)

ARCH_DEFAULTS = {"emb": 24, "mon_dim": 96, "hidden": 384, "dropout": 0.1, "id_dropout": 0.0, "mech": "full"}
MECH_MODES = ("full", "nobench", "none")


def glob_mask(mech: str) -> torch.Tensor:
    """1 for the global inputs the network reads, 0 for the dropped mechanics numbers."""
    if mech not in MECH_MODES:
        raise ValueError(f"mech {mech!r}: choose one of {MECH_MODES}")
    m = torch.ones(GLOB_DIM)
    if mech == "nobench":
        for base in (0, MECH_DIM):
            m[base + MECH_BENCH_START:base + MECH_DIM] = 0.0
    elif mech == "none":
        m[:2 * MECH_DIM] = 0.0
    return m


class VQNet(nn.Module):
    def __init__(self, emb: int = 24, mon_dim: int = 96, hidden: int = 384, dropout: float = 0.1,
                 id_dropout: float = 0.0, mech: str = "full") -> None:
        super().__init__()
        ns, nm, na, ni = vocab_sizes()
        self.id_dropout = id_dropout
        self.mech = mech
        self.config = {"emb": emb, "mon_dim": mon_dim, "hidden": hidden, "dropout": dropout, "id_dropout": id_dropout,
                       "mech": mech, "mon_in": MON_DIM, "glob": GLOB_DIM, "vocab": [ns, nm, na, ni],
                       "enc_version": ENC_VERSION}
        self.register_buffer("glob_mask", glob_mask(mech), persistent=False)   # not saved: old checkpoints still load
        self.species = nn.Embedding(ns + 1, emb, padding_idx=0)
        self.ability = nn.Embedding(na + 1, emb, padding_idx=0)
        self.item = nn.Embedding(ni + 1, emb, padding_idx=0)
        self.move = nn.Embedding(nm + 1, emb, padding_idx=0)
        self.mon = nn.Sequential(nn.Linear(MON_DIM + emb * (3 + MAX_MOVES), 2 * mon_dim), nn.ReLU(),
                                 nn.Linear(2 * mon_dim, mon_dim), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(6 * mon_dim + GLOB_DIM, hidden), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.v_head = nn.Linear(hidden, 1)
        self.q_move = nn.Sequential(nn.Linear(hidden + MOVE_DIM + emb, 128), nn.ReLU(), nn.Linear(128, 1))
        self.q_switch = nn.Sequential(nn.Linear(hidden + mon_dim, 128), nn.ReLU(), nn.Linear(128, 1))
        self.q_other = nn.Linear(hidden, 2)                     # Struggle, recharge

    @staticmethod
    def _pool(m: torch.Tensor, present: torch.Tensor, active: torch.Tensor) -> tuple[torch.Tensor, ...]:
        act = (m * active.unsqueeze(-1)).sum(1)
        w = present * (1.0 - active)                            # the bench
        cnt = w.sum(1, keepdim=True)
        mean = (m * w.unsqueeze(-1)).sum(1) / cnt.clamp(min=1.0)
        mx = m.masked_fill(w.unsqueeze(-1) == 0, -1e4).max(1).values
        mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
        return act, mean, mx

    def forward(self, mon_num: torch.Tensor, mon_ids: torch.Tensor, glob: torch.Tensor):
        """-> (V logit [B], Q in [-1, 1] [B, 12])."""
        if self.mech != "full":
            glob = glob * self.glob_mask
        ids = mon_ids.long()
        if self.training and self.id_dropout > 0:
            ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device) < self.id_dropout, 0)
        b = mon_num.shape[0]
        e = torch.cat([mon_num, self.species(ids[..., 0]), self.ability(ids[..., 1]), self.item(ids[..., 2]),
                       self.move(ids[..., 3:3 + MAX_MOVES]).flatten(-2)], dim=-1)
        m = self.mon(e)                                         # [B, 12, mon_dim]
        present, active = mon_num[..., PRESENT_COL], mon_num[..., ACTIVE_COL]
        a0, mean0, max0 = self._pool(m[:, :6], present[:, :6], active[:, :6])
        a1, mean1, max1 = self._pool(m[:, 6:], present[:, 6:], active[:, 6:])
        h = self.trunk(torch.cat([a0, a1, mean0, max0, mean1, max1, glob], dim=-1))
        v_logit = self.v_head(h).squeeze(-1)
        act = active[:, :6].unsqueeze(-1)
        act_num = (mon_num[:, :6] * act).sum(1)                 # our active Pokemon's numbers
        act_ids = (ids[:, :6, 3:3 + MAX_MOVES] * act.long()).sum(1)
        mv = act_num[:, MOVE_OFF:].reshape(b, MAX_MOVES, MOVE_DIM)
        q_moves = self.q_move(torch.cat([h.unsqueeze(1).expand(-1, MAX_MOVES, -1), mv, self.move(act_ids)],
                                        dim=-1)).squeeze(-1)
        q_switch = self.q_switch(torch.cat([h.unsqueeze(1).expand(-1, 6, -1), m[:, :6]], dim=-1)).squeeze(-1)
        q = torch.cat([q_moves, self.q_other(h), q_switch], dim=-1)
        return v_logit, torch.tanh(q)

    def save(self, path: str, meta: dict | None = None) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict(), "meta": meta or {}}, path)

    @classmethod
    def load(cls, path: str, map_location: str | None = None) -> "VQNet":
        ckpt = torch.load(path, map_location=map_location)
        cfg = ckpt["config"]
        expect = {"mon_in": MON_DIM, "glob": GLOB_DIM, "vocab": list(vocab_sizes()), "enc_version": ENC_VERSION}
        if {k: cfg.get(k) for k in expect} != expect:
            raise ValueError(f"{path} was trained with another feature layout ({cfg}); retrain it")
        net = cls(**{k: cfg.get(k, v) for k, v in ARCH_DEFAULTS.items()})
        net.load_state_dict(ckpt["state_dict"])
        return net


class VQEvaluator:
    """A trained network for inference on positions: ``values([(battle, me), ...])`` and ``best_action``."""

    def __init__(self, path: str, device: str = "cpu", threads: int = 1) -> None:
        torch.set_num_threads(threads)
        self.device = device
        self.net = VQNet.load(path, map_location=device).to(device).eval()
        self.mech = self.net.mech

    def forward(self, pairs: list) -> tuple[np.ndarray, np.ndarray]:
        COUNTS["encode"] += len(pairs)
        COUNTS["vq_batch"] += 1
        enc = [encode_state(b, me, mech=self.mech) for b, me in pairs]
        num = torch.from_numpy(np.stack([x[0] for x in enc])).to(self.device)
        ids = torch.from_numpy(np.stack([x[1] for x in enc])).to(self.device)
        glob = torch.from_numpy(np.stack([x[2] for x in enc])).to(self.device)
        with torch.no_grad():
            v_logit, q = self.net(num, ids, glob)
        return np.tanh(v_logit.cpu().numpy().astype(np.float64) / 2.0), q.cpu().numpy()

    def values(self, pairs: list) -> np.ndarray:
        return self.forward(pairs)[0] if pairs else np.zeros(0)

    def best_action(self, battle, side: int):
        acts = decision_actions(battle, side)
        _, q = self.forward([(battle, side)])
        best, best_v = acts[0], -np.inf
        for a in acts:
            s = action_slot(a)
            if s is not None and q[0, s] > best_v:
                best, best_v = a, q[0, s]
        return best