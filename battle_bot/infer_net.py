"""Opponent-set inference network: what one side has seen of an opponent Pokemon -> its likely set.

Inputs (infer_data.py): species, the moves it has used, its revealed item / ability, the other opponent Pokemon seen
(mean of their species embeddings), and numeric public state with the rule vector. Body: a 2-layer MLP. Heads: a score
per move (its set's 4 moves), item, ability, nature, and an EV bin (0 / 4-99 / 100-199 / 200+) per stat.
Loss (``infer_loss``): binary cross-entropy on the moves (a set of four: each move is in it or not), cross-entropy on
item, ability, nature and each EV bin; labels of -1 (heads the rules switch off) are ignored.
"""

from __future__ import annotations

import torch
from torch import nn

LOSS_WEIGHTS = {"moves": 1.0, "item": 1.0, "ability": 0.5, "nature": 0.5, "ev": 0.5}


class InferNet(nn.Module):
    def __init__(self, n_species: int, n_moves: int, n_items: int, n_abilities: int, n_natures: int, num_dim: int,
                 emb: int = 32, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.config = dict(n_species=n_species, n_moves=n_moves, n_items=n_items, n_abilities=n_abilities,
                           n_natures=n_natures, num_dim=num_dim, emb=emb, hidden=hidden, dropout=dropout)
        self.sp = nn.Embedding(n_species, emb, padding_idx=0)
        self.mv = nn.Embedding(n_moves, emb, padding_idx=0)
        self.it = nn.Embedding(n_items, emb, padding_idx=0)
        self.ab = nn.Embedding(n_abilities, emb, padding_idx=0)
        self.body = nn.Sequential(nn.Linear(5 * emb + num_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.moves = nn.Linear(hidden, n_moves)
        self.item = nn.Linear(hidden, n_items)
        self.ability = nn.Linear(hidden, n_abilities)
        self.nature = nn.Linear(hidden, n_natures)
        self.ev = nn.Linear(hidden, 6 * 4)
        self.meta: dict = {}

    @staticmethod
    def _pool(e: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        m = (ids > 0).unsqueeze(-1).to(e.dtype)
        return (e * m).sum(1) / m.sum(1).clamp(min=1.0)

    def forward(self, species, rmoves, ritem, rability, mates, num) -> dict[str, torch.Tensor]:
        x = torch.cat([self.sp(species), self._pool(self.mv(rmoves), rmoves), self.it(ritem), self.ab(rability),
                       self._pool(self.sp(mates), mates), num], dim=1)
        h = self.body(x)
        return {"moves": self.moves(h), "item": self.item(h), "ability": self.ability(h), "nature": self.nature(h),
                "ev": self.ev(h).view(-1, 6, 4)}

    def save(self, path: str, meta: dict | None = None) -> None:
        torch.save({"config": self.config, "state": self.state_dict(), "meta": meta or {}}, path)

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "InferNet":
        ck = torch.load(path, map_location=map_location, weights_only=False)
        net = cls(**ck["config"])
        net.load_state_dict(ck["state"])
        net.meta = ck.get("meta", {})
        return net


def infer_loss(out: dict[str, torch.Tensor], y_moves, y_item, y_ability, y_nature, y_ev):
    """(weighted total, parts) of the multi-task loss; labels of -1 are ignored."""
    import torch.nn.functional as F
    zero = out["moves"].new_zeros(())
    tgt = torch.zeros_like(out["moves"])
    tgt.scatter_(1, y_moves.clamp(min=0).long(), 1.0)
    tgt[:, 0] = 0.0                                       # padding id
    parts = {"moves": F.binary_cross_entropy_with_logits(out["moves"], tgt, reduction="sum") / (4.0 * len(y_moves))}

    def ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, y.long(), ignore_index=-1) if bool((y >= 0).any()) else zero

    parts["item"] = ce(out["item"], y_item)
    parts["ability"] = ce(out["ability"], y_ability)
    parts["nature"] = ce(out["nature"], y_nature)
    parts["ev"] = ce(out["ev"].reshape(-1, 4), y_ev.reshape(-1))
    total = sum(LOSS_WEIGHTS[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}