"""Team matchup network: P(team A beats team B | rules), for choosing teams (team_select.py).

Each member set (species, moves, item, ability, nature, EVs, a lead flag and the rules) is embedded by a shared MLP; a
team is the masked mean and max of its members, mixed with the rules by a second MLP (a permutation-invariant
"deep sets" encoder, except that the lead is marked). The win logit is antisymmetric by construction:

    logit(A, B) = [s(A) - s(B)] + [g(A, B) - g(B, A)] + mean(A)^T (K - K^T) mean(B)

a Bradley-Terry strength s, a learned interaction g, and a skew-symmetric bilinear term on the mean member
embeddings. So P(A beats B) + P(B beats A) = 1 and a team against itself is exactly 0.5. ``terms="strength"`` keeps
only s (the ablation). Trained with binary cross-entropy on game results (train_team.py).
"""

from __future__ import annotations

import torch
from torch import nn


class TeamNet(nn.Module):
    def __init__(self, n_species: int, n_moves: int, n_items: int, n_abilities: int, n_natures: int, rules_dim: int,
                 emb: int = 32, hidden: int = 128, dropout: float = 0.1, terms: str = "all"):
        super().__init__()
        self.config = dict(n_species=n_species, n_moves=n_moves, n_items=n_items, n_abilities=n_abilities,
                           n_natures=n_natures, rules_dim=rules_dim, emb=emb, hidden=hidden, dropout=dropout,
                           terms=terms)
        self.species = nn.Embedding(n_species, emb)
        self.moves = nn.Embedding(n_moves, emb, padding_idx=0)
        self.item = nn.Embedding(n_items, emb)
        self.ability = nn.Embedding(n_abilities, emb)
        self.nature = nn.Embedding(n_natures + 1, 8)
        d_in = 4 * emb + 8 + 6 + 1 + rules_dim
        self.member = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(hidden, hidden), nn.ReLU())
        self.team = nn.Sequential(nn.Linear(2 * hidden + rules_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.strength = nn.Linear(hidden, 1)
        self.inter = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.skew = nn.Parameter(torch.zeros(hidden, hidden))

    def encode(self, x: dict, rules: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Team vectors [B, hidden] and mean member embeddings [B, hidden] for a batch of encoded teams."""
        mask = x["mask"].float()                                           # [B, 6]
        b, m = mask.shape
        mv = x["moves"]                                                    # [B, 6, 4]
        mm = (mv > 0).float().unsqueeze(-1)
        moves = (self.moves(mv) * mm).sum(2) / mm.sum(2).clamp(min=1.0)
        lead = torch.zeros(b, m, 1, device=mask.device)
        lead[:, 0, 0] = 1.0
        r = rules.float()
        h = torch.cat([self.species(x["species"]), moves, self.item(x["item"]), self.ability(x["ability"]),
                       self.nature(x["nature"]), x["evs"].float(), lead,
                       r.unsqueeze(1).expand(b, m, r.shape[-1])], -1)
        h = self.member(h) * mask.unsqueeze(-1)                            # [B, 6, hidden]
        n = mask.sum(1, keepdim=True).clamp(min=1.0)
        mean = h.sum(1) / n
        mx = h.masked_fill(mask.unsqueeze(-1) == 0, -1e4).max(1).values
        return self.team(torch.cat([mean, mx, r], -1)), mean

    def _logit(self, ta, ua, tb, ub) -> torch.Tensor:
        out = (self.strength(ta) - self.strength(tb)).squeeze(-1)
        if self.config["terms"] == "all":
            out = out + (self.inter(torch.cat([ta, tb], -1)) - self.inter(torch.cat([tb, ta], -1))).squeeze(-1)
            out = out + ((ua @ (self.skew - self.skew.T)) * ub).sum(-1)
        return out

    def forward(self, a: dict, b: dict, rules: torch.Tensor) -> torch.Tensor:
        """Logits that team a[i] beats team b[i] under rules[i]."""
        ta, ua = self.encode(a, rules)
        tb, ub = self.encode(b, rules)
        return self._logit(ta, ua, tb, ub)

    def matrix(self, ta, ua, tb, ub) -> torch.Tensor:
        """Logits [N, M] for every pair of already-encoded teams (same rules)."""
        n, m = ta.shape[0], tb.shape[0]

        def rows(t):
            return t.unsqueeze(1).expand(n, m, t.shape[-1]).reshape(n * m, -1)

        def cols(t):
            return t.unsqueeze(0).expand(n, m, t.shape[-1]).reshape(n * m, -1)

        return self._logit(rows(ta), rows(ua), cols(tb), cols(ub)).view(n, m)

    def save(self, path: str) -> None:
        torch.save({"config": self.config, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "TeamNet":
        ck = torch.load(path, map_location=map_location)
        net = cls(**ck["config"])
        net.load_state_dict(ck["state"])
        return net