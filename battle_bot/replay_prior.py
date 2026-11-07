"""Learned prior and value from human replays (idea 1): one network, two heads.

The input is the masked public view (battle_bot/public_view.py; the same layout as the replay states, so training and
play see the same thing). Two outputs:

* policy: a distribution over action identities, where a move is its move id and a switch is the species switched to.
  Identities are used because a replay does not show which move slot or bench position a human chose. At play time each
  legal action is scored by its identity, so the output is a distribution over the bot's own legal options.
* value: the probability that the side whose view this is wins, trained on the game results. The search reads it as
  2p - 1 in (-1, 1), the scale of its other leaves (+1 = a win for the side being evaluated).

Trained by battle_bot/train_replay_prior.py on data/replays/gen3ou/states.jsonl.gz; used by the search through
``search:<preset>@prior=<ckpt>:<ckpt>`` (battle_bot/search.py dispatches on the checkpoint's ``kind``).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from engine import Dex
from engine.observe import PUBLIC_VOLATILES, public_move_id

from .public_view import masked_view, norm

KIND = "replay_prior"
SLOTS = 6                                             # team members per side
MOVE_SLOTS = 4
STATUSES = ("", "brn", "par", "slp", "frz", "psn", "tox")
BOOSTS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
WEATHERS = ("none", "raindance", "sunnyday", "sandstorm", "hail")
CONDITIONS = ("spikes", "reflect", "lightscreen", "safeguard", "mist", "tailwind")
VOLATILES = tuple(sorted(PUBLIC_VOLATILES))
# per team member, the dense features: present, active, fainted, hp, status one-hot, boosts, volatiles
N_DENSE = 3 + 1 + len(STATUSES) + len(BOOSTS) + len(VOLATILES)
N_GLOBAL = 1 + len(WEATHERS) + 2 * len(CONDITIONS) + 4     # turn, weather, conditions per side, team sizes


class Vocab:
    """Ids for the gen 3 engine's species, moves, abilities and items. 0 is unknown or padding."""

    def __init__(self, dex: Dex) -> None:
        self.species = sorted(dex.species)
        self.moves = sorted({public_move_id(dex, m) for m in dex.moves})
        self.abilities = sorted(dex.abilities)
        self.items = sorted(dex.items)
        self.sp_idx = {s: i + 1 for i, s in enumerate(self.species)}
        self.mv_idx = {m: i + 1 for i, m in enumerate(self.moves)}
        self.ab_idx = {a: i + 1 for i, a in enumerate(self.abilities)}
        self.it_idx = {i: k + 1 for k, i in enumerate(self.items)}
        self.n_moves = len(self.moves)
        self.n_species = len(self.species)
        self.n_classes = self.n_moves + self.n_species             # move classes, then species (switch) classes

    def to_dict(self) -> dict:
        return {"species": self.species, "moves": self.moves, "abilities": self.abilities, "items": self.items}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        v = cls.__new__(cls)
        v.species, v.moves, v.abilities, v.items = d["species"], d["moves"], d["abilities"], d["items"]
        v.sp_idx = {s: i + 1 for i, s in enumerate(v.species)}
        v.mv_idx = {m: i + 1 for i, m in enumerate(v.moves)}
        v.ab_idx = {a: i + 1 for i, a in enumerate(v.abilities)}
        v.it_idx = {i: k + 1 for k, i in enumerate(v.items)}
        v.n_moves, v.n_species = len(v.moves), len(v.species)
        v.n_classes = v.n_moves + v.n_species
        return v

    def move_class(self, move_name: str) -> int | None:
        i = self.mv_idx.get(norm(move_name))
        return None if i is None else i - 1

    def species_class(self, species_name: str) -> int | None:
        i = self.sp_idx.get(norm(species_name))
        return None if i is None else self.n_moves + i - 1


def encode(view: dict, me: int, vocab: Vocab) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One masked view, oriented to ``me`` (own side first): ids [2, SLOTS, 3 + MOVE_SLOTS], dense [2, SLOTS, N_DENSE],
    global [N_GLOBAL]. Ids: species, ability, item, then up to MOVE_SLOTS move ids. Used by the dataset and the play call."""
    ids = np.zeros((2, SLOTS, 3 + MOVE_SLOTS), np.int64)
    dense = np.zeros((2, SLOTS, N_DENSE), np.float32)
    order = [me, 1 - me]
    for row, si in enumerate(order):
        side = view["sides"][si]
        for j, m in enumerate(side["team"][:SLOTS]):
            ids[row, j, 0] = vocab.sp_idx.get(norm(m["species"]), 0)
            ids[row, j, 1] = vocab.ab_idx.get(norm(m["ability"]), 0) if m.get("ability") else 0
            ids[row, j, 2] = vocab.it_idx.get(norm(m["item"]), 0) if m.get("item") else 0
            for k, mv in enumerate(sorted(m.get("revealedMoves") or [])[:MOVE_SLOTS]):
                ids[row, j, 3 + k] = vocab.mv_idx.get(norm(mv), 0)
            f = dense[row, j]
            f[0] = 1.0                                             # present
            f[1] = 1.0 if m.get("active") else 0.0
            f[2] = 1.0 if m.get("fainted") else 0.0
            f[3] = float(m.get("hpPct", 0.0)) / 100.0
            st = m.get("status") or ""
            f[4 + (STATUSES.index(st) if st in STATUSES else 0)] = 1.0
            base = 4 + len(STATUSES)
            for b, name in enumerate(BOOSTS):
                f[base + b] = float((m.get("boosts") or {}).get(name, 0)) / 6.0
            base += len(BOOSTS)
            vols = set(m.get("volatiles") or [])
            for v, name in enumerate(VOLATILES):
                f[base + v] = 1.0 if name in vols else 0.0
    glob = np.zeros(N_GLOBAL, np.float32)
    glob[0] = float(view.get("turn", 0)) / 100.0
    w = view.get("weather") or "none"
    if w in WEATHERS:
        glob[1 + WEATHERS.index(w)] = 1.0
    base = 1 + len(WEATHERS)
    for row, si in enumerate(order):
        conds = set(view["sides"][si].get("conditions") or [])
        for c, name in enumerate(CONDITIONS):
            glob[base + row * len(CONDITIONS) + c] = 1.0 if name in conds else 0.0
    base += 2 * len(CONDITIONS)
    for row, si in enumerate(order):
        side = view["sides"][si]
        glob[base + 2 * row] = (side.get("teamSize") or 0) / 6.0
        glob[base + 2 * row + 1] = (side.get("revealedCount") or 0) / 6.0
    return ids, dense, glob


def allowed_table(vocab: Vocab, dex: Dex) -> np.ndarray:
    """[n_species + 1, n_classes] training mask indexed by the acting side's active species id (0 = unknown): every move
    is allowed (a human can use a move its species learns only through a pre-evolution or an event, so a learnset mask
    would hide real labels; at play time the choice is restricted to the legal options anyway), and every species except
    the active one (a switch cannot go to the Pokemon already in play)."""
    table = np.ones((vocab.n_species + 1, vocab.n_classes), bool)
    for sid, idx in vocab.sp_idx.items():
        sp = dex.species.get(sid)
        c = vocab.species_class(sp.id) if sp is not None else None
        if c is not None:
            table[idx, c] = False
    return table


class ReplayNet:
    """Built lazily so that importing this module does not need PyTorch."""

    @staticmethod
    def build(vocab: Vocab, emb: int = 24, hidden: int = 256, dropout: float = 0.1):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.sp = nn.Embedding(vocab.n_species + 1, emb, padding_idx=0)
                self.ab = nn.Embedding(len(vocab.abilities) + 1, 8, padding_idx=0)
                self.it = nn.Embedding(len(vocab.items) + 1, 8, padding_idx=0)
                self.mv = nn.Embedding(vocab.n_moves + 1, 16, padding_idx=0)
                slot_in = emb + 8 + 8 + 16 + N_DENSE
                self.slot = nn.Linear(slot_in, 64)
                self.trunk = nn.Sequential(nn.Linear(2 * SLOTS * 64 + N_GLOBAL, hidden), nn.ReLU(), nn.Dropout(dropout),
                                           nn.Linear(hidden, hidden), nn.ReLU())
                self.policy = nn.Linear(hidden, vocab.n_classes)
                self.value = nn.Linear(hidden, 1)

            def forward(self, ids, dense, glob):
                b = ids.shape[0]
                moves = self.mv(ids[..., 3:]).sum(-2)                    # [b, 2, SLOTS, 16]
                e = torch.cat([self.sp(ids[..., 0]), self.ab(ids[..., 1]), self.it(ids[..., 2]), moves, dense], -1)
                h = torch.relu(self.slot(e)) * dense[..., 0:1]           # empty slots contribute nothing
                z = self.trunk(torch.cat([h.reshape(b, -1), glob], -1))
                return self.policy(z), self.value(z).squeeze(-1)

        return Net()


def save(path: str | Path, net, vocab: Vocab, config: dict, meta: dict | None = None) -> None:
    import torch
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": KIND, "vocab": vocab.to_dict(), "config": config, "state": net.state_dict(),
                "meta": meta or {}}, path)


def load(path: str | Path):
    import torch
    ck = torch.load(path, map_location="cpu")
    if ck.get("kind") != KIND:
        raise ValueError(f"{path} is not a replay prior checkpoint")
    vocab = Vocab.from_dict(ck["vocab"])
    net = ReplayNet.build(vocab, **ck["config"])
    net.load_state_dict(ck["state"])
    return net.eval(), vocab


def is_replay_checkpoint(path: str | Path) -> bool:
    """True when the file is a replay prior checkpoint (cheap: reads only the header of the saved dict)."""
    import torch
    try:
        return torch.load(path, map_location="cpu").get("kind") == KIND
    except Exception:
        return False


# ----------------------------------------------------------------------------- play-time classes

class ReplayPrior:
    """The prior for the search: ``option_distribution`` (the distribution over our legal actions, used for candidates)
    and ``__call__`` (its most likely legal action, used as a rollout policy). Same interface as StudentPolicy."""

    def __init__(self, path: str, fallback=None) -> None:
        self.net, self.vocab = load(path)
        self.fallback = fallback
        self.fallbacks = 0

    def _logits(self, battle, side: int) -> np.ndarray:
        import torch
        ids, dense, glob = encode(masked_view(battle), side, self.vocab)
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(ids)[None], torch.from_numpy(dense)[None],
                                 torch.from_numpy(glob)[None])
        return logits[0].numpy()

    def _legal_classes(self, battle, side: int) -> dict:
        """{class: Action} for the legal actions of this decision (a switch is its species, a move its move id)."""
        req = battle.request(side)
        out: dict[int, Any] = {}
        team = battle.sides[side].team
        for a in req.actions:
            if a.kind == "move" and a.move_id:
                c = self.vocab.move_class(public_move_id(battle.dex, a.move_id))
            elif a.kind == "switch" and 0 <= a.index < len(team):
                c = self.vocab.species_class(team[a.index].species.id)
            else:
                c = None
            if c is not None:
                out.setdefault(c, a)
        return out

    def option_distribution(self, battle, side: int) -> dict:
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return {}
        if len(req.actions) == 1:
            return {req.actions[0]: 1.0}
        legal = self._legal_classes(battle, side)
        if not legal:
            return {}
        logits = self._logits(battle, side)
        classes = list(legal)
        scores = np.array([logits[c] for c in classes], np.float64)
        scores -= scores.max()
        p = np.exp(scores)
        p /= p.sum()
        return {legal[c]: float(q) for c, q in zip(classes, p)}

    def __call__(self, battle, side: int, step: int | None = None):
        dist = self.option_distribution(battle, side)
        if dist:
            return max(dist, key=dist.get)
        self.fallbacks += 1
        return self.fallback(battle, side) if self.fallback is not None else None


class ReplayValue:
    """The value for the search's leaves: ``values(pairs)`` in (-1, 1), +1 = a win for the side ``me`` (= 2p - 1),
    from the calibrated probability (the logit divided by the temperature fitted on the validation games)."""

    def __init__(self, path: str) -> None:
        import torch
        ck = torch.load(path, map_location="cpu")
        self.net, self.vocab = load(path)
        self.temperature = float(ck.get("meta", {}).get("value_temperature", 1.0)) or 1.0

    def values(self, pairs: list) -> np.ndarray:
        import torch
        if not pairs:
            return np.zeros(0)
        enc = [encode(masked_view(b), me, self.vocab) for b, me in pairs]
        ids = torch.from_numpy(np.stack([e[0] for e in enc]))
        dense = torch.from_numpy(np.stack([e[1] for e in enc]))
        glob = torch.from_numpy(np.stack([e[2] for e in enc]))
        with torch.no_grad():
            _, v = self.net(ids, dense, glob)
        return 2.0 * torch.sigmoid(v / self.temperature).numpy().astype(np.float64) - 1.0


# ----------------------------------------------------------------------------- training data

def in_pool(game: dict, dex: Dex, vocab: Vocab) -> bool:
    """Every species and move the game shows is in the engine's gen 3 pool (the bot's world)."""
    for side in game.get("leads", []):
        if vocab.sp_idx.get(norm(side["species"])) is None:
            return False
    for d in game["decisions"]:
        if d["kind"] == "move":
            if vocab.move_class(d["action"]) is None:
                return False
        elif vocab.species_class(d["action"]) is None:
            return False
        for name in (d.get("active"), d.get("foe")):
            if name and vocab.sp_idx.get(norm(name)) is None:
                return False
    return True


TRAIN, VAL, TEST = 0, 1, 2


def split_of(game_id: str) -> int:
    """Games are split by id: 80% training, 10% validation (early stopping, value temperature), 10% test (report only)."""
    h = int(hashlib.md5(str(game_id).encode()).hexdigest()[:8], 16) / 2 ** 32
    return TEST if h < 0.1 else VAL if h < 0.2 else TRAIN


def iter_samples(states_path: str | Path, dex: Dex, vocab: Vocab) -> Iterator[dict]:
    """One sample per decision of an in-pool game: the encoded view oriented to the acting side (compact dtypes), the
    acting side's active species id (its training mask is looked up from allowed_table), the action class and the
    side's result. Decisions whose action is outside the vocabulary are skipped."""
    with gzip.open(states_path, "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if "error" in g or not in_pool(g, dex, vocab):
                continue
            winner = g.get("winner")
            if winner not in (0, 1, "tie"):
                continue
            for d in g["decisions"]:
                me = d["side"]
                label = vocab.move_class(d["action"]) if d["kind"] == "move" else vocab.species_class(d["action"])
                if label is None:
                    continue
                view = d["state"]
                ids, dense, glob = encode(view, me, vocab)
                active = next((m["species"] for m in view["sides"][me]["team"] if m.get("active")), None)
                y = 0.5 if winner == "tie" else (1.0 if winner == me else 0.0)
                yield {"ids": ids.astype(np.int16), "dense": dense.astype(np.float16), "glob": glob.astype(np.float16),
                       "active": vocab.sp_idx.get(norm(active), 0) if active else 0, "label": label, "y": y,
                       "split": split_of(g["id"])}


def sample_arrays(states_path: str | Path, dex: Dex, vocab: Vocab, limit: int | None = None) -> dict[str, np.ndarray]:
    keys = ("ids", "dense", "glob", "active", "label", "y", "split")
    rows: dict[str, list] = {k: [] for k in keys}
    for n, s in enumerate(iter_samples(states_path, dex, vocab)):
        for k in keys:
            rows[k].append(s[k])
        if limit and n + 1 >= limit:
            break
    if not rows["y"]:
        raise SystemExit(f"no usable decisions in {states_path}")
    out = {k: np.stack(v) for k, v in rows.items() if k in ("ids", "dense", "glob")}
    out.update({k: np.asarray(rows[k], dtype=np.float32 if k == "y" else np.int64 if k != "split" else np.int8)
                for k in ("active", "label", "y", "split")})
    out["allowed"] = allowed_table(vocab, dex)                   # small: indexed by the active species id
    return out
