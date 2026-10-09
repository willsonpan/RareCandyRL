"""Learned position value: the part of the search that is trained by reinforcement learning.

The search plays each candidate move a few turns ahead and then has to judge the position it reached. Instead of a
fixed rule (our HP minus theirs), ``ValueModel`` estimates the chance that we win from here, learned from the
results of played games: every position of a game is labelled with how that game ended for the side to move
(Monte Carlo policy evaluation). Iterating - play games with the search using the current model, refit the model
on those games - is policy iteration: a better judge makes the search play better, and the better search's games
teach the next judge (``train_value.py``).

A position is described by a few "ours minus theirs" numbers (``FEATURES``), computed straight from the battle state
(at the end of a rollout that is a guessed world, never the real hidden information). The model is a logistic
regression without intercept, so it is exactly antisymmetric: value(position, us) = -value(position, them).
No PyTorch needed; a model is a small JSON file.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine import Battle, observe

from .mech import MECH_DIM, mechanics_block

FEATURES = ("hp", "alive", "active_hp", "status", "active_disabled", "faster", "boosts", "hazards", "type_edge",
            "hp_endgame", "alive_endgame", "hp_alive")
STATUS_WEIGHT = {"slp": 1.0, "frz": 1.0, "par": 0.5, "tox": 0.6, "psn": 0.3, "brn": 0.4}


def _speed(p) -> float:
    s = float(p.stats.get("spe", 1))
    stage = p.boosts.get("spe", 0)
    s = s * (2 + stage) / 2 if stage >= 0 else s * 2 / (2 - stage)
    return s * (0.25 if p.status == "par" else 1.0)


def _best_edge(dex, attacker, defender) -> float:
    """Best type-effectiveness stage of the attacker's damaging moves against the defender (0 if none)."""
    best = None
    for ms in attacker.moves:
        mv = dex.move(ms.id)
        power = getattr(mv, "base_power", None) or getattr(mv, "basePower", 0) or 0
        if getattr(mv, "category", "Status") == "Status" or not power:
            continue
        e = dex.effectiveness(mv.type, defender.types)
        best = e if best is None else max(best, e)
    return float(best or 0)


def position_features(battle: Battle, me: int) -> np.ndarray:
    """``len(FEATURES)`` numbers, each "ours minus theirs" (so they flip sign with the point of view)."""
    us, them = battle.sides[me], battle.sides[1 - me]
    n = float(max(1, len(us.team), len(them.team)))

    def side(s):
        alive = [p for p in s.team if not p.fainted]
        return (alive, sum(p.hp / p.maxhp for p in alive if p.maxhp),
                sum(STATUS_WEIGHT.get(p.status or "", 0.0) for p in alive))

    a_us, hp_us, st_us = side(us)
    a_th, hp_th, st_th = side(them)
    x_us = us.active if us.active is not None and not us.active.fainted else None
    x_th = them.active if them.active is not None and not them.active.fainted else None
    active_hp = ((x_us.hp / x_us.maxhp) if x_us else 0.0) - ((x_th.hp / x_th.maxhp) if x_th else 0.0)
    disabled = float(bool(x_th and x_th.status in ("slp", "frz"))) - float(bool(x_us and x_us.status in ("slp", "frz")))
    faster = boosts = edge = 0.0
    if x_us and x_th:
        su, st = _speed(x_us), _speed(x_th)
        faster = 1.0 if su > st else (-1.0 if su < st else 0.0)
        keys = ("atk", "def", "spa", "spd", "spe")
        boosts = (sum(x_us.boosts.get(k, 0) for k in keys) - sum(x_th.boosts.get(k, 0) for k in keys)) / 6.0
        edge = (_best_edge(battle.dex, x_us, x_th) - _best_edge(battle.dex, x_th, x_us)) / 2.0

    def layers(s) -> float:
        c = s.conditions.get("spikes")
        return float((c or {}).get("layers", 1)) if c is not None else 0.0

    hp = (hp_us - hp_th) / n
    alive = (len(a_us) - len(a_th)) / n
    endgame = 1.0 - (len(a_us) + len(a_th)) / (2.0 * n)        # 0 at the start, -> 1 as Pokemon faint
    return np.array([hp, alive, active_hp, (st_th - st_us) / n, disabled, faster, boosts,
                     (layers(them) - layers(us)) / 3.0, edge, hp * endgame, alive * endgame, hp * abs(alive)],
                    dtype=np.float64)


# No BLAS / LAPACK below (no ``@``, ``np.dot``, ``np.linalg``): on Windows, Anaconda's MKL numpy and PyTorch each bring
# an OpenMP runtime, and a threaded numpy routine in a process that also loaded torch can abort ("OMP: Error #15").
# The model is 12 numbers, so element-wise numpy and plain Python are just as fast.

@dataclass
class ValueModel:
    weights: np.ndarray            # one per feature, applied to features / scale
    scale: np.ndarray

    def __post_init__(self) -> None:
        self._coef = (np.asarray(self.weights, dtype=np.float64) / np.asarray(self.scale, dtype=np.float64)).tolist()

    def value(self, x: np.ndarray) -> float:
        """Expected result in [-1, 1] (= 2 x win probability - 1)."""
        return math.tanh(0.5 * sum(c * float(v) for c, v in zip(self._coef, x)))

    def __call__(self, battle: Battle, me: int) -> float:
        return self.value(position_features(battle, me))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"features": list(FEATURES), "weights": self.weights.tolist(),
                                          "scale": self.scale.tolist()}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ValueModel":
        d = json.loads(Path(path).read_text())
        if tuple(d["features"]) != FEATURES:
            raise ValueError(f"{path} was trained on other features: {d['features']}")
        return cls(np.asarray(d["weights"], dtype=np.float64), np.asarray(d["scale"], dtype=np.float64))


def fit_value(x: np.ndarray, z: np.ndarray, l2: float = 1e-3, iters: int = 25,
              target: np.ndarray | None = None) -> ValueModel:
    """Logistic regression (Newton steps, L2) of the result z (+1 win / -1 loss; ties left out) on the features.
    ``target`` (values in [-1, 1], e.g. TD(lambda) targets) replaces the hard results as soft win-probability labels."""
    keep = z != 0
    x = x[keep]
    y = (z[keep] > 0).astype(np.float64) if target is None else ((np.asarray(target)[keep] + 1.0) / 2.0).clip(0.0, 1.0)
    scale = np.sqrt((x ** 2).mean(axis=0)) + 1e-6             # no centring: keeps the model antisymmetric
    xs = x / scale
    n, k = xs.shape
    w = np.zeros(k)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(xs * w).sum(axis=1)))
        g = (xs * (p - y)[:, None]).sum(axis=0) / n + l2 * w
        h = np.einsum("ni,nj->ij", xs * (p * (1 - p))[:, None], xs) / n + l2 * np.eye(k)   # einsum: no BLAS
        step = _solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return ValueModel(w, scale)


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a x = b by Gaussian elimination with partial pivoting (tiny systems; avoids LAPACK, see above)."""
    a, b = a.astype(np.float64).copy(), b.astype(np.float64).copy()
    n = len(b)
    for c in range(n):
        r = c + int(np.argmax(np.abs(a[c:, c])))
        if r != c:
            a[[c, r]], b[[c, r]] = a[[r, c]], b[[r, c]]
        for r2 in range(c + 1, n):
            f = a[r2, c] / a[c, c]
            if f:
                a[r2, c:] -= f * a[c, c:]
                b[r2] -= f * b[c]
    x = np.zeros(n)
    for c in range(n - 1, -1, -1):
        x[c] = (b[c] - (a[c, c + 1:] * x[c + 1:]).sum()) / a[c, c]
    return x


def log_loss(model: ValueModel, x: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """(log loss, accuracy) of the model's win probability against the results (ties left out)."""
    keep = z != 0
    p = np.array([(model.value(r) + 1) / 2 for r in x[keep]]).clip(1e-6, 1 - 1e-6)
    y = (z[keep] > 0)
    return float(-(y * np.log(p) + (~y) * np.log(1 - p)).mean()), float(((p > 0.5) == y).mean())



# ------------------------------------------------------------------------------------------------ neural judge
# The logistic model above sees twelve "ours minus theirs" numbers. The neural judge sees the same twelve plus each team's
# sorted HP fractions and the mechanics block (damage / KO / speed numbers of the current matchup and of every switch-in),
# and learns a non-linear value from them. It is trained by temporal-difference learning on the search's own games
# (train_value.py): a position's target mixes the game's real result with the judge's own later predictions, so the
# judge improves itself and, through the search, so does the play (approximate policy iteration).

RICH_DIM = len(FEATURES) + 12 + MECH_DIM


def rich_features(battle: Battle, me: int) -> np.ndarray:
    """``RICH_DIM`` numbers: the 12 position features, both teams' sorted HP fractions (fainted = 0), the mechanics block.
    Everything comes from ``me``'s own view (``engine.observe``), so a guessed world at the end of a rollout gives the
    numbers the bot could have seen."""
    def sorted_hp(team) -> list[float]:
        v = sorted((p.hp / p.maxhp if (not p.fainted and p.maxhp) else 0.0 for p in team), reverse=True)
        return (v + [0.0] * 6)[:6]

    mech = mechanics_block(observe(battle, me), battle.dex, battle.rules)
    return np.concatenate([position_features(battle, me), sorted_hp(battle.sides[me].team),
                           sorted_hp(battle.sides[1 - me].team), mech])


@dataclass
class NeuralValue:
    """Small MLP (standardised input -> ReLU layers -> one logit); value = tanh(logit / 2) = 2 x win probability - 1.
    ``layers``: list of (weights [in, out], bias [out]). The forward pass is element-wise numpy (no BLAS, see above), so
    the lobby needs no PyTorch to use it; training uses PyTorch (``fit_neural``)."""

    mean: np.ndarray
    scale: np.ndarray
    layers: list
    clip: float = 5.0                  # standardised inputs are clipped to +-clip (a few features have heavy tails)
    kind = "neural"

    def logit(self, x: np.ndarray) -> float:
        h = np.clip((np.asarray(x, dtype=np.float64) - self.mean) / self.scale, -self.clip, self.clip)
        for i, (w, b) in enumerate(self.layers):
            h = (h[:, None] * w).sum(axis=0) + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return float(h[0])

    def value(self, x: np.ndarray) -> float:
        return math.tanh(0.5 * self.logit(x))

    def __call__(self, battle: Battle, me: int) -> float:
        return self.value(rich_features(battle, me))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {"mean": self.mean, "scale": self.scale, "n_layers": np.array(len(self.layers)),
                  "rich_dim": np.array(RICH_DIM), "clip": np.array(self.clip)}
        for i, (w, b) in enumerate(self.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "NeuralValue":
        with np.load(path) as z:
            if int(z["rich_dim"]) != RICH_DIM:
                raise ValueError(f"{path} was trained on {int(z['rich_dim'])} features, value.py now gives {RICH_DIM}")
            n = int(z["n_layers"])
            return cls(z["mean"].astype(np.float64), z["scale"].astype(np.float64),
                       [(z[f"w{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(n)],
                       float(z["clip"]) if "clip" in z.files else 5.0)


def load_judge(path: str | Path) -> "ValueModel | NeuralValue":
    """The judge saved at ``path``: ``.json`` = logistic model, ``.npz`` = neural."""
    return NeuralValue.load(path) if str(path).endswith(".npz") else ValueModel.load(path)


def predict_array(model: "ValueModel | NeuralValue", x: np.ndarray) -> np.ndarray:
    """Values in [-1, 1] of many positions (training-time batch prediction)."""
    if isinstance(model, NeuralValue):
        import torch
        h = torch.from_numpy(np.clip((x - model.mean.astype(x.dtype)) / model.scale.astype(x.dtype), -model.clip,
                                     model.clip).astype(np.float32))
        with torch.no_grad():
            for i, (w, b) in enumerate(model.layers):
                h = h @ torch.from_numpy(w.astype(np.float32)) + torch.from_numpy(b.astype(np.float32))
                if i < len(model.layers) - 1:
                    h = torch.relu(h)
        return np.tanh(0.5 * h[:, 0].numpy().astype(np.float64))
    return np.array([model.value(r) for r in x])


def td_lambda_targets(v: np.ndarray, z: np.ndarray, game: np.ndarray, side: np.ndarray, lam: float) -> np.ndarray:
    """TD(lambda) value targets in [-1, 1] for every recorded position.

    Each side of each game is one trajectory (its decision points in order). The last decision is followed by the end of
    the game, so its target is the result ``z``; every earlier one mixes the next decision's predicted value ``v`` with the
    later targets: ``G_t = (1 - lam) * v[t+1] + lam * G[t+1]``. ``lam = 1`` is the plain Monte-Carlo result, ``lam = 0``
    bootstraps from the next prediction alone."""
    g = np.empty_like(z, dtype=np.float64)
    key = game.astype(np.int64) * 2 + side.astype(np.int64)
    order = np.argsort(key, kind="stable")                   # stable: each trajectory keeps its time order
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    for idx in np.split(order, cuts):
        target = float(z[idx[-1]])
        g[idx[-1]] = target
        for t in range(len(idx) - 2, -1, -1):
            target = (1.0 - lam) * float(v[idx[t + 1]]) + lam * target
            g[idx[t]] = target
    return g


def fit_neural(x: np.ndarray, target: np.ndarray, game: np.ndarray, *, hidden: tuple = (64, 32), epochs: int = 40,
               lr: float = 1e-3, weight_decay: float = 1e-3, dropout: float = 0.2, patience: int = 6, seed: int = 0,
               clip: float = 5.0, verbose: bool = False) -> NeuralValue:
    """Fit the MLP to win-probability targets ``(target + 1) / 2`` (cross-entropy, soft targets are fine). A tenth of the
    games is held out to stop training when it stops helping; the best epoch's weights are kept. Needs PyTorch."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) - 1)))
    games = np.unique(game)
    rng = np.random.default_rng(seed)
    val_games = set(rng.choice(games, size=max(1, len(games) // 10), replace=False).tolist()) if len(games) > 1 else set()
    is_val = np.array([g in val_games for g in game])
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-6
    xs = torch.from_numpy(np.clip((x - mean.astype(x.dtype)) / scale.astype(x.dtype), -clip, clip).astype(np.float32))
    ys = torch.from_numpy(((np.asarray(target) + 1.0) / 2.0).clip(0.0, 1.0).astype(np.float32))
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    if len(va) == 0:
        va = tr
    dims = [x.shape[1], *hidden]
    mods: list[nn.Module] = []
    for a, b in zip(dims[:-1], dims[1:]):
        mods += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
    net = nn.Sequential(*mods, nn.Linear(dims[-1], 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    best, best_state, stale = float("inf"), None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.from_numpy(rng.permutation(tr))
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            loss = bce(net(xs[b])[:, 0], ys[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(bce(net(xs[va])[:, 0], ys[va]))
        if verbose:
            print(f"  epoch {ep + 1}: held-out cross-entropy {vl:.4f}", flush=True)
        if vl < best - 1e-5:
            best, best_state, stale = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    linears = [m for m in net if isinstance(m, nn.Linear)]
    layers = [(m.weight.detach().numpy().T.astype(np.float64).copy(), m.bias.detach().numpy().astype(np.float64).copy())
              for m in linears]
    return NeuralValue(mean.astype(np.float64), scale.astype(np.float64), layers, clip)


def outcome_loss(v: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """(log loss, accuracy) of values in [-1, 1] read as win probabilities, against results z (ties left out)."""
    keep = z != 0
    p = ((np.asarray(v)[keep] + 1.0) / 2.0).clip(1e-6, 1 - 1e-6)
    y = z[keep] > 0
    return float(-(y * np.log(p) + (~y) * np.log(1 - p)).mean()), float(((p > 0.5) == y).mean())
