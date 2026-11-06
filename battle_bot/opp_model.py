"""The learned opponent model. Predicts a player's next action from what that player can see and the game so
far, for any playing style (it is never told who it is modelling: the style must be read from the behaviour).

Inputs (one decision, as battle_bot/opp_record.py records it):
    num [12, MON_DIM], ids [12, N_IDS], glob [GLOB_DIM]   encode_state of the player's own view (determinize.py)
    hist [HIST, 3]   the last HIST public actions: type (1 + 2 * who + is_switch; 0 = padding), id (move, or
                     n_moves + species for a switch), turns ago (1 + min(15, turn - its turn))
    mask [12]        legal action slots (state_features: moves 0-3, Struggle, recharge, switch to position 0-5)
    hints [12, 2]    (v3) per slot: Greedy would choose it, MaxDamage would choose it (from the player's own view)
    flags [K, 3]     (v5) the player's earlier decisions this game: (present, matched Greedy's choice, matched
                     MaxDamage's choice), oldest first, left-padded; summarised (agreement rates, how many, the last
                     two) into the context. Lets the model tell a heuristic-like player from a human-like one.
Network: each Pokemon row -> numbers + embeddings of species, ability, item and moves -> MLP; the history -> GRU;
context = [own team pooled, their team pooled, own active, their active, field/rules, history (, flags summary)]. Each
action slot is scored against the context from what it is: a move slot by the active Pokemon's move, a switch slot
by the Pokemon it brings in, Struggle and recharge by learned vectors, plus the slot's hints. Output: logits over the
12 slots, illegal ones masked.

OpponentModel(path).distributions([(battle, side), ...], rng, flags=None) scores many decisions in one batched call.
Older checkpoints (no hints, no flags) still load and run.
"""
from __future__ import annotations

import os
import random
import re
import time
from typing import Callable

import numpy as np
import torch
from torch import nn

from .opp_record import HIST, heuristic_slot, public_features, public_history, read_dir
from .spec_split import split_spec
from .state_features import (ACTIVE_COL, GLOB_DIM, MON_DIM, MOVE_DIM, MOVE_OFF, N_SLOTS, PRESENT_COL, RULES_DIM,
                             action_slot, legal_mask, vocab, vocab_sizes)

# Rule-blind variant (ceiling diagnostic): a checkpoint path ending in BLIND_SUFFIX is loaded with its rule-vector input
# replaced by the Gen 3 OU rule vector, so the model behaves as if the rules were Gen 3 OU. Only the rule slice of the
# glob is blinded; the mechanics block (damage, KO and speed numbers) is still computed under the true rules.
BLIND_SUFFIX = "#blind"


def split_blind(path: str) -> tuple[str, bool]:
    """'PATH#blind' -> (PATH, True); 'PATH' -> (PATH, False)."""
    if path.endswith(BLIND_SUFFIX):
        return path[: -len(BLIND_SUFFIX)], True
    return path, False


def blind_rules(glob: np.ndarray, blind_vec: np.ndarray) -> np.ndarray:
    """A copy of ``glob`` whose last ``len(blind_vec)`` entries (the rule vector) are ``blind_vec``."""
    out = np.array(glob, dtype=np.float32, copy=True)
    out[..., -len(blind_vec):] = blind_vec
    return out

_HEURISTIC = re.compile(r"greedy|maxdamage|random|eps\d+|greedy_r\d+")
HINT_MODES = ("greedy", "maxdamage")
FLAG_K = 12
FLAG_SUMMARY = 9


def source_group(source: str) -> str:
    """Report / weighting group of a source: heuristics, styles, heldout_styles, or the source itself (agents)."""
    if source.startswith("heldout_style"):
        return "heldout_styles"
    if source.startswith("heldout_"):
        return source
    if re.fullmatch(r"style\d+", source):
        return "styles"
    if _HEURISTIC.fullmatch(source):
        return "heuristics"
    return source


def encode_hist(hist, turn: int) -> np.ndarray:
    """[(who, kind, id, turn), ...] -> int array [HIST, 3], left-padded (the most recent action last)."""
    v = vocab()
    n_moves = len(v["moves"])
    out = np.zeros((HIST, 3), dtype=np.int64)
    items = list(hist)[-HIST:]
    off = HIST - len(items)
    for j, (who, kind, name, t) in enumerate(items):
        is_switch = kind == "switch"
        out[off + j, 0] = 1 + 2 * int(who) + int(is_switch)
        idx = v["species"].get(name, 0) if is_switch else v["moves"].get(name, 0)
        out[off + j, 1] = n_moves + idx if (is_switch and idx) else idx
        out[off + j, 2] = 1 + min(15, max(0, int(turn) - int(t)))
    return out


def hint_array(greedy: np.ndarray, maxdamage: np.ndarray) -> np.ndarray:
    """Slots chosen by Greedy / MaxDamage (-1 = none) -> float [n, 12, 2] one-hots."""
    n = len(greedy)
    h = np.zeros((n, N_SLOTS, 2), dtype=np.float32)
    rows = np.arange(n)
    for c, slots in enumerate((np.asarray(greedy), np.asarray(maxdamage))):
        ok = slots >= 0
        h[rows[ok], slots[ok], c] = 1.0
    return h


def flags_array(seq, k: int = FLAG_K) -> np.ndarray:
    """[(matched Greedy, matched MaxDamage), ...] (oldest first) -> float [k, 3] rows (present, greedy, maxdamage),
    left-padded with zeros."""
    out = np.zeros((k, 3), dtype=np.float32)
    items = list(seq or [])[-k:]
    off = k - len(items)
    for j, f in enumerate(items):
        out[off + j] = (1.0, float(f[-2]), float(f[-1]))
    return out


def compute_flags(data: dict, k: int = FLAG_K) -> np.ndarray:
    """flags [N, k, 3] for a dataset: each row sees its player's earlier decisions in the same game (rows of a game
    appear in decision order in the records)."""
    n = len(data["label"])
    out = np.zeros((n, k, 3), dtype=np.float32)
    prev: dict[str, list] = {}
    games, lab, g, m = data["game"], data["label"], data["greedy"], data["maxdamage"]
    for i in range(n):
        seq = prev.setdefault(str(games[i]), [])
        if seq:
            out[i] = flags_array(seq, k)
        seq.append((float(lab[i] == g[i]), float(lab[i] == m[i])))
        if len(seq) > k:
            del seq[0]
    return out


def _rec_bytes(path) -> int:
    import glob as _glob
    files = _glob.glob(os.path.join(_glob.escape(os.path.expanduser(str(path))), "*.rec"))
    return int(sum(os.path.getsize(f) for f in files))


def load_dataset(path, cache: str | None = None, log: Callable = print) -> dict:
    """All records under ``path`` as arrays. ``cache`` (.npz): reused while the .rec files are unchanged."""
    size = _rec_bytes(path)
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if int(z["rec_bytes"]) == size:
            log(f"dataset: cache {cache}")
            return {k: z[k] for k in z.files}
        log("dataset: records changed since the cache was written; rebuilding")
    t0 = time.time()
    cols: dict[str, list] = {k: [] for k in ("num", "ids", "glob", "mask", "label", "greedy", "maxdamage", "hist",
                                             "source", "game", "turn")}
    for r in read_dir(path):
        cols["num"].append(r["num"])
        cols["ids"].append(r["ids"])
        cols["glob"].append(r["glob"])
        cols["mask"].append(r["mask"])
        cols["label"].append(r["label"])
        cols["greedy"].append(-1 if r["greedy"] is None else r["greedy"])
        cols["maxdamage"].append(-1 if r["maxdamage"] is None else r["maxdamage"])
        cols["hist"].append(encode_hist(r["hist"], r["turn"]))
        cols["source"].append(r["source"])
        cols["game"].append(r["game"])
        cols["turn"].append(r["turn"])
    if not cols["label"]:
        raise SystemExit(f"no records under {path}")
    data = {"num": np.stack(cols["num"]).astype(np.float16), "ids": np.stack(cols["ids"]).astype(np.int32),
            "glob": np.stack(cols["glob"]).astype(np.float32), "mask": np.stack(cols["mask"]).astype(bool),
            "label": np.asarray(cols["label"], np.int64), "greedy": np.asarray(cols["greedy"], np.int64),
            "maxdamage": np.asarray(cols["maxdamage"], np.int64), "hist": np.stack(cols["hist"]).astype(np.int32),
            "source": np.asarray(cols["source"]), "game": np.asarray(cols["game"]),
            "turn": np.asarray(cols["turn"], np.int32), "rec_bytes": np.asarray(size, np.int64)}
    log(f"dataset: {len(data['label'])} decisions loaded in {time.time() - t0:.0f} s")
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        np.savez(cache, **data)
    return data


class OppNet(nn.Module):
    def __init__(self, n_species: int, n_moves: int, n_abil: int, n_items: int, d: int = 128, e: int = 16,
                 dropout: float = 0.0, hints: bool = False, flags: bool = False):
        super().__init__()
        self.config = dict(n_species=n_species, n_moves=n_moves, n_abil=n_abil, n_items=n_items, d=d, e=e,
                           dropout=dropout, hints=hints, flags=flags)
        self.sp = nn.Embedding(n_species + 1, e, padding_idx=0)
        self.ab = nn.Embedding(n_abil + 1, e, padding_idx=0)
        self.it = nn.Embedding(n_items + 1, e, padding_idx=0)
        self.mv = nn.Embedding(n_moves + 1, e, padding_idx=0)
        self.mon = nn.Sequential(nn.Linear(MON_DIM + 4 * e, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.glob = nn.Sequential(nn.Linear(GLOB_DIM, d), nn.ReLU())
        self.htype = nn.Embedding(5, 32, padding_idx=0)
        self.hid = nn.Embedding(n_moves + n_species + 1, 32, padding_idx=0)
        self.hdt = nn.Embedding(17, 32, padding_idx=0)
        self.gru = nn.GRU(32, d, batch_first=True)
        ctx_in = 6 * d + (FLAG_SUMMARY if flags else 0)
        self.ctx = nn.Sequential(nn.Dropout(dropout), nn.Linear(ctx_in, 2 * d), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(2 * d, d), nn.ReLU())
        self.move_feat = nn.Sequential(nn.Linear(MOVE_DIM + e, d), nn.ReLU())
        self.special = nn.Parameter(torch.zeros(2, d))               # Struggle, recharge
        self.score = nn.Sequential(nn.Linear(2 * d + (2 if hints else 0), d), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(d, 1))
        self.register_buffer("num_mean", torch.zeros(MON_DIM))
        self.register_buffer("num_std", torch.ones(MON_DIM))
        self.register_buffer("glob_mean", torch.zeros(GLOB_DIM))
        self.register_buffer("glob_std", torch.ones(GLOB_DIM))

    @property
    def uses_hints(self) -> bool:
        return bool(self.config.get("hints", False))

    @property
    def uses_flags(self) -> bool:
        return bool(self.config.get("flags", False))

    def set_norm(self, num: np.ndarray, glob: np.ndarray) -> None:
        n = num.reshape(-1, MON_DIM).astype(np.float64)
        g = glob.astype(np.float64)
        for buf, arr in ((self.num_mean, n.mean(0)), (self.num_std, n.std(0)), (self.glob_mean, g.mean(0)),
                         (self.glob_std, g.std(0))):
            buf.copy_(torch.tensor(arr, dtype=torch.float32))
        self.num_std.clamp_(min=1e-3)
        self.glob_std.clamp_(min=1e-3)

    @staticmethod
    def flag_summary(flags: torch.Tensor) -> torch.Tensor:
        """[B, K, 3] -> [B, 9]: Greedy / MaxDamage agreement rates, share of K seen, and the last two decisions."""
        pres = flags[..., 0]
        n = pres.sum(1).clamp(min=1.0)
        rate_g = (flags[..., 1] * pres).sum(1) / n
        rate_m = (flags[..., 2] * pres).sum(1) / n
        frac = pres.sum(1) / flags.shape[1]
        last = flags[:, -2:, :].reshape(flags.shape[0], 6)
        return torch.cat([rate_g[:, None], rate_m[:, None], frac[:, None], last], -1)

    def forward(self, num, ids, glob, hist, mask, hints=None, flags=None):
        B, d = num.shape[0], self.config["d"]
        act = (num[..., ACTIVE_COL] > 0.5).float()
        pres = (num[..., PRESENT_COL] > 0.5).float()
        x = ((num - self.num_mean) / self.num_std).clamp(-10, 10)
        g = self.glob(((glob - self.glob_mean) / self.glob_std).clamp(-10, 10))
        ids = ids.long()
        mon = self.mon(torch.cat([x, self.sp(ids[..., 0]), self.ab(ids[..., 1]), self.it(ids[..., 2]),
                                  self.mv(ids[..., 3:7]).mean(-2)], -1))                    # B, 12, d

        def pool(m, w):
            return (m * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0)

        own, opp = mon[:, :6], mon[:, 6:]
        own_act = (own * act[:, :6, None]).sum(1)
        opp_act = (opp * act[:, 6:, None]).sum(1)
        hist = hist.long()
        h = self.htype(hist[..., 0]) + self.hid(hist[..., 1]) + self.hdt(hist[..., 2])
        _, hn = self.gru(h)
        parts = [pool(own, pres[:, :6]), pool(opp, pres[:, 6:]), own_act, opp_act, g, hn[0]]
        if self.uses_flags:
            f = flags if flags is not None else torch.zeros(B, FLAG_K, 3, device=num.device)
            parts.append(self.flag_summary(f.float()))
        ctx = self.ctx(torch.cat(parts, -1))
        act_x = (x[:, :6] * act[:, :6, None]).sum(1)                                        # own active's row
        blocks = act_x[:, MOVE_OFF:MOVE_OFF + 4 * MOVE_DIM].reshape(B, 4, MOVE_DIM)
        act_ids = (ids[:, :6, 3:7] * act[:, :6, None].long()).sum(1)                        # B, 4 move ids
        moves = self.move_feat(torch.cat([blocks, self.mv(act_ids)], -1))
        slots = torch.cat([moves, self.special[None].expand(B, 2, d), own], 1)               # B, 12, d
        sparts = [ctx[:, None].expand(-1, N_SLOTS, -1), slots]
        if self.uses_hints:
            sparts.append(hints if hints is not None else torch.zeros(B, N_SLOTS, 2, device=num.device))
        logits = self.score(torch.cat(sparts, -1)).squeeze(-1)
        return logits.masked_fill(~mask, -1e9)


def new_net(d: int = 128, e: int = 16, dropout: float = 0.2, hints: bool = True, flags: bool = False) -> OppNet:
    n_species, n_moves, n_abil, n_items = vocab_sizes()
    return OppNet(n_species, n_moves, n_abil, n_items, d=d, e=e, dropout=dropout, hints=hints, flags=flags)


def batch_tensors(data: dict, idx: np.ndarray, device: str):
    flags = data.get("flags")
    f = torch.from_numpy(flags[idx]) if flags is not None else torch.zeros(len(idx), FLAG_K, 3)
    return (torch.from_numpy(data["num"][idx].astype(np.float32)).to(device),
            torch.from_numpy(data["ids"][idx]).to(device),
            torch.from_numpy(data["glob"][idx]).to(device),
            torch.from_numpy(data["hist"][idx]).to(device),
            torch.from_numpy(data["mask"][idx]).to(device),
            torch.from_numpy(hint_array(data["greedy"][idx], data["maxdamage"][idx])).to(device),
            f.to(device))


def predict(net: OppNet, data: dict, idx: np.ndarray, device: str = "cpu", batch: int = 4096) -> np.ndarray:
    """Probabilities [len(idx), 12]."""
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            out.append(torch.softmax(net(*batch_tensors(data, idx[s:s + batch], device)), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_SLOTS))


def weighted_nll(net: OppNet, data: dict, idx: np.ndarray, w: np.ndarray, device: str) -> float:
    p = predict(net, data, idx, device)
    ll = np.log(np.clip(p[np.arange(len(idx)), data["label"][idx]], 1e-9, None))
    return float(-(ll * w).sum() / w.sum())


def train_model(net: OppNet, data: dict, fit: np.ndarray, val: np.ndarray, w_fit: np.ndarray, w_val: np.ndarray,
                epochs: int = 30, patience: int = 3, batch: int = 512, lr: float = 1e-3, weight_decay: float = 1e-4,
                device: str = "cpu", seed: int = 0, log: Callable = print) -> OppNet:
    """Weighted cross-entropy on the actual action; early stopping on the validation games' weighted log-loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    wt = torch.tensor(w_fit, dtype=torch.float32)
    pos = {int(i): k for k, i in enumerate(fit)}
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        t0 = time.time()
        net.train()
        perm = rng.permutation(fit)
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            w = wt[[pos[int(i)] for i in idx]].to(device)
            y = torch.from_numpy(data["label"][idx]).to(device)
            logp = torch.log_softmax(net(*batch_tensors(data, idx, device)), -1)
            loss = -(logp.gather(1, y[:, None]).squeeze(1) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = weighted_nll(net, data, val, w_val, device) if len(val) else float(loss)
        star = v < best - 1e-4
        if star:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
        log(f"epoch {epoch + 1:2d}: validation log-loss {v:.4f}{' *' if star else ''} ({time.time() - t0:.0f} s)")
        if bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net


def save_model(net: OppNet, path: str, info: dict | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"config": net.config, "state_dict": net.state_dict(), "info": info or {}}, path)


def load_net(path: str) -> OppNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = OppNet(**ck["config"])                      # older configs: no dropout / hints / flags keys
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net


class OpponentModel:
    """Batched predictor: distributions([(battle, side), ...], rng, flags=None) -> [{action: p}, ...] over each side's
    legal actions ({} when the side has nothing to decide). Features (and hints) are built from each side's own view;
    ``flags``: that player's earlier decisions this game (v5 models), the same for every item. A calibrated checkpoint
    stores info["temperature"]: probabilities are softmax(logits / temperature)."""

    def __init__(self, path: str, rule_blind: bool = False):
        self.net = load_net(path)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.temperature = float((ck.get("info") or {}).get("temperature", 1.0))
        self.hints = self.net.uses_hints
        self.flags = self.net.uses_flags
        self.rule_blind = rule_blind
        from engine.rules import Rules
        self._blind_vec = np.asarray(Rules().vector(), dtype=np.float32)
        assert len(self._blind_vec) == RULES_DIM, "Gen 3 OU rule vector does not match RULES_DIM"
        self.feature_seconds = self.forward_seconds = 0.0

    def distributions(self, items, rng, flags=None) -> list[dict]:
        t0 = time.perf_counter()
        out: list[dict] = [{} for _ in items]
        rows, maps = [], []
        for k, (battle, side) in enumerate(items):
            req = battle.request(side)
            if req.kind in ("wait", "end") or not req.actions:
                continue
            slot_map = {}
            for a in req.actions:
                s = action_slot(a)
                if s is not None:
                    slot_map[s] = a
            if len(req.actions) == 1 or not slot_map:
                out[k] = {a: 1.0 / len(req.actions) for a in req.actions}
                continue
            num, ids, glob = public_features(battle, side, rng)
            if self.rule_blind:
                glob = blind_rules(glob, self._blind_vec)
            hint = np.zeros((N_SLOTS, 2), dtype=np.float32)
            if self.hints:
                for c, mode in enumerate(HINT_MODES):
                    s = heuristic_slot(battle, side, req, mode)
                    if s is not None:
                        hint[s, c] = 1.0
            rows.append((k, num, ids, glob, legal_mask(battle, side),
                         encode_hist(public_history(battle, side), battle.turn), hint))
            maps.append(slot_map)
        t1 = time.perf_counter()
        if rows:
            fl = np.repeat(flags_array(flags)[None], len(rows), 0)
            with torch.no_grad():
                logits = self.net(
                    torch.tensor(np.stack([r[1] for r in rows]), dtype=torch.float32),
                    torch.tensor(np.stack([r[2] for r in rows]).astype(np.int64)),
                    torch.tensor(np.stack([r[3] for r in rows]), dtype=torch.float32),
                    torch.tensor(np.stack([r[5] for r in rows])),
                    torch.tensor(np.stack([r[4] for r in rows])),
                    torch.tensor(np.stack([r[6] for r in rows])),
                    torch.tensor(fl))
                p = torch.softmax(logits / self.temperature, -1).numpy()
            for (k, *_), slot_map, probs in zip(rows, maps, p):
                total = sum(float(probs[s]) for s in slot_map) or 1.0
                out[k] = {a: float(probs[s]) / total for s, a in slot_map.items()}
        t2 = time.perf_counter()
        self.feature_seconds += t1 - t0
        self.forward_seconds += t2 - t1
        return out


def parse_learned_spec(spec: str) -> tuple[str, float]:
    """'learned[@temp=T]:PATH' -> (checkpoint path, temperature). temp 1 samples the model's distribution, 0 plays its
    most likely action, values in between sharpen it."""
    head, sep, path = split_spec(spec)
    name, _, opts = head.partition("@")
    if name.strip() != "learned" or not sep or not path.strip():
        raise ValueError(f"{spec!r}: use learned[@temp=T]:PATH")
    temp = 1.0
    for part in filter(None, (x.strip() for x in opts.split(","))):
        key, eq, val = part.partition("=")
        if key.strip() != "temp" or not eq:
            raise ValueError(f"{spec!r}: bad option {part!r} (temp=T)")
        temp = float(val)
    if temp < 0:
        raise ValueError(f"{spec!r}: temp must be >= 0")
    return os.path.expanduser(path.strip()), temp


class LearnedPlayer:
    """A player that plays by the learned opponent model, from what its own side can see (fair): a Kakuna-like
    stand-in for engine-speed screening. policy(battle, side, step) -> Action | None."""

    def __init__(self, path: str, temp: float, seed: int):
        from .search import learned_model
        self.model, self.temp, self.rng = learned_model(path), float(temp), random.Random(seed)

    def __call__(self, battle, side: int, step=None):
        req = battle.request(side)
        if req.kind in ("wait", "end") or not req.actions:
            return None
        if len(req.actions) == 1:
            return req.actions[0]
        dist = self.model.distributions([(battle, side)], self.rng)[0]
        if not dist:
            return self.rng.choice(list(req.actions))
        acts = list(dist)
        p = np.array([dist[a] for a in acts], dtype=np.float64)
        if self.temp == 0:
            return acts[int(p.argmax())]
        if self.temp != 1.0:
            p = np.power(np.clip(p, 1e-12, None), 1.0 / self.temp)
        p = p / p.sum()
        r, acc = self.rng.random(), 0.0
        for a, q in zip(acts, p):
            acc += float(q)
            if r < acc:
                return a
        return acts[-1]