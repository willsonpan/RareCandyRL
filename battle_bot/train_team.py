"""Train the team matchup network on team games (team_data.py) and report held-out quality.

    python -m battle_bot.train_team --data data/team/v1 --out checkpoints/team_v1.pt --json runs/team/train_v1.json

Games are split by key (10% held out). The loss is binary cross-entropy on the result for team A (ties 0.5). The
report compares with a coin flip (log loss ln 2 = 0.6931): skill = 1 - loss / ln 2, the share of the coin flip's
log loss the model removes. Game results are noisy, so a few percent of skill can still pick much better teams.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .infer_data import natures, sizes
from .team_data import INT_KEYS, TEAM_KEYS, load
from .team_net import TeamNet

LN2 = math.log(2.0)
STRONG_SEED_FROM = 23_000_000        # team_data.py: v2 strong-pilot games use seeds 23,000,000+; v1 uses 22,000,000+


def held_out_mask(seeds: np.ndarray, frac: float) -> np.ndarray:
    h = (seeds.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)
    return (h.astype(np.float64) / 2 ** 32) < frac


def to_tensors(data: dict, device) -> dict[str, torch.Tensor]:
    t = {}
    for s in "ab":
        for k in TEAM_KEYS:
            t[f"{s}_{k}"] = torch.as_tensor(data[f"{s}_{k}"].astype(np.int64 if k in INT_KEYS else np.float32),
                                            device=device)
    t["rules"] = torch.as_tensor(data["rules"].astype(np.float32), device=device)
    t["y"] = torch.as_tensor(data["y"].astype(np.float32), device=device)
    return t


def side(t: dict, s: str, idx) -> dict:
    return {k: t[f"{s}_{k}"][idx] for k in TEAM_KEYS}


def evaluate(net: TeamNet, t: dict, idx: torch.Tensor, bs: int = 4096) -> dict:
    net.eval()
    tot = {"loss": 0.0, "brier": 0.0, "correct": 0.0, "decided": 0.0, "n": 0}
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            logit = net(side(t, "a", j), side(t, "b", j), t["rules"][j])
            y = t["y"][j]
            p = torch.sigmoid(logit)
            tot["loss"] += float(F.binary_cross_entropy_with_logits(logit, y, reduction="sum"))
            tot["brier"] += float(((p - y) ** 2).sum())
            dec = y != 0.5
            tot["correct"] += float(((p > 0.5) == (y > 0.5))[dec].sum())
            tot["decided"] += float(dec.sum())
            tot["n"] += len(j)
    n = max(1, tot["n"])
    loss = tot["loss"] / n
    return {"loss": loss, "skill": 1.0 - loss / LN2, "acc": tot["correct"] / max(1.0, tot["decided"]),
            "brier": tot["brier"] / n, "n": tot["n"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--terms", choices=("all", "strength"), default="all")
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    data = load(a.data)
    out = held_out_mask(data["seed"], a.holdout)
    val = out & (data["seed"] % 2 == 0)          # early stopping picks the epoch here ...
    held = out & ~val                            # ... and every reported number comes from these games only
    t = to_tensors(data, a.device)
    tr = torch.as_tensor(np.flatnonzero(~out), device=a.device)
    va = torch.as_tensor(np.flatnonzero(val), device=a.device)
    te = torch.as_tensor(np.flatnonzero(held), device=a.device)
    sz = sizes()
    torch.manual_seed(a.seed)
    net = TeamNet(sz["species"], sz["moves"], sz["items"], sz["abilities"], len(natures()), data["rules"].shape[1],
                  emb=a.emb, hidden=a.hidden, dropout=a.dropout, terms=a.terms).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    print(f"{len(tr)} training / {len(va)} validation / {len(te)} held-out games, device {a.device}, terms {a.terms}, "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters; coin flip log loss {LN2:.4f}")
    best, best_state, best_epoch, bad, log = float("inf"), None, 0, 0, []
    for ep in range(1, a.epochs + 1):
        net.train()
        t0 = time.time()
        perm = tr[torch.randperm(len(tr), device=a.device)]
        run, cnt = 0.0, 0
        for i in range(0, len(perm), a.batch_size):
            j = perm[i:i + a.batch_size]
            loss = F.binary_cross_entropy_with_logits(net(side(t, "a", j), side(t, "b", j), t["rules"][j]), t["y"][j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += float(loss) * len(j)
            cnt += len(j)
        ev = evaluate(net, t, va)
        log.append({"epoch": ep, "train": run / cnt, **ev})
        print(f"  epoch {ep}: train {run / cnt:.4f} | validation {ev['loss']:.4f} (skill {100 * ev['skill']:.2f}%, "
              f"accuracy {100 * ev['acc']:.1f}%) | {time.time() - t0:.0f}s", flush=True)
        if ev["loss"] < best - 1e-5:
            best, best_state, best_epoch, bad = ev["loss"], copy.deepcopy(net.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(best_state)
    final = evaluate(net, t, te)
    per_gen = {}
    for g in sorted(set(data["gen"][held].tolist())):
        idx = torch.as_tensor(np.flatnonzero(held & (data["gen"] == g)), device=a.device)
        if len(idx):
            per_gen[int(g)] = evaluate(net, t, idx)
    print(f"best epoch {best_epoch}: held-out log loss {final['loss']:.4f} vs coin flip {LN2:.4f} "
          f"(skill {100 * final['skill']:.2f}%), accuracy {100 * final['acc']:.1f}% on decided games, "
          f"Brier {final['brier']:.4f}")
    for g, ev in per_gen.items():
        print(f"  gen {g} mechanics: {ev['n']} games, log loss {ev['loss']:.4f} (skill {100 * ev['skill']:.2f}%), "
              f"accuracy {100 * ev['acc']:.1f}%")
    # held-out games by source: Greedy-pilot games (seeds below STRONG_SEED_FROM) and strong-pilot games (v2 data)
    per_source = {}
    for name, sel in (("greedy_pilots", data["seed"] < STRONG_SEED_FROM), ("strong_pilots", data["seed"] >= STRONG_SEED_FROM)):
        idx = torch.as_tensor(np.flatnonzero(held & sel), device=a.device)
        if len(idx):
            per_source[name] = evaluate(net, t, idx)
            ev = per_source[name]
            print(f"  held-out {name}: {ev['n']} games, log loss {ev['loss']:.4f} (skill {100 * ev['skill']:.2f}%), "
                  f"accuracy {100 * ev['acc']:.1f}%")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    net.cpu().save(a.out)
    print(f"saved {a.out}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"args": vars(a), "best_epoch": best_epoch, "final": final,
                                            "per_gen": per_gen, "per_source": per_source, "log": log}, indent=1))


if __name__ == "__main__":
    main()