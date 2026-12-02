"""I3, small test: fit a policy to the search's target distributions (battle_bot/selfplay.py rows).

    python scripts/selfplay_train.py --records runs/selfplay --out checkpoints/selfplay_policy.pt --epochs 3

The network is the opponent-model architecture (battle_bot/opp_model.py OppNet), trained with a soft cross-entropy
against each decision's search distribution, over the legal slots only. Games are held out by hash (about 10%) for
validation. The saved checkpoint plays through the learned spec: learned@temp=0:PATH (battle_bot/opp_model.py).
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battle_bot.opp_model import batch_tensors, encode_hist, new_net, save_model  # noqa: E402
from battle_bot.opp_record import read_dir  # noqa: E402
from battle_bot.state_features import N_SLOTS  # noqa: E402


def load(folder: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """Rows -> the arrays batch_tensors reads, the soft targets, and a validation flag per row."""
    cols: dict[str, list] = {k: [] for k in ("num", "ids", "glob", "hist", "mask", "greedy", "maxdamage")}
    targets, games = [], []
    for r in read_dir(folder):
        if r.get("kind") != "selfplay":
            continue
        cols["num"].append(np.asarray(r["num"], dtype=np.float32))
        cols["ids"].append(np.asarray(r["ids"], dtype=np.int64))
        cols["glob"].append(np.asarray(r["glob"], dtype=np.float32))
        cols["hist"].append(encode_hist(r["hist"], r["turn"]))
        cols["mask"].append(np.asarray(r["mask"], dtype=bool))
        hint = np.asarray(r["hint"])
        cols["greedy"].append(int(np.argmax(hint[:, 0])) if hint[:, 0].any() else -1)
        cols["maxdamage"].append(int(np.argmax(hint[:, 1])) if hint[:, 1].any() else -1)
        targets.append(np.asarray(r["target"], dtype=np.float32))
        games.append(r["game"])
    if not targets:
        raise SystemExit(f"no self-play rows in {folder}: run scripts/selfplay_collect.py first "
                         "(the Nov 29 records are in archive/cleanup_2026-11-29/runs/selfplay_records)")
    data = {k: np.stack(v) if k not in ("greedy", "maxdamage") else np.asarray(v, dtype=np.int64)
            for k, v in cols.items()}
    val = np.asarray([zlib.crc32(g.encode()) % 10 == 0 for g in games], dtype=bool)
    return data, np.stack(targets), val


def soft_ce(net, data, target, idx, device="cpu"):
    logits = net(*batch_tensors(data, idx, device))
    logp = torch.log_softmax(logits, dim=-1)
    t = torch.from_numpy(target[idx]).to(device)
    return -(t * logp).sum(-1)


def evaluate(net, data, target, idx, batch=4096) -> tuple[float, float]:
    net.eval()
    ce, top1 = [], []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            part = idx[s:s + batch]
            ce.append(soft_ce(net, data, target, part).numpy())
            logits = net(*batch_tensors(data, part, "cpu")).numpy()
            top1.append(logits.argmax(-1) == target[part].argmax(-1))
    return float(np.concatenate(ce).mean()), float(np.concatenate(top1).mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default="runs/selfplay")
    ap.add_argument("--out", default="checkpoints/selfplay_policy.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N rows (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 1)))
    torch.manual_seed(a.seed)
    t0 = time.time()
    data, target, val = load(a.records)
    if a.limit:
        keep = np.arange(min(a.limit, len(target)))
        data = {k: v[keep] for k, v in data.items()}
        target, val = target[keep], val[keep]
    tr, va = np.where(~val)[0], np.where(val)[0]
    print(f"rows {len(target)}: train {len(tr)}, validation {len(va)} (held-out games) in {time.time() - t0:.0f} s",
          flush=True)
    net = new_net(hints=True, flags=False)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    for epoch in range(1, a.epochs + 1):
        net.train()
        order = rng.permutation(tr)
        losses = []
        for s in range(0, len(order), a.batch):
            idx = order[s:s + a.batch]
            loss = soft_ce(net, data, target, idx).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        vce, vtop = evaluate(net, data, target, va)
        print(f"epoch {epoch}: train CE {np.mean(losses):.4f}, validation CE {vce:.4f}, "
              f"top-1 agreement with the search {100 * vtop:.1f}%", flush=True)
    info = {"kind": "selfplay_policy", "rows": int(len(target)), "epochs": a.epochs,
            "val_ce": vce, "val_top1": vtop, "temperature": 1.0}
    save_model(net, a.out, info)
    print(f"saved {a.out} ({time.time() - t0:.0f} s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
