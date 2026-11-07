"""Train the replay prior and value (idea 1) on the human replay states.

    python -m battle_bot.train_replay_prior --states data/replays/gen3ou/states.jsonl.gz \\
        --out checkpoints/replay_prior_v1.pt --json runs/replay/train_v1.json

Loss: masked cross-entropy over the action identities (the move or species a human chose, among the classes that
decision could have used) plus binary cross-entropy of the side's result. Games are split by id: 80% training, 10%
validation (the best epoch by validation loss, and the temperature that calibrates the value on it) and 10% test (the
report only). The policy is compared with a baseline that picks the most frequent action for the same active species
(training games), and the value with a coin flip.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

LN2 = math.log(2.0)


def _split(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = data["split"]
    return np.flatnonzero(s == 0), np.flatnonzero(s == 1), np.flatnonzero(s == 2)


def baseline(data: dict, tr: np.ndarray, te: np.ndarray, n_classes: int) -> dict:
    """Most frequent allowed action per active species in the training games; a global fallback for unseen species."""
    sp = data["active"]
    label, table = data["label"], data["allowed"]
    glob = np.bincount(label[tr], minlength=n_classes).astype(np.float64)
    per: dict[int, np.ndarray] = {}
    for s in np.unique(sp[tr]):
        rows = tr[sp[tr] == s]
        per[int(s)] = np.bincount(label[rows], minlength=n_classes).astype(np.float64)
    top1, nll, n = 0, 0.0, len(te)
    for i in te:
        counts = per.get(int(sp[i]), glob) + 1e-3 * glob
        counts = np.where(table[sp[i]], counts, 0.0)
        probs = counts / max(counts.sum(), 1e-12)
        top1 += int(np.argmax(probs) == label[i])
        nll -= math.log(max(probs[label[i]], 1e-12))
    return {"top1": top1 / max(1, n), "nll": nll / max(1, n)}


def main(argv: list[str] | None = None) -> None:
    import torch
    import torch.nn.functional as F
    from engine import Dex
    from .replay_prior import Vocab, ReplayNet, sample_arrays, save

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--states", default="data/replays/gen3ou/states.jsonl.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--emb", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--limit", type=int, help="use at most this many decisions (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dex = Dex.load(3)
    vocab = Vocab(dex)
    t0 = time.time()
    data = sample_arrays(a.states, dex, vocab, limit=a.limit)
    tr, va, te = _split(data)
    print(f"{len(data['y'])} decisions ({len(tr)} training, {len(va)} validation, {len(te)} test) from {a.states}; "
          f"{vocab.n_classes} action classes; built in {time.time() - t0:.0f}s", flush=True)
    base = baseline(data, tr, te, vocab.n_classes)
    print(f"baseline (most frequent action per active species, test games): top-1 {100 * base['top1']:.1f}%, "
          f"policy log loss {base['nll']:.3f}", flush=True)

    # the arrays stay compact on the device; each batch is converted to the training dtypes as it is used
    T = {k: torch.as_tensor(data[k], device=a.device) for k in ("ids", "dense", "glob", "label", "active", "y")}
    table = torch.as_tensor(data["allowed"], device=a.device)

    def batch(j):
        return (T["ids"][j].long(), T["dense"][j].float(), T["glob"][j].float(), T["label"][j], T["y"][j],
                table[T["active"][j]])
    net = ReplayNet.build(vocab, emb=a.emb, hidden=a.hidden, dropout=a.dropout).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)

    def run(idx: np.ndarray, train: bool, temperature: float = 1.0) -> dict:
        net.train(train)
        tot = {"pol": 0.0, "val": 0.0, "top1": 0, "top3": 0, "vcorrect": 0, "brier": 0.0, "n": 0, "decided": 0}
        order = torch.as_tensor(np.random.permutation(idx) if train else idx, device=a.device)
        for i in range(0, len(order), a.batch):
            j = order[i:i + a.batch]
            ids, dense, glob, label, y, allowed = batch(j)
            logits, v = net(ids, dense, glob)
            logits = logits.masked_fill(~allowed, -1e9)
            pol = F.cross_entropy(logits, label, reduction="sum")
            val = F.binary_cross_entropy_with_logits(v / temperature, y, reduction="sum")
            loss = (pol + a.value_weight * val) / len(j)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                top = logits.topk(3, dim=1).indices
                tot["top1"] += int((top[:, 0] == label).sum())
                tot["top3"] += int((top == label[:, None]).any(1).sum())
                p = torch.sigmoid(v / temperature)
                dec = y != 0.5
                tot["vcorrect"] += int(((p > 0.5) == (y > 0.5))[dec].sum())
                tot["decided"] += int(dec.sum())
                tot["brier"] += float(((p - y) ** 2).sum())
                tot["pol"] += float(pol)
                tot["val"] += float(val)
                tot["n"] += len(j)
        n = max(1, tot["n"])
        return {"policy_nll": tot["pol"] / n, "value_loss": tot["val"] / n, "top1": tot["top1"] / n,
                "top3": tot["top3"] / n, "value_brier": tot["brier"] / n,
                "value_acc": tot["vcorrect"] / max(1, tot["decided"])}

    best, best_state, best_epoch, bad, log = float("inf"), None, 0, 0, []
    for ep in range(1, a.epochs + 1):
        t1 = time.time()
        tr_stats = run(tr, train=True)
        va_stats = run(va, train=False)
        loss = va_stats["policy_nll"] + a.value_weight * va_stats["value_loss"]
        log.append({"epoch": ep, "train": tr_stats, "validation": va_stats})
        print(f"  epoch {ep}: validation policy top-1 {100 * va_stats['top1']:.1f}% (top-3 "
              f"{100 * va_stats['top3']:.1f}%), NLL {va_stats['policy_nll']:.3f}; value loss {va_stats['value_loss']:.4f} "
              f"(acc {100 * va_stats['value_acc']:.1f}%) | {time.time() - t1:.0f}s", flush=True)
        if loss < best - 1e-5:
            best, best_epoch, bad = loss, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    # value calibration: one temperature on the validation games (the logit / T that minimises their log loss)
    with torch.no_grad():
        idx = torch.as_tensor(va, device=a.device)
        ids, dense, glob, _, y_va, _ = batch(idx)
        _, v_va = net(ids, dense, glob)
        dec = y_va != 0.5
        grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 61))
        losses = [float(F.binary_cross_entropy_with_logits((v_va / t)[dec], y_va[dec])) for t in grid]
    temperature = float(grid[int(np.argmin(losses))])
    print(f"value temperature {temperature:.2f} (validation log loss {min(losses):.4f} calibrated, "
          f"{losses[int(np.argmin(np.abs(grid - 1.0)))]:.4f} uncalibrated)", flush=True)

    with torch.no_grad():
        final = run(te, train=False, temperature=temperature)
    final_report = {"policy_top1": final["top1"], "policy_top3": final["top3"], "policy_nll": final["policy_nll"],
                    "value_loss": final["value_loss"], "value_skill": 1.0 - final["value_loss"] / LN2,
                    "value_acc": final["value_acc"], "value_brier": final["value_brier"],
                    "value_temperature": temperature}
    print(f"best epoch {best_epoch}, test games: policy top-1 {100 * final['top1']:.1f}% (baseline "
          f"{100 * base['top1']:.1f}%), policy NLL {final['policy_nll']:.3f} (baseline {base['nll']:.3f}); value skill "
          f"{100 * final_report['value_skill']:.2f}% (accuracy {100 * final['value_acc']:.1f}%)", flush=True)
    config = {"emb": a.emb, "hidden": a.hidden, "dropout": a.dropout}
    save(a.out, net, vocab, config, meta={"best_epoch": best_epoch, "decisions": int(len(data["y"])),
                                          "test_decisions": int(len(te)), "value_temperature": temperature,
                                          "final": final_report, "baseline": base})
    print(f"saved {a.out}", flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"args": vars(a), "best_epoch": best_epoch, "final": final_report,
                                            "baseline": base, "log": log}, indent=1))


if __name__ == "__main__":
    main()
