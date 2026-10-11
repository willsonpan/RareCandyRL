"""Train the V/Q network (vq_net.py) on encoded data (rl_dataset.py) and, optionally, afterstates (afterstates.py).

    python -m battle_bot.train_vq --data data/rl/v1_enc --out checkpoints/vq_v1.pt --json runs/vq_v1.json
    python -m battle_bot.train_vq --data data/rl/v1_enc --afterstates data/rl/v1_aft --select as_regret ...
    python -m battle_bot.train_vq --data data/rl/v1_enc --curve 0.25,0.5,1 ...        # data curve
    python -m battle_bot.train_vq --summarize runs/vq_sweep                          # one line per saved run

Targets on positions: V on the game result (every row) and on the oracle value of Greedy's action (labelled rows); Q on
the oracle values of every labelled action, plus their differences from the position's mean.
Targets on afterstates (--afterstates): per action, the mean of V over its seeds -> the action's oracle value (--w-as),
and within a problem the actions' differences -> the oracle's differences (--w-as-rank): ranking sibling positions,
which is what the search asks of V. Each step adds --label-batch labelled rows and --as-positions afterstate problems.
Each epoch prints the validation loss by part and the key metrics; the epoch best by --select is kept.

Reported on the validation games (every --val-every-th shard), next to baselines:
    V log loss on the result, and the HP rule's (a 1-parameter logistic fit of it, as a fair baseline)
    V vs the oracle value of Greedy's action (mean squared error), and the HP rule's
    Q regret: oracle value of the best labelled action minus that of the Q head's choice, and Greedy's / random's
    afterstate regret: the same for "pick the action whose afterstates V values most", and for the HP rule, with the
        paired difference: QBench's v1 / v2 vs hp1 / hp2 comparison, offline, on the validation positions
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from . import afterstates, rl_dataset
from .state_features import hp_rule_rows

PARTS = ("z", "vo", "q", "adv")
NAN = float("nan")


def to_x(d: dict[str, np.ndarray], idx: np.ndarray, device: str) -> dict[str, Any]:
    import torch

    def t(key: str, dtype=torch.float32):
        return torch.from_numpy(np.ascontiguousarray(d[key][idx])).to(device=device, dtype=dtype)
    return {"mon_num": t("mon_num"), "mon_ids": t("mon_ids", torch.long), "glob": t("glob")}


def to_batch(d: dict[str, np.ndarray], idx: np.ndarray, device: str) -> dict[str, Any]:
    import torch
    b = to_x(d, idx, device)
    for key, dtype in (("z", torch.float32), ("legal", torch.bool), ("q", torch.float32), ("v_oracle", torch.float32)):
        b[key] = torch.from_numpy(np.ascontiguousarray(d[key][idx])).to(device=device, dtype=dtype)
    return b


def losses(net, b: dict[str, Any], w: tuple[float, float, float, float]):
    import torch
    import torch.nn.functional as F
    v_logit, q = net(b["mon_num"], b["mon_ids"], b["glob"])
    zero = v_logit.new_zeros(())
    lz = F.binary_cross_entropy_with_logits(v_logit, (b["z"] + 1.0) / 2.0)
    vo = b["v_oracle"]
    mv = torch.isfinite(vo)
    lvo = F.binary_cross_entropy_with_logits(v_logit[mv], ((vo[mv] + 1.0) / 2.0).clamp(0, 1)) if mv.any() else zero
    mq = torch.isfinite(b["q"]) & b["legal"]
    lq = ladv = zero
    if mq.any():
        mf = mq.float()
        qt = torch.where(mq, b["q"], torch.zeros_like(b["q"]))
        lq = (((q - qt) ** 2) * mf).sum() / mf.sum()
        cnt = mf.sum(1, keepdim=True).clamp(min=1.0)
        qc = q - (q * mf).sum(1, keepdim=True) / cnt
        tc = qt - (qt * mf).sum(1, keepdim=True) / cnt
        ladv = (((qc - tc) ** 2) * mf).sum() / mf.sum()
    total = w[0] * lz + w[1] * lvo + w[2] * lq + w[3] * ladv
    return total, {"z": lz.item(), "vo": lvo.item(), "q": lq.item(), "adv": ladv.item()}


def afterstate_losses(net, d: dict[str, np.ndarray], idx: np.ndarray, device: str):
    """(level loss, ranking loss) on the afterstate rows ``idx`` (whole problems)."""
    import torch
    x = to_x(d, idx, device)
    v_logit, _ = net(x["mon_num"], x["mon_ids"], x["glob"])
    fixed = torch.from_numpy(d["fixed"][idx].astype(np.float32)).to(device)
    pred = torch.where(torch.isfinite(fixed), fixed, torch.tanh(v_logit / 2))
    _, first, gi = np.unique(d["group"][idx], return_index=True, return_inverse=True)
    gi_t = torch.from_numpy(gi.reshape(-1).astype(np.int64)).to(device)
    n_groups = len(first)
    cnt = torch.bincount(gi_t, minlength=n_groups).float()
    gmean = torch.zeros(n_groups, device=device).index_add(0, gi_t, pred) / cnt
    tgt = torch.from_numpy(d["target"][idx][first].astype(np.float32)).to(device)
    _, pi = np.unique(d["pos"][idx][first], return_inverse=True)
    pi_t = torch.from_numpy(pi.reshape(-1).astype(np.int64)).to(device)
    n_pos = int(pi.max()) + 1
    pc = torch.bincount(pi_t, minlength=n_pos).float()
    pm = torch.zeros(n_pos, device=device).index_add(0, pi_t, gmean) / pc
    tm = torch.zeros(n_pos, device=device).index_add(0, pi_t, tgt) / pc
    level = ((gmean - tgt) ** 2).mean()
    rank = (((gmean - pm[pi_t]) - (tgt - tm[pi_t])) ** 2).mean()
    return level, rank


def val_parts(net, d: dict[str, np.ndarray], device: str, w, bs: int = 4096) -> tuple[float, dict[str, float]]:
    import torch
    net.eval()
    n = len(d["z"])
    tot, parts = 0.0, dict.fromkeys(PARTS, 0.0)
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = np.arange(i, min(n, i + bs))
            loss, pt = losses(net, to_batch(d, idx, device), w)
            tot += loss.item() * len(idx)
            for k in PARTS:
                parts[k] += pt[k] * len(idx)
    return tot / max(1, n), {k: v / max(1, n) for k, v in parts.items()}


def predict(net, d: dict[str, np.ndarray], device: str, bs: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    import torch
    net.eval()
    n = len(d["mon_num"])
    vs, qs = [], []
    with torch.no_grad():
        for i in range(0, n, bs):
            x = to_x(d, np.arange(i, min(n, i + bs)), device)
            v_logit, q = net(x["mon_num"], x["mon_ids"], x["glob"])
            vs.append(v_logit.cpu().numpy())
            qs.append(q.cpu().numpy())
    return np.concatenate(vs).astype(np.float64), np.concatenate(qs).astype(np.float64)


def fit_hp_slope(hp: np.ndarray, z: np.ndarray) -> float:
    """Slope a of p(win) = sigmoid(a x HP rule), fitted by Newton steps: the HP rule as a fair probabilistic baseline."""
    keep = z != 0
    x, y = hp[keep], (z[keep] > 0).astype(np.float64)
    a = 1.0
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-a * x))
        a -= float(np.mean((p - y) * x)) / (float(np.mean(p * (1 - p) * x * x)) + 1e-9)
    return a


def _log_loss(logit: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    keep = z != 0
    if not keep.any():
        return NAN, NAN
    p = np.clip(1.0 / (1.0 + np.exp(-logit[keep])), 1e-6, 1 - 1e-6)
    y = z[keep] > 0
    return float(-np.mean(y * np.log(p) + (~y) * np.log(1 - p))), float(np.mean((p > 0.5) == y))


def metrics(d: dict[str, np.ndarray], v_logit: np.ndarray, q: np.ndarray, hp_slope: float) -> dict[str, float]:
    z = d["z"].astype(np.float64)
    hp = hp_rule_rows(d["mon_num"])
    ll, acc = _log_loss(v_logit, z)
    ll_hp, acc_hp = _log_loss(hp_slope * hp, z)
    out = {"v_logloss": ll, "v_acc": acc, "hp_logloss": ll_hp, "hp_acc": acc_hp}
    vo = d["v_oracle"].astype(np.float64)
    mv = np.isfinite(vo)
    out["v_mse_oracle"] = float(np.mean((np.tanh(v_logit[mv] / 2) - vo[mv]) ** 2)) if mv.any() else NAN
    out["hp_mse_oracle"] = float(np.mean((np.tanh(hp_slope * hp[mv] / 2) - vo[mv]) ** 2)) if mv.any() else NAN
    qt = d["q"].astype(np.float64)
    lab = np.isfinite(qt).any(1)
    out["labelled"] = int(lab.sum())
    if lab.any():
        qt, ql, gs = qt[lab], q[lab], d["greedy_slot"][lab].astype(int)
        legal = np.isfinite(qt)
        best = np.nanmax(qt, axis=1)
        choice = np.where(legal, ql, -np.inf).argmax(1)
        r_q = best - qt[np.arange(len(qt)), choice]
        ok = gs >= 0
        r_g = best[ok] - qt[np.flatnonzero(ok), gs[ok]]
        out.update(q_regret=float(r_q.mean()), q_best=float(np.mean(r_q <= 1e-9)),
                   greedy_regret=float(r_g.mean()) if ok.any() else NAN,
                   greedy_best=float(np.mean(r_g <= 1e-9)) if ok.any() else NAN,
                   random_regret=float(np.mean(best - np.nanmean(qt, axis=1))))
    return out


def afterstate_metrics(d: dict[str, np.ndarray], v_logit: np.ndarray) -> dict[str, float]:
    """Regret of picking the action with the best mean afterstate value: V vs the HP rule, per problem, paired."""
    fixed = d["fixed"].astype(np.float64)
    fin = np.isfinite(fixed)
    _, first, gi = np.unique(d["group"], return_index=True, return_inverse=True)
    gi = gi.reshape(-1)
    cnt = np.bincount(gi)
    tgt = d["target"][first].astype(np.float64)
    gpos = d["pos"][first]
    order_pos = np.argsort(gpos, kind="stable")
    sp = gpos[order_pos]
    starts = np.flatnonzero(np.r_[True, sp[1:] != sp[:-1]])
    best = np.maximum.reduceat(tgt[order_pos], starts)
    regrets = {}
    for name, val in (("as", np.tanh(v_logit / 2)), ("as_hp", hp_rule_rows(d["mon_num"]))):
        gmean = np.bincount(gi, weights=np.where(fin, fixed, val)) / cnt
        order = np.lexsort((-gmean, gpos))
        go = gpos[order]
        chosen = order[np.r_[True, go[1:] != go[:-1]]]
        regrets[name] = best - tgt[chosen]
    diff = regrets["as"] - regrets["as_hp"]
    n = len(diff)
    return {"as_regret": float(regrets["as"].mean()), "as_best": float(np.mean(regrets["as"] <= 1e-9)),
            "as_hp_regret": float(regrets["as_hp"].mean()), "as_hp_best": float(np.mean(regrets["as_hp"] <= 1e-9)),
            "as_diff": float(diff.mean()),
            "as_diff_ci95": float(1.96 * diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0, "as_problems": n}


def _criterion(select: str, vl: float, m: dict[str, float]) -> float:
    if select == "loss":
        return vl
    v = m.get({"v_mse": "v_mse_oracle", "q_regret": "q_regret", "as_regret": "as_regret"}[select], NAN)
    return v if np.isfinite(v) else float("inf")


def fit(net, train: dict, val: dict, a: argparse.Namespace, device: str, slope: float,
        as_train: dict | None = None, as_val: dict | None = None):
    import torch
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    rng = np.random.default_rng(a.seed)
    labelled = np.flatnonzero(np.isfinite(train["q"].astype(np.float32)).any(1))
    w = (a.w_z, a.w_vo, a.w_q, a.w_adv)
    n = len(train["z"])
    n_problems = len(as_train["pos_start"]) if as_train is not None else 0
    best, best_state, best_epoch, stale, hist = float("inf"), None, None, 0, []
    for epoch in range(1, a.epochs + 1):
        net.train()
        t0, tot, steps = time.time(), 0.0, 0
        order = rng.permutation(n)
        for i in range(0, n, a.batch_size):
            idx = order[i:i + a.batch_size]
            if len(labelled) and a.label_batch:
                idx = np.concatenate([idx, rng.choice(labelled, a.label_batch)])
            loss, _ = losses(net, to_batch(train, idx, device), w)
            if n_problems and a.as_positions:
                ps = rng.integers(0, n_problems, a.as_positions)
                aidx = np.concatenate([np.arange(as_train["pos_start"][k], as_train["pos_end"][k]) for k in ps])
                level, rank = afterstate_losses(net, as_train, aidx, device)
                loss = loss + a.w_as * level + a.w_as_rank * rank
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot, steps = tot + loss.item(), steps + 1
        vl, parts = val_parts(net, val, device, w)
        m = metrics(val, *predict(net, val, device), slope)
        if as_val is not None:
            m.update(afterstate_metrics(as_val, predict(net, as_val, device)[0]))
        crit = _criterion(a.select, vl, m)
        hist.append({"epoch": epoch, "train_loss": tot / max(1, steps), "val_loss": vl, "val_parts": parts,
                     "v_logloss": m["v_logloss"], "v_mse_oracle": m["v_mse_oracle"],
                     "q_regret": m.get("q_regret", NAN), "as_regret": m.get("as_regret", NAN)})
        line = (f"  epoch {epoch}: train {tot / max(1, steps):.4f} | val {vl:.4f} "
                f"(z {parts['z']:.3f} vo {parts['vo']:.3f} q {parts['q']:.3f} adv {parts['adv']:.3f}) | "
                f"V log loss {m['v_logloss']:.4f}, oracle MSE {m['v_mse_oracle']:.4f}, "
                f"Q regret {m.get('q_regret', NAN):.4f}")
        if "as_regret" in m:
            line += f" | afterstate regret {m['as_regret']:.4f} (HP {m['as_hp_regret']:.4f})"
        print(f"{line} | {time.time() - t0:.0f}s", flush=True)
        if crit < best - 1e-5:
            best, best_epoch, stale = crit, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= a.patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, hist, best_epoch


def describe(r: dict[str, Any]) -> str:
    s = (f"{r['games']} training games ({r['rows']} rows, best epoch {r['best_epoch']}): "
         f"V log loss {r['v_logloss']:.4f} (HP rule {r['hp_logloss']:.4f}), "
         f"V vs oracle MSE {r['v_mse_oracle']:.4f} (HP rule {r['hp_mse_oracle']:.4f})")
    if "q_regret" in r:
        s += (f"\n  Q regret {r['q_regret']:.4f} (Greedy {r['greedy_regret']:.4f}, random {r['random_regret']:.4f}); "
              f"picks the oracle's best {r['q_best']:.1%} (Greedy {r['greedy_best']:.1%}) on {r['labelled']} positions")
    if "as_regret" in r:
        s += (f"\n  afterstate regret {r['as_regret']:.4f} (HP rule {r['as_hp_regret']:.4f}), "
              f"V - HP {r['as_diff']:+.4f} +- {r['as_diff_ci95']:.4f}; picks the best {r['as_best']:.1%} "
              f"(HP {r['as_hp_best']:.1%}) on {r['as_problems']} problems")
    return s


def summarize(paths: list[str]) -> None:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        files += sorted(path.glob("*.json")) if path.is_dir() else [path]
    print(f"{'run':<16} {'games':>6} {'best':>4} {'V logloss':>9} {'HP':>7} {'V-oracle':>9} {'HP':>7} "
          f"{'Q regret':>9} {'Greedy':>7} {'aft regret':>10} {'HP':>7} {'V-HP':>17}")
    for f in files:
        r = json.loads(f.read_text())["rows"][-1]
        diff = f"{r['as_diff']:+.4f} +- {r['as_diff_ci95']:.4f}" if "as_diff" in r else "-"
        print(f"{f.stem:<16} {r['games']:>6} {str(r.get('best_epoch')):>4} {r['v_logloss']:>9.4f} "
              f"{r['hp_logloss']:>7.4f} {r['v_mse_oracle']:>9.4f} {r['hp_mse_oracle']:>7.4f} "
              f"{r.get('q_regret', NAN):>9.4f} {r.get('greedy_regret', NAN):>7.4f} "
              f"{r.get('as_regret', NAN):>10.4f} {r.get('as_hp_regret', NAN):>7.4f} {diff:>17}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the V/Q network")
    p.add_argument("--data", default=None, help="encoded folder (rl_dataset.py)")
    p.add_argument("--afterstates", default=None, help="afterstate folder (afterstates.py)")
    p.add_argument("--summarize", nargs="+", default=None, help="print saved runs (folders or json files) and exit")
    p.add_argument("--out", default="checkpoints/vq_v1.pt")
    p.add_argument("--json", default=None)
    p.add_argument("--curve", default="", help="e.g. 0.25,0.5,1: train on nested parts of the training shards")
    p.add_argument("--select", choices=["loss", "v_mse", "q_regret", "as_regret"], default="loss",
                   help="which validation number picks the kept epoch")
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--label-batch", type=int, default=128)
    p.add_argument("--as-positions", type=int, default=32, help="afterstate problems added to every step")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--emb", type=int, default=24)
    p.add_argument("--mon-dim", type=int, default=96)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--id-dropout", type=float, default=0.0)
    p.add_argument("--w-z", type=float, default=1.0)
    p.add_argument("--w-vo", type=float, default=1.0)
    p.add_argument("--w-q", type=float, default=2.0)
    p.add_argument("--w-adv", type=float, default=2.0)
    p.add_argument("--w-as", type=float, default=2.0)
    p.add_argument("--w-as-rank", type=float, default=4.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mech", choices=["full", "nobench", "none"], default="full",
                    help="mechanics-block variant the network reads (Phase A ablation; masked inside the network)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    if a.summarize:
        summarize(a.summarize)
        return
    if not a.data:
        raise SystemExit("give --data (or --summarize)")
    if a.select == "as_regret" and not a.afterstates:
        raise SystemExit("--select as_regret needs --afterstates")
    import torch

    from .vq_net import VQNet
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    train_files, val_files = rl_dataset.split_files(a.data, a.val_every)
    if not train_files or not val_files:
        raise SystemExit(f"{a.data}: need training and validation shards (found {len(train_files)} / {len(val_files)})")
    val = rl_dataset.load(val_files)
    as_train_all, as_val = [], None
    if a.afterstates:
        as_train_all, as_val_files = afterstates.split_files(a.afterstates, a.val_every)
        if not as_val_files:
            raise SystemExit(f"{a.afterstates}: no validation shards")
        as_val = afterstates.load(as_val_files)
    fractions = sorted(float(x) for x in a.curve.split(",")) if a.curve else [1.0]
    print(f"{len(train_files)} training / {len(val_files)} validation shards, device {device}, fractions {fractions}, "
          f"select {a.select}" + (f", afterstates {a.afterstates}" if a.afterstates else ""), flush=True)
    rows = []
    for f in fractions:
        files = train_files[: max(1, round(len(train_files) * f))]
        train = rl_dataset.load(files)
        as_train = None
        if a.afterstates:
            numbers = {rl_dataset._number(x) for x in files}
            chosen = [x for x in as_train_all if rl_dataset._number(x) in numbers]
            if not chosen:
                raise SystemExit("no afterstate files for these training shards")
            as_train = afterstates.load(chosen)
        torch.manual_seed(a.seed)
        net = VQNet(emb=a.emb, mon_dim=a.mon_dim, hidden=a.hidden, dropout=a.dropout, id_dropout=a.id_dropout, mech=a.mech)
        slope = fit_hp_slope(hp_rule_rows(train["mon_num"]), train["z"].astype(np.float64))
        extra = f", {len(as_train['pos_start'])} afterstate problems" if as_train is not None else ""
        print(f"--- {f:.0%} of the training shards ({len(files)} files, {len(train['z'])} rows{extra})", flush=True)
        net, hist, best_epoch = fit(net, train, val, a, device, slope, as_train, as_val)
        v_logit, q = predict(net, val, device)
        r = {"fraction": f, "games": int(len(np.unique(train["game"]))), "rows": int(len(train["z"])),
             "epochs": len(hist), "best_epoch": best_epoch, "history": hist, "hp_slope": slope,
             **metrics(val, v_logit, q, slope)}
        if as_val is not None:
            r.update(afterstate_metrics(as_val, predict(net, as_val, device)[0]))
        rows.append(r)
        print(describe(r), flush=True)
        if f == fractions[-1]:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            net.cpu().save(a.out, meta={"games": r["games"], "rows": r["rows"], "data": str(a.data)})
            print(f"saved {a.out}", flush=True)
        del train, as_train
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"rows": rows, "args": vars(a), "val_games": int(len(np.unique(val["game"])))},
                                           indent=2, default=float))


if __name__ == "__main__":
    main()