"""Phase 2 learnability test: can a model predict Kakuna's move from the engine state alone?

Trains a small network on (engine state -> Kakuna's distribution over legal moves) and compares it
with a baseline that ignores the state (Kakuna's average distribution over the training games).

Splits are by GAME, never by decision:
  fit         trains the network
  validation  chooses when to stop training (early stopping); never scored
  held-out    scored once, after training; nothing is chosen on it

Gate, using a game-level bootstrap over the held-out games (both must hold):
  - 95% interval of (student - baseline) top-move agreement lies above 0
  - 95% interval of (student - baseline) KL to Kakuna lies below 0
Each interval resamples held-out games with replacement, so decisions within a game stay together.

Usage:
    python scripts/phase2_learn.py --run greedy=CLIENT.jsonl:FACADE.jsonl --run rc=CLIENT2.jsonl:FACADE2.jsonl --out DIR
"""

import argparse
import json
import os

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battle_bot.student_policy import Student  # noqa: E402  (one definition, shared with the player)
from phase2_join import dataset, join, load  # noqa: E402

MIN_FIT_GAMES, MIN_TEST_GAMES = 20, 20
BOOTSTRAP = 2000


def kl(target: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-row KL(target || pred) over the target's support, in nats."""
    pred = np.clip(pred, 1e-6, None)
    pred = pred / pred.sum(-1, keepdims=True)
    safe_t = np.where(target > 0, target, 1.0)
    return np.where(target > 0, target * (np.log(safe_t) - np.log(pred)), 0.0).sum(-1)


def load_runs(specs: list[str]):
    parts = {"X": [], "Y": [], "M": [], "S": [], "G": [], "T": []}
    for spec in specs:
        name, _, paths = spec.partition("=")
        client_path, _, facade_path = paths.partition(":")
        pairs, st = join(load(client_path), load(facade_path))
        d = dataset(pairs)
        print(f"run {name}: sent {st['sent']}, paired {st['pairs']}, matched {st['matched']}, "
              f"training rows {len(d['X'])}")
        if len(d["X"]) == 0:
            continue
        parts["X"].append(d["X"])
        parts["Y"].append(d["Y"])
        parts["M"].append(d["M"])
        parts["S"].append(d["S"])
        parts["G"].append(np.array([f"{name}:{g}" for g in d["G"]]))
        parts["T"].append(d["T"])
    dims = {x.shape[1] for x in parts["X"]}
    if len(dims) > 1:
        raise SystemExit(f"runs have different feature sizes: {sorted(dims)}")
    return {k: np.concatenate(v) for k, v in parts.items()}


def own_history(S: np.ndarray, G: np.ndarray, T: np.ndarray, k: int) -> np.ndarray:
    """One-hot of the same side's last k options in the same game, most recent in the last block (zeros when
    missing). Built from the labels, so it is exactly what the student could have seen of its own choices.
    Matches battle_bot/student_policy.py history_vector()."""
    H = np.zeros((len(S), 9 * k))
    order = np.lexsort((np.arange(len(S)), T, G))          # by game, then turn, then row order
    recent: dict[str, list[int]] = {}
    for i in order:
        hist = recent.setdefault(str(G[i]), [])
        last = hist[-k:]
        for j, option in enumerate(last):
            H[i, (k - len(last) + j) * 9 + option] = 1.0
        hist.append(int(S[i]))
    return H


def split_by_game(G: np.ndarray, test_frac: float, val_frac: float, rng: np.random.Generator):
    games = np.unique(G)
    rng.shuffle(games)
    n_test = max(1, int(round(len(games) * test_frac)))
    test_games = set(games[:n_test])
    rest = games[n_test:]
    n_val = max(1, int(round(len(rest) * val_frac)))
    val_games = set(rest[:n_val])
    fit_games = set(rest[n_val:])
    fit = np.array([g in fit_games for g in G])
    val = np.array([g in val_games for g in G])
    test = np.array([g in test_games for g in G])
    return fit, val, test


def bootstrap_gains(Y, P_student, P_base, G, rng):
    """Game-level bootstrap of the two gains over held-out games. Returns point estimates and 95% intervals."""
    top = Y.argmax(-1)
    ug, inv = np.unique(G, return_inverse=True)
    rows = np.bincount(inv, minlength=len(ug)).astype(float)

    def sums(v):
        return np.bincount(inv, weights=v, minlength=len(ug))

    c_s = sums((P_student.argmax(-1) == top).astype(float))
    c_b = sums((P_base.argmax(-1) == top).astype(float))
    k_s = sums(kl(Y, P_student))
    k_b = sums(kl(Y, P_base))
    total = rows.sum()
    point_top = (c_s.sum() - c_b.sum()) / total
    point_kl = (k_s.sum() - k_b.sum()) / total

    draws = rng.integers(0, len(ug), size=(BOOTSTRAP, len(ug)))
    n = rows[draws].sum(1)
    boot_top = (c_s[draws].sum(1) - c_b[draws].sum(1)) / n
    boot_kl = (k_s[draws].sum(1) - k_b[draws].sum(1)) / n
    return {
        "top_gain": point_top, "top_gain_ci": np.percentile(boot_top, [2.5, 97.5]).tolist(),
        "kl_gain": point_kl, "kl_gain_ci": np.percentile(boot_kl, [2.5, 97.5]).tolist(),
        "held_out_games": int(len(ug)), "held_out_rows": int(total),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=CLIENT.jsonl:FACADE.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=0.2, help="share of the non-held-out games used for early stopping")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", help="print validation loss every epoch")
    ap.add_argument("--own-history", type=int, default=0,
                    help="append the one-hot options of this side's last k decisions to the state (0 = off)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = load_runs(args.run)
    if args.own_history:
        data["X"] = np.concatenate([data["X"], own_history(data["S"], data["G"], data["T"], args.own_history)], 1)
        print(f"own-side history: last {args.own_history} options appended, {data['X'].shape[1]} inputs")
    n = len(data["X"])
    fit, val, test = split_by_game(data["G"], args.test_frac, args.val_frac, rng)
    n_games = {k: len(np.unique(data["G"][m])) for k, m in [("fit", fit), ("validation", val), ("held-out", test)]}
    print(f"rows {n}: fit {fit.sum()} ({n_games['fit']} games), validation {val.sum()} "
          f"({n_games['validation']} games), held-out {test.sum()} ({n_games['held-out']} games)")
    if n_games["fit"] == 0 or n_games["validation"] == 0:
        raise SystemExit(f"no training games: {n_games}. Need more games (the split is by game: fit, validation, held-out)")
    if n_games["fit"] < MIN_FIT_GAMES or n_games["held-out"] < MIN_TEST_GAMES:
        print(f"warning: need >= {MIN_FIT_GAMES} fit games and >= {MIN_TEST_GAMES} held-out games for a verdict; "
              "treat this as a pipeline check")

    mu = data["X"][fit].mean(0)
    sd = data["X"][fit].std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X = np.clip((data["X"] - mu) / sd, -10.0, 10.0)
    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(data["Y"], dtype=torch.float32)
    Mt = torch.tensor(data["M"], dtype=torch.bool)

    model = Student(X.shape[1], args.hidden, args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fit_idx = torch.tensor(np.where(fit)[0])
    val_idx = torch.tensor(np.where(val)[0])
    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(args.epochs):
        model.train()
        perm = fit_idx[torch.randperm(len(fit_idx))]
        for start in range(0, len(perm), 256):
            b = perm[start:start + 256]
            loss = -(Yt[b] * model(Xt[b], Mt[b])).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(-(Yt[val_idx] * model(Xt[val_idx], Mt[val_idx])).sum(-1).mean()) if len(val_idx) else 0.0
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if args.verbose:
            print(f"epoch {epoch + 1:3d} validation loss {val_loss:.4f}{' *' if bad == 0 else ''}")
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    print(f"early stopping: best validation loss {best_loss:.4f} at epoch {best_epoch + 1}")

    model.eval()
    te = np.where(test)[0]
    fi = np.where(fit)[0]
    with torch.no_grad():
        P_student = model(Xt[te], Mt[te]).exp().numpy()
        P_fit = model(Xt[fi], Mt[fi]).exp().numpy()
    print(f"student on FIT rows: top move = Kakuna {(P_fit.argmax(-1) == data['Y'][fi].argmax(-1)).mean():.2%} "
          "(a large gap to held-out means overfitting)")

    Y, M, S, G_test = data["Y"][te], data["M"][te], data["S"][te], data["G"][te]
    avg = data["Y"][fi].mean(0) + 1e-6
    P_base = np.where(M, avg, 0.0)
    P_base = P_base / P_base.sum(-1, keepdims=True)

    top_teacher = Y.argmax(-1)
    results = {}
    for name, P in [("student", P_student), ("baseline", P_base)]:
        results[name] = {
            "top_move_agrees_with_kakuna": float((P.argmax(-1) == top_teacher).mean()),
            "top_move_agrees_with_sent": float((P.argmax(-1) == S).mean()),
            "kl_kakuna_to_model": float(kl(Y, P).mean()),
        }
    results["kakuna_top_vs_sent"] = float((top_teacher == S).mean())

    boot = bootstrap_gains(Y, P_student, P_base, G_test, np.random.default_rng(args.seed + 1))
    gate = (boot["top_gain_ci"][0] > 0 and boot["kl_gain_ci"][1] < 0
            and n_games["fit"] >= MIN_FIT_GAMES and n_games["held-out"] >= MIN_TEST_GAMES)

    print(f"held-out: {boot['held_out_rows']} decisions from {boot['held_out_games']} games")
    print(f"{'':12s} {'top move = Kakuna':>18s} {'top move = sent':>16s} {'KL to Kakuna':>14s}")
    for name in ("student", "baseline"):
        r = results[name]
        print(f"{name:12s} {r['top_move_agrees_with_kakuna']:18.2%} {r['top_move_agrees_with_sent']:16.2%} "
              f"{r['kl_kakuna_to_model']:14.3f}")
    print(f"Kakuna's own top move = sent move: {results['kakuna_top_vs_sent']:.2%}")
    lo, hi = boot["top_gain_ci"]
    print(f"top-move gain over baseline: {boot['top_gain']:+.2%}   95% CI [{lo:+.2%}, {hi:+.2%}]   need lower bound > 0")
    lo, hi = boot["kl_gain_ci"]
    print(f"KL change vs baseline:       {boot['kl_gain']:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   need upper bound < 0")
    print("LEARNABILITY GATE:", "PASS" if gate else "FAIL")

    torch.save({"state_dict": model.state_dict(), "mean": mu, "std": sd,
                "d_in": X.shape[1], "hidden": args.hidden, "own_history": args.own_history},
               os.path.join(args.out, "student_v1.pt"))
    np.savez_compressed(os.path.join(args.out, "phase2_dataset.npz"), **data)
    with open(os.path.join(args.out, "learnability.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": int(n), "games": n_games, "results": results, "bootstrap": boot,
                   "early_stop_epoch": best_epoch + 1, "gate": bool(gate)}, f, indent=2)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
