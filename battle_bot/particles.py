"""Opponent filter (step-5 v0): guesses of the opponent's hidden team, weighted by how well they explain what it did.

The search's guessed worlds come from the usage prior (determinize.py). The opponent's own choices are evidence the
prior ignores: Greedy plays its best-scored action, so a guess under which Greedy would have chosen something else is
unlikely. For one side ``me`` of one game the filter keeps a copy of each position where both sides chose; before a
search it
    1. draws guesses from the prior (the first ones are exactly the search's own worlds, so pairing is kept);
    2. weights each guess by the probability that Greedy, given that guess and what it had seen of us, chose the action
       the opponent actually executed at each of its last ``history`` such positions (engine Battle.action_log: moves
       that never ran, e.g. after a flinch, are not evidence);
    3. resamples one guess per rollout seed in proportion to the weights.
Likelihood of an executed action: (1 - eps) x [it is among Greedy's best] / (number of best) + eps x (matching legal
actions) / (legal actions). A wrong guess is unlikely, never impossible. No learning, no prior estimate.

    python -m battle_bot.particles --games 20        # hidden-move and bench recall: posterior vs prior
"""

from __future__ import annotations

import argparse
import math
import random
import time
from typing import Callable

from engine import Battle, observe
from engine.actions import Action
from heuristics.score import score_legal_actions

from .costs import COUNTS
from .determinize import apply_hidden, draw_hidden


def extract_evidence(positions: list[Battle], log: list, opp: int) -> list[tuple[Battle, tuple]]:
    """(position, executed action) pairs: for each stored position of a normal turn, the opponent's first action of
    that turn that actually ran (a move) or happened (a switch). Turns where it did nothing visible are skipped."""
    first: dict[int, tuple] = {}
    for e in log:
        if e[2] == opp and e[0] in ("move", "switch") and e[1] not in first:
            first[e[1]] = e
    return [(p, first[p.turn + 1]) for p in positions if p.phase == "move" and p.turn + 1 in first]


def _matches(a: Action, e: tuple) -> bool:
    if e[0] == "move":
        return a.kind == "move" and a.move_id == e[3]
    return a.kind == "switch" and a.index == e[3]


def systematic(logw: list[float], k: int, rng: random.Random) -> list[int]:
    """k indices drawn in proportion to exp(logw), systematic resampling."""
    top = max(logw)
    w = [math.exp(x - top) for x in logw]
    step = sum(w) / k
    u = rng.random() * step
    out, i, acc = [], 0, w[0]
    for j in range(k):
        t = u + j * step
        while acc < t and i < len(w) - 1:
            i += 1
            acc += w[i]
        out.append(i)
    return out


def ess(logw: list[float]) -> float:
    top = max(logw)
    w = [math.exp(x - top) for x in logw]
    return sum(w) ** 2 / sum(x * x for x in w)


class OpponentFilter:
    def __init__(self, me: int, particles: int = 32, history: int = 8, eps: float = 0.05) -> None:
        self.me, self.n, self.history, self.eps = me, particles, history, eps
        self.positions: list[Battle] = []
        self.last: dict = {}

    def add(self, battle: Battle) -> None:
        """Remember a position where both sides choose (call at each of our decisions, before searching)."""
        if battle.phase == "move" and not (self.positions and self.positions[-1].turn == battle.turn):
            self.positions.append(battle.clone())
            del self.positions[:-4 * self.history]

    def evidence(self, battle: Battle) -> list[tuple[Battle, tuple]]:
        return extract_evidence(self.positions, battle.action_log, 1 - self.me)[-self.history:]

    def likelihood(self, position: Battle, e: tuple, guess: list) -> float:
        """Probability that Greedy, with ``guess`` as its team at ``position``, chose the executed action ``e``."""
        w = apply_hidden(position.clone(), self.me, guess)
        opp = 1 - self.me
        req = w.request(opp)
        if req.kind != "move" or len(req.actions) < 2:
            return 1.0
        COUNTS["pf_like"] += 1
        scored = score_legal_actions(observe(w, opp), req, w.dex, mode="greedy", rules=w.rules)
        top = max(s for _, s in scored)
        best = {i for i, (_, s) in enumerate(scored) if s == top}
        match = [i for i, (a, _) in enumerate(scored) if _matches(a, e)]
        n = len(scored)
        if not match:
            return self.eps / (10.0 * n)
        return (1.0 - self.eps) * sum(i in best for i in match) / len(best) + self.eps * len(match) / n

    def weigh(self, battle: Battle, seeds: list[int], rng: random.Random) -> tuple[list, list[float], int]:
        """Prior guesses (one per seed, as the search would draw them, then extras up to the particle count) and their
        log-weights given the evidence."""
        ev = self.evidence(battle)
        guesses = [draw_hidden(battle, self.me, random.Random(s)) for s in seeds]
        guesses += [draw_hidden(battle, self.me, rng) for _ in range(max(0, self.n - len(seeds)))]
        COUNTS["pf_draw"] += len(guesses)
        logw = [sum(math.log(max(self.likelihood(p, e, g), 1e-300)) for p, e in ev) for g in guesses]
        return guesses, logw, len(ev)

    def worlds(self, battle: Battle, seeds: list[int], rng: random.Random) -> Callable[[int], Battle] | None:
        """Seed -> guessed world for the search, or None when nothing has been observed yet (the search then draws its
        usual worlds, so the filter changes nothing until there is evidence)."""
        if not self.evidence(battle):
            return None
        guesses, logw, n_ev = self.weigh(battle, seeds, rng)
        picks = systematic(logw, len(seeds), rng)
        self.last = {"evidence": n_ev, "particles": len(guesses), "ess": ess(logw), "distinct": len(set(picks))}
        chosen = {s: guesses[k] for s, k in zip(seeds, picks)}
        me = self.me

        def make(seed: int) -> Battle:
            COUNTS["world"] += 1
            return apply_hidden(battle.clone(), me, chosen[seed])
        return make


def _recall(guess: list, battle: Battle, me: int) -> tuple[int, int, int, int]:
    """(hidden-move hits, hidden moves, unseen-species hits, unseen species) of one guess against the truth."""
    side = battle.sides[1 - me]
    show = battle.rules.reveals("pokemon")
    true_unseen = {p.set.species for p in side.team if not (p.revealed or show)}
    guessed_unseen = {g.pset.species for g in guess if g is not None and g.kind == "new"}
    mh = mn = 0
    for p, g in zip(side.team, guess):
        if g is None or g.kind != "seen" or g.moves is None:
            continue
        hidden = {ms.id for ms in p.moves} - set(p.revealed_moves)
        mh += len(hidden & {m for m in g.moves if m is not None})
        mn += len(hidden)
    return mh, mn, len(true_unseen & guessed_unseen), len(true_unseen)


def main(argv: list[str] | None = None) -> None:
    from .behavior import make_policy
    from .rulesets import setup_game
    ap = argparse.ArgumentParser(description="Opponent filter: hidden-move / bench recall of the posterior vs the prior")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--particles", type=int, default=32)
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--every", type=int, default=3, help="measure at every N-th decision of side 0")
    ap.add_argument("--preset", default="gen3_ou")
    ap.add_argument("--random-rules-share", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7_690_000)
    a = ap.parse_args(argv)
    t = dict.fromkeys(("pm", "qm", "m", "ps", "qs", "s", "ess", "ev", "n", "sec"), 0.0)
    for g in range(a.games):
        key = a.seed + g
        rules, dex, teams = setup_game(a.preset, a.random_rules_share, key * 1_000_003, key)
        b = Battle(dex, teams[0], teams[1], seed=key, rules=rules, log=False)
        b.start()
        pols = [make_policy("greedy", dex, rules, 2 * key + s) for s in (0, 1)]
        filt = OpponentFilter(0, a.particles, a.history, a.eps)
        rng, k = random.Random(key), 0
        while not b.ended:
            if b.request(0).kind == "move":
                filt.add(b)
                k += 1
                if k % a.every == 0 and filt.evidence(b):
                    t0 = time.perf_counter()
                    guesses, logw, n_ev = filt.weigh(b, [rng.randrange(2 ** 31) for _ in range(8)], rng)
                    t["sec"] += time.perf_counter() - t0
                    top = max(logw)
                    w = [math.exp(x - top) for x in logw]
                    z = sum(w)
                    stats = [_recall(gs, b, 0) for gs in guesses]
                    t["pm"] += sum(s[0] for s in stats) / len(stats)
                    t["qm"] += sum(wi * s[0] for wi, s in zip(w, stats)) / z
                    t["m"] += stats[0][1]
                    t["ps"] += sum(s[2] for s in stats) / len(stats)
                    t["qs"] += sum(wi * s[2] for wi, s in zip(w, stats)) / z
                    t["s"] += stats[0][3]
                    t["ess"] += ess(logw)
                    t["ev"] += n_ev
                    t["n"] += 1
            b.step({s: x for s in (0, 1) if (x := pols[s](b, s)) is not None})
    n = max(1.0, t["n"])
    print(f"{int(t['n'])} measured decisions in {a.games} games: {t['ev'] / n:.1f} evidence actions, "
          f"ESS {t['ess'] / n:.1f} of {max(a.particles, 8)} guesses, {1000 * t['sec'] / n:.0f} ms per weighing")
    print(f"hidden moves of revealed Pokemon: prior recall {t['pm'] / max(1.0, t['m']):.1%} -> "
          f"posterior {t['qm'] / max(1.0, t['m']):.1%}")
    print(f"unseen bench species:             prior recall {t['ps'] / max(1.0, t['s']):.1%} -> "
          f"posterior {t['qs'] / max(1.0, t['s']):.1%}")


if __name__ == "__main__":
    main()