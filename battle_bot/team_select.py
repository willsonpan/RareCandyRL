"""Choosing a team with the team model (team_net.py).

Candidates come from the usage-based generator, so every team is legal and plausible. The model scores each by its
mean predicted win probability against a sample of opponent teams from the same generator; the best is improved by
hill climbing (swap one member for a fresh legal set, or move another member to the lead), then the best lead is
chosen. The returned prediction is measured against a fresh opponent sample, since the search sample flatters the
winner.
"""

from __future__ import annotations

import random
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from engine.team import TeamValidationError, random_team, validate_team

from .infer_data import natures, rules_vector, vocabs
from .team_data import INT_KEYS, encode_team, stack_teams
from .team_net import TeamNet

_NETS: dict[str, TeamNet] = {}


@lru_cache(maxsize=1)
def _vocab() -> tuple[dict, list]:
    return vocabs(), natures()


def load_net(path: str) -> TeamNet:
    net = _NETS.get(path)
    if net is None:
        net = _NETS[path] = TeamNet.load(path).eval()
    return net


def _encode(net: TeamNet, teams: list, rules_vec: np.ndarray):
    voc, nats = _vocab()
    arr = stack_teams([encode_team(t, voc, nats) for t in teams])
    x = {k: torch.from_numpy(v.astype(np.int64 if k in INT_KEYS else np.float32)) for k, v in arr.items()}
    r = torch.from_numpy(np.repeat(np.asarray(rules_vec, np.float32)[None], len(teams), 0))
    return net.encode(x, r)


def win_matrix(net: TeamNet, teams_a: list, teams_b: list, rules_vec: np.ndarray) -> np.ndarray:
    """P(teams_a[i] beats teams_b[j]) under one rule set, shape [len(teams_a), len(teams_b)]."""
    with torch.no_grad():
        ta, ua = _encode(net, teams_a, rules_vec)
        tb, ub = _encode(net, teams_b, rules_vec)
        return torch.sigmoid(net.matrix(ta, ua, tb, ub)).numpy()


def _legal(dex, team: list, rules) -> bool:
    try:
        validate_team(dex, team, rules)
        return True
    except (TeamValidationError, ValueError, KeyError):
        return False


def _mutations(dex, rules, team: list, rng: random.Random, k: int) -> list[list]:
    """Up to ``k`` legal neighbours: one member replaced by a fresh set of an unused species, or a new lead."""
    out: list[list] = []
    for _ in range(4 * k):
        if len(out) >= k:
            break
        if len(team) > 1 and rng.random() < 0.2:
            i = rng.randrange(1, len(team))
            new = [team[i]] + team[:i] + team[i + 1:]
        else:
            used = {p.species for p in team}
            fresh = [p for p in random_team(dex, rng=rng, rules=rules) if p.species not in used]
            if not fresh:
                continue
            new = list(team)
            new[rng.randrange(len(team))] = rng.choice(fresh)
        if _legal(dex, new, rules):
            out.append(new)
    return out


def select_team(dex, rules, net: TeamNet, rng: random.Random, n_candidates: int = 128, n_opponents: int = 48,
                rounds: int = 10, per_round: int = 16, n_check: int = 128,
                opponents: list | None = None) -> tuple[list, dict[str, Any]]:
    """The model's team for these rules, and its predicted win probability. ``opponents`` (optional): the teams to
    beat (e.g. a metagame sample of real players' teams); default: random teams from the usage generator."""
    rv = rules_vector(rules)
    opps = list(opponents) if opponents else [random_team(dex, rng=rng, rules=rules) for _ in range(n_opponents)]
    cands = [random_team(dex, rng=rng, rules=rules) for _ in range(n_candidates)]
    score = win_matrix(net, cands, opps, rv).mean(1)
    i = int(np.argmax(score))
    team, best = cands[i], float(score[i])
    for _ in range(rounds):
        muts = _mutations(dex, rules, team, rng, per_round)
        if not muts:
            break
        s = win_matrix(net, muts, opps, rv).mean(1)
        j = int(np.argmax(s))
        if s[j] > best:
            team, best = muts[j], float(s[j])
    leads = [[team[i]] + team[:i] + team[i + 1:] for i in range(len(team))]
    s = win_matrix(net, leads, opps, rv).mean(1)
    team, best = leads[int(np.argmax(s))], float(np.max(s))
    check = list(opponents) if opponents else [random_team(dex, rng=rng, rules=rules) for _ in range(n_check)]
    pred = float(win_matrix(net, [team], check, rv).mean())
    base = float(win_matrix(net, cands[:32], check, rv).mean())
    return team, {"predicted": pred, "search_score": best, "random_team_predicted": base,
                  "candidates": n_candidates, "opponents": len(opps), "metagame": bool(opponents)}