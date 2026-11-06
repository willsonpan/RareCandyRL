"""Control variate for paired comparisons (the research summary in README.md, idea 8), with PRE-GAME covariates only.

A covariate x_p is valid only if nothing the bot does during the game can change it. The two teams of a pair are fixed
before the first decision, so their strength qualifies. Turn-3 values, HP, or any state after the first decision do not:
the treatment changes them, which biases the adjusted estimate.

For pair p with paired difference d_p (new minus old, the mean of its two games) and covariate x_p:

    d_adj_p = d_p - b * (x_p - mean(x)),      b = cov(d, x) / var(x)

The adjusted mean equals the unadjusted mean (x is centred), so only the spread changes. The slope b is estimated from
the same pairs, which adds a small finite-sample bias of order 1/n; with 200 to 1000 pairs that is negligible.

Sign: the adjusted estimate does not depend on the sign of x, so either team orientation may be used.
"""
from __future__ import annotations

import math
from typing import Any, Sequence


def _mean(v: Sequence[float]) -> float:
    return sum(v) / len(v)


def control_variate(diffs: Sequence[float], xs: Sequence[float]) -> dict[str, Any]:
    """Regression-adjusted paired mean with a 95% interval. ``r2`` is the share of the difference's variance the
    covariate removes (0 when it is unrelated to d)."""
    n = len(diffs)
    if n != len(xs):
        raise ValueError("diffs and xs must be the same length")
    if n < 3:
        raise ValueError("need at least 3 pairs")
    md, mx = _mean(diffs), _mean(xs)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxd = sum((x - mx) * (d - md) for x, d in zip(xs, diffs))
    b = sxd / sxx if sxx > 0 else 0.0
    adj = [d - b * (x - mx) for d, x in zip(diffs, xs)]
    ma = _mean(adj)
    var_d = sum((d - md) ** 2 for d in diffs) / (n - 1)
    var_a = sum((a - ma) ** 2 for a in adj) / (n - 1)
    r2 = 1.0 - var_a / var_d if var_d > 0 else 0.0
    return {"pairs": n, "diff": md, "ci95": 1.96 * math.sqrt(var_d / n),
            "adj_diff": ma, "adj_ci95": 1.96 * math.sqrt(var_a / n), "slope": b, "r2": r2}


def team_strength(species: Sequence[str], dex) -> float:
    """Mean base-stat total of a team (base stats are static game data, fixed before any game)."""
    totals = [sum(dex.species[s].base_stats.values()) for s in species]
    return sum(totals) / len(totals)


def pregame_gap(record: dict[str, Any], dex) -> float:
    """Team-strength gap of one game record's two teams: species[1] minus species[0] (see scripts/paired_compare.py for
    which seat each list belongs to). Both lists come from the game's own setup, so the value is pre-game."""
    sp = record["species"]
    return team_strength(sp[1], dex) - team_strength(sp[0], dex)
