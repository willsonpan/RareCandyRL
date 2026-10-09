"""The mechanics block: damage / KO / speed / race numbers of the current matchup (no PyTorch needed).

``heuristics.score.tactical_view`` computes the quantities Greedy's scores are built from; ``mechanics_block`` flattens them
into ``MECH_DIM`` floats. The policy network reads them through ``features.py``; the search's neural judge (value.py)
reads them at the end of every rollout, so this module must stay importable without PyTorch.
"""

from __future__ import annotations

from typing import Any

from engine.dex import Dex
from heuristics.score import tactical_view

MAX_TEAM = 6
MAX_MOVES = 4
# mechanics block (heuristics.score.tactical_view): damage / KO / speed / race numbers the net could not otherwise
# compute (the damage formula and stat estimates are not something to rediscover from win / loss alone)
MECH_CTX_KEYS = ("threat", "p_die", "our_hit", "first", "margin", "chip_me", "chip_foe", "foe_act")
MECH_MOVE_KEYS = ("dmg", "p_ko", "first", "status_ok")
MECH_BENCH_KEYS = ("threat", "p_die", "our_hit", "first", "margin", "spike")
MECH_DIM = (1 + len(MECH_CTX_KEYS) + MAX_MOVES * len(MECH_MOVE_KEYS)
            + MAX_TEAM * (1 + len(MECH_BENCH_KEYS)))        # valid flag + matchup, per move slot, per team slot


def mechanics_block(obs: dict[str, Any], dex: Dex, rules: Any = None) -> list[float]:
    """``MECH_DIM`` floats from ``tactical_view``: [valid, matchup numbers] + 4 numbers per own move slot + [valid,
    switch-in numbers] per team position. All zeros when there is no matchup yet (team preview, unrevealed foe)."""
    view = tactical_view(obs, dex, rules)
    if view is None:
        return [0.0] * MECH_DIM
    out = [1.0] + [float(view["ctx"][k]) for k in MECH_CTX_KEYS]
    moves = view["moves"]
    for j in range(MAX_MOVES):
        out += [float(moves[j][k]) for k in MECH_MOVE_KEYS] if j < len(moves) else [0.0] * len(MECH_MOVE_KEYS)
    for pos in range(MAX_TEAM):
        b = view["bench"].get(pos)
        out += ([1.0] + [float(b[k]) for k in MECH_BENCH_KEYS]) if b else [0.0] * (1 + len(MECH_BENCH_KEYS))
    return out
