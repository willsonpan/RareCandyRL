"""The mechanics block: damage / KO / speed / race numbers of the current matchup (no PyTorch needed).

``heuristics.score.tactical_view`` computes the quantities Greedy's scores are built from; ``mechanics_block`` flattens them
into ``MECH_DIM`` floats. Read by features.py (policy network), value.py (neural judge) and state_features.py (V/Q
encoder), so this module must stay importable without PyTorch.
"""

from __future__ import annotations

from typing import Any

from engine.dex import Dex
from heuristics.score import tactical_view

MAX_TEAM = 6
MAX_MOVES = 4
MECH_CTX_KEYS = ("threat", "p_die", "our_hit", "first", "margin", "chip_me", "chip_foe", "foe_act")
MECH_MOVE_KEYS = ("dmg", "p_ko", "first", "status_ok")
MECH_BENCH_KEYS = ("threat", "p_die", "our_hit", "first", "margin", "spike")
MECH_BENCH_START = 1 + len(MECH_CTX_KEYS) + MAX_MOVES * len(MECH_MOVE_KEYS)      # 25: the switch-in numbers start here
MECH_DIM = MECH_BENCH_START + MAX_TEAM * (1 + len(MECH_BENCH_KEYS))              # 67


def mechanics_block(obs: dict[str, Any], dex: Dex, rules: Any = None, bench: bool = True) -> list[float]:
    """``MECH_DIM`` floats from ``tactical_view``: [valid, matchup numbers] + 4 numbers per own move slot + [valid,
    switch-in numbers] per team position. All zeros when there is no matchup yet (team preview, unrevealed foe).
    ``bench=False`` leaves the switch-in numbers at zero without computing them (most of the cost)."""
    view = tactical_view(obs, dex, rules, with_bench=bench)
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