"""Masked public view of an engine Battle: what a human sees of both sides, in the layout of the replay states.

This is the input the replay-trained prior uses at play time (decision, Nov 2: masking). The bot knows its own team in
full, but the prior sees its own side exactly as a player sees it in a replay: only the Pokemon that have been sent out,
their HP percent, status, boosts and volatile statuses (for the active one), the moves used so far, and the ability and
item only once they have been revealed. Unsent team members, unused moves and unrevealed items are absent, not filled in.

The layout and the names match battle_bot/replay_state.py (``walk``), so one encoder serves replays and play.
Search still uses the full battle; only the prior's input is masked.
"""

from __future__ import annotations

import re
from typing import Any

from engine.observe import PUBLIC_VOLATILES, public_hp_pct, public_move_id


def norm(name: str | None) -> str:
    """Showdown-style id: lowercase letters and digits only ('Light Screen' -> 'lightscreen')."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def masked_view(battle: Any) -> dict[str, Any]:
    """{turn, weather, sides: [side 0, side 1]}, each side {teamSize, revealedCount, active, team, conditions}."""
    dex = battle.dex
    sides = []
    for s in battle.sides:
        team = []
        # send-out order, as replay states list a side (replays have no team positions)
        sent = sorted((p for p in s.team if p.revealed), key=lambda p: (getattr(p, "reveal_rank", None) is None,
                                                                         getattr(p, "reveal_rank", None) or 0, p.position))
        for p in sent:
            active = bool(p.is_active)
            fainted = bool(p.fainted)
            team.append({
                "species": norm(p.species.id),
                "hpPct": public_hp_pct(p),
                "fainted": fainted,
                "status": "" if fainted or not p.status else p.status,
                "active": active,
                "boosts": {k: v for k, v in p.boosts.items() if v} if active else {},
                "volatiles": sorted(k for k in p.volatiles if k in PUBLIC_VOLATILES) if active else [],
                "revealedMoves": sorted({norm(public_move_id(dex, m)) for m in p.revealed_moves}),
                "ability": norm(p.ability) if (p.revealed_ability and p.ability) else None,
                "item": norm(p.item) if (p.revealed_item and p.item) else None,
                "lostItem": norm(p.item_consumed) if p.item_consumed else None,
            })
        active_species = s.active.species.id if s.active is not None else None
        sides.append({
            "teamSize": len(s.team),
            "revealedCount": len(team),
            "active": norm(active_species) if active_species else None,
            "team": team,
            "conditions": sorted(norm(c) for c in s.conditions),
        })
    # replays number the first decision turn 1; the engine's battle.turn is 0 there
    return {"turn": battle.turn + 1, "weather": norm(battle.field.weather) or "none", "sides": sides}
