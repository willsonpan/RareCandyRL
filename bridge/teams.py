"""Showdown packed teams (the /utm format) -> plain dicts.

One set per ']'-separated chunk, fields as in sim/teams.ts Teams.unpack:
    NAME|SPECIES|ITEM|ABILITY|MOVES|NATURE|EVS|GENDER|IVS|SHINY|LEVEL|HAPPINESS,POKEBALL,HPTYPE,...
Values stay raw (ids as sent; ABILITY may be a slot '0'/'1'/'H'). A missing EV or
IV *field* comes back as None, because its default depends on the generation;
the engine adapter fills it the way Showdown's validator does.
"""
from __future__ import annotations

STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def to_id(text: str) -> str:
    """Showdown's toID: lowercase alphanumerics only."""
    return "".join(c for c in text.lower() if c.isalnum())


def _stats(text: str, blank: int):
    if not text:
        return None
    values = (text.split(",") + [""] * 6)[:6]
    return {stat: int(v) if v else blank for stat, v in zip(STATS, values)}


def unpack(packed: str) -> list[dict]:
    team = []
    for chunk in (packed or "").strip().split("]"):
        if not chunk.strip():
            continue
        f = chunk.split("|")
        if len(f) < 10:
            raise ValueError(f"not a packed set: {chunk[:60]!r}")
        f += [""] * (12 - len(f))
        extra = f[11].split(",")
        team.append({
            "name": f[0],
            "species": f[1] or f[0],
            "item": f[2],
            "ability": f[3],
            "moves": [m for m in f[4].split(",") if m],
            "nature": f[5],
            "evs": _stats(f[6], 0),          # a blank entry is 0, as in Teams.unpack
            "gender": f[7],
            "ivs": _stats(f[8], 31),         # a blank entry is 31
            "shiny": f[9] == "S",
            "level": int(f[10]) if f[10] else 100,
            "happiness": int(extra[0]) if extra[0] else 255,
            "hp_type": extra[2] if len(extra) > 2 else "",
        })
    return team