"""Hidden Power from IVs / DVs, and Showdown-compatible set normalisation.

Showdown (``Dex.getHiddenPower``): gen 3+ type and power come from the low two bits of the six IVs; gen 1-2 from
the Attack / Defense / Speed / Special DVs. A set that names a typed Hidden Power (``hiddenpowerfire``) and has
all-31 IVs gets that type's standard IVs (``TeamValidator``: ``HPivs`` for gen 3+, ``HPdvs`` for gen 2), which
is why a Timid HP Fire Jolteon has a 30 Speed IV.
"""

from __future__ import annotations

HP_TYPES = ["Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel",
            "Fire", "Water", "Grass", "Electric", "Psychic", "Ice", "Dragon", "Dark"]
_ORDER = ["hp", "atk", "def", "spe", "spa", "spd"]          # Showdown's bit order (not the display order)

# Showdown data/typechart.ts: IVs (gen 3+) and DVs (gen 2) that give each type at maximum power
HP_IVS = {
    "Bug": {"atk": 30, "def": 30, "spd": 30}, "Dark": {}, "Dragon": {"atk": 30},
    "Electric": {"spa": 30}, "Fighting": {"def": 30, "spa": 30, "spd": 30, "spe": 30},
    "Fire": {"atk": 30, "spa": 30, "spe": 30}, "Flying": {"hp": 30, "atk": 30, "def": 30, "spa": 30, "spd": 30},
    "Ghost": {"def": 30, "spd": 30}, "Grass": {"atk": 30, "spa": 30}, "Ground": {"spa": 30, "spd": 30},
    "Ice": {"atk": 30, "def": 30}, "Poison": {"def": 30, "spa": 30, "spd": 30}, "Psychic": {"atk": 30, "spe": 30},
    "Rock": {"def": 30, "spd": 30, "spe": 30}, "Steel": {"spd": 30}, "Water": {"atk": 30, "def": 30, "spa": 30},
}
HP_DVS = {
    "Bug": {"atk": 13, "def": 13}, "Dark": {}, "Dragon": {"def": 14}, "Electric": {"atk": 14},
    "Fighting": {"atk": 12, "def": 12}, "Fire": {"atk": 14, "def": 12}, "Flying": {"atk": 12, "def": 13},
    "Ghost": {"atk": 13, "def": 14}, "Grass": {"atk": 14, "def": 14}, "Ground": {"atk": 12},
    "Ice": {"def": 13}, "Poison": {"atk": 12, "def": 14}, "Psychic": {"def": 12}, "Rock": {"atk": 13, "def": 12},
    "Steel": {"atk": 13}, "Water": {"atk": 14, "def": 13},
}


def hidden_power(ivs: dict[str, int], dv_rules: bool) -> tuple[str, int]:
    """(type, base power) of Hidden Power for these IVs; ``dv_rules`` = gen 1-2 stat formula (DV = IV // 2)."""
    iv = {s: int(ivs.get(s, 31)) for s in _ORDER}
    if dv_rules:
        atk, df, spe, spc = iv["atk"] // 2, iv["def"] // 2, iv["spe"] // 2, iv["spa"] // 2
        hp_type = HP_TYPES[4 * (atk % 4) + (df % 4)]
        power = (5 * ((spc >> 3) + 2 * (spe >> 3) + 4 * (df >> 3) + 8 * (atk >> 3)) + spc % 4) // 2 + 31
        return hp_type, power
    type_x = sum((iv[s] % 2) << k for k, s in enumerate(_ORDER))
    power_x = sum(((iv[s] // 2) % 2) << k for k, s in enumerate(_ORDER))
    return HP_TYPES[type_x * 15 // 63], power_x * 40 // 63 + 30


def hp_ivs_for(hp_type: str, dv_rules: bool) -> dict[str, int]:
    """Showdown's standard IVs for a typed Hidden Power (all others 31; gen 2: DVs as even IVs, HP derived)."""
    if not dv_rules:
        ivs = {s: 31 for s in _ORDER}
        ivs.update(HP_IVS[hp_type])
        return ivs
    dvs = {"atk": 15, "def": 15, "spe": 15, "spa": 15}
    dvs.update(HP_DVS[hp_type])
    hp_dv = ((dvs["atk"] & 1) << 3) | ((dvs["def"] & 1) << 2) | ((dvs["spe"] & 1) << 1) | (dvs["spa"] & 1)
    return {"hp": 2 * hp_dv, "atk": 2 * dvs["atk"], "def": 2 * dvs["def"], "spe": 2 * dvs["spe"],
            "spa": 2 * dvs["spa"], "spd": 2 * dvs["spa"]}


def normalize_set(pset, dex, rules) -> list[str]:
    """Bring a set to what Showdown battles with, in place; return problems the validator should report.

    Clamps IVs to 0-31, EVs to 0-255 and happiness to 0-255 (default 255); for a typed Hidden Power with all-31
    IVs, sets that type's standard IVs; and reports a typed Hidden Power whose (custom) IVs give another type.
    """
    problems: list[str] = []
    pset.ivs = {s: max(0, min(31, int(v))) for s, v in (pset.ivs or {}).items()}
    pset.evs = {s: max(0, min(255, int(v))) for s, v in (pset.evs or {}).items()}
    pset.happiness = clamp_happiness(pset.happiness)
    dv_rules = rules["stat_formula"] == "dv_statexp"
    typed = [dex.moves[m].type for m in pset.moves
             if m in dex.moves and dex.moves[m].base_id == "hiddenpower" and m != "hiddenpower"]
    if typed:
        want = typed[0]
        if all(pset.ivs.get(s, 31) == 31 for s in _ORDER):
            pset.ivs = hp_ivs_for(want, dv_rules)
        elif hidden_power(pset.ivs, dv_rules)[0] != want:
            have = hidden_power(pset.ivs, dv_rules)[0]
            problems.append(f"Hidden Power {want} needs matching IVs (these IVs give Hidden Power {have})")
    return problems


def clamp_happiness(value) -> int:
    """Showdown: happiness is an integer clamped to 0-255; anything missing or invalid counts as 255."""
    try:
        return max(0, min(255, int(value)))
    except (TypeError, ValueError):
        return 255
