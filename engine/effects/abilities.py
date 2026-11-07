"""Ability handlers for the 44 pool abilities (gen 3 behaviour)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..battle import ActiveMove, Battle
    from ..state import Pokemon


# Modifier handlers call ``b.chain_modify`` (Showdown's chainModify): all modifiers of one event are folded
# into a single 4096-based multiplier and applied once, instead of rounding after each one.
def _priority(n: int):
    def deco(fn):
        fn.priority = n
        return fn
    return deco


# ---------------------------------------------------------------- pinch / weather / stat
def _pinch(type_: str):
    @_priority(2)
    def on_base_power(b: "Battle", p: "Pokemon", st, bp: int, move: "ActiveMove", target) -> None:
        if move.type == type_ and p.hp * 3 <= p.maxhp:
            b.chain_modify(1.5)    # gen 3-4: boosts base power (Showdown gen 4 abilities.ts)
    return {"on_base_power": on_base_power}


def _weather_speed(weather: str):
    def on_modify_spe(b: "Battle", p: "Pokemon", st, spe: int) -> None:
        if b.field.weather == weather:
            b.chain_modify(2)
    return {"on_modify_spe": on_modify_spe}


@_priority(5)
def _guts(b, p, st, atk, move, other):
    if p.status:
        b.chain_modify(1.5)


@_priority(5)
def _purepower(b, p, st, atk, move, other):
    b.chain_modify(2)


@_priority(6)
def _marvelscale(b, p, st, df, move, other):
    if p.status:
        b.chain_modify(1.5)


@_priority(1)
def _thickfat(b, p, st, bp, move, attacker):
    # gen 3-4 Thick Fat halves the move's base power (Showdown gen 4 abilities.ts removes the gen 5+ stat version)
    if move.type in ("Fire", "Ice"):
        b.chain_modify(0.5)


# ---------------------------------------------------------------- switch-in abilities
def _intimidate_start(b: "Battle", p: "Pokemon", st) -> None:
    foe = p.foe
    if foe is None or foe.fainted:
        return
    if "substitute" in foe.volatiles:
        return  # gen 3: no effect at all if every target has a Substitute
    b.log(f"{p.name}'s Intimidate cuts {foe.name}'s Attack!")
    _shown(p)
    b.boost(foe, {"atk": -1}, source=p, effect="intimidate")


def _sandstream_start(b: "Battle", p: "Pokemon", st) -> None:
    if b.set_weather("sandstorm", source=p, indefinite=True):
        b.log(f"{p.name}'s Sand Stream whipped up a sandstorm!")
        _shown(p)


def _trace_start(b: "Battle", p: "Pokemon", st) -> None:
    foe = p.foe
    if foe is None or foe.fainted or foe.ability == "trace":
        return
    ability = b.dex.abilities.get(foe.ability)
    b.log(f"{p.name} traced {foe.name}'s {ability.name if ability else foe.ability}!")
    foe.revealed_ability = True
    # gen 3: the copied ability does not "start" (Showdown setAbility runs Start only in gen 4+), so a traced
    # Intimidate or Sand Stream does nothing until the Pokemon switches out and back in.
    b.set_ability(p, foe.ability, start=False)


def _truant_switch_in(b: "Battle", p: "Pokemon", st) -> None:
    p.truant_turn = b.turn != 0
    if p.truant_turn:
        p.volatiles["truant"] = {}
    else:
        p.volatiles.pop("truant", None)


def _truant_before_move(b: "Battle", p: "Pokemon", st, move) -> bool | None:
    if "truant" in p.volatiles:
        # Showdown gen 3 (gen 4 mod onBeforeMove): the volatile stays until the residual toggles it (wide differential
        # gen3ou case 701653: a Baton Pass decision later in the loafing turn)
        b.log(f"{p.name} is loafing around!")
        _shown(p)
        return False
    return None


def _truant_residual(b: "Battle", p: "Pokemon", st) -> None:
    p.truant_turn = not p.truant_turn
    if p.truant_turn:
        p.volatiles["truant"] = {}
    else:
        p.volatiles.pop("truant", None)


def _naturalcure_switch_out(b: "Battle", p: "Pokemon", st) -> None:
    if p.status:
        b.cure_status(p, silent=True)
        _shown(p)       # Showdown (singles): "-curestatus ... [from] ability: Natural Cure" is public


def _shown(p: "Pokemon") -> None:
    """Showdown names the ability when its effect shows ([from] ability: X): it is public from then on."""
    p.revealed_ability = True


# ---------------------------------------------------------------- immunities / absorbs
def _voltabsorb_try_hit(b: "Battle", p: "Pokemon", st, move: "ActiveMove", source: "Pokemon"):
    if source is not p and move.type == "Electric" and move.id != "thunderwave":
        if not b.heal(p, p.maxhp // 4, effect="voltabsorb"):
            b.log(f"{p.name}'s Volt Absorb made it immune!")
        else:
            b.log(f"{p.name}'s Volt Absorb restored its HP!")
        _shown(p)
        return "absorbed"
    return None


def _waterabsorb_try_hit(b: "Battle", p: "Pokemon", st, move: "ActiveMove", source: "Pokemon"):
    if source is not p and move.type == "Water":
        if not b.heal(p, p.maxhp // 4, effect="waterabsorb"):
            b.log(f"{p.name}'s Water Absorb made it immune!")
        else:
            b.log(f"{p.name}'s Water Absorb restored its HP!")
        _shown(p)
        return "absorbed"
    return None


def _flashfire_try_hit(b: "Battle", p: "Pokemon", st, move: "ActiveMove", source: "Pokemon"):
    if source is p or move.type != "Fire":
        return None
    if move.id == "willowisp" and (p.has_type("Fire") or p.status or "substitute" in p.volatiles):
        return None
    if p.status == "frz":
        return None
    if "flashfire" not in p.volatiles:
        p.volatiles["flashfire"] = {}
        b.log(f"{p.name}'s Flash Fire raised the power of its Fire-type moves!")
    else:
        b.log(f"{p.name}'s Flash Fire made it immune!")
    _shown(p)
    return "absorbed"


def _levitate_immunity(b, p, st, kind: str):
    if kind == "Ground":                  # only asked when a Ground move hits it (Battle._try_hit)
        # Showdown gen 3 shows a bare "-immune" here (no "[from] ability: Levitate"): the ability stays hidden
        return False
    return None


def _sandveil_immunity(b, p, st, kind: str):
    if kind == "sandstorm":
        return False
    return None


def _sandveil_accuracy(b: "Battle", p: "Pokemon", st, acc, source, move):
    if b.field.weather == "sandstorm" and isinstance(acc, (int, float)):
        b.chain_modify((3277, 4096))


def _status_block(*blocked: str):
    def on_set_status(b, p, st, status, source, effect):
        if status in blocked:
            if getattr(effect, "category", None) == "Status":
                _shown(p)                 # Showdown announces the block of a status move, not of a secondary
            return False
        return None

    def on_update(b: "Battle", p: "Pokemon", st):
        if p.status in blocked:
            b.cure_status(p)
    return {"on_set_status": on_set_status, "on_update": on_update}


def _magmaarmor_immunity(b, p, st, kind):
    if kind == "frz":
        return False
    return None


def _innerfocus_try_volatile(b, p, st, vol_id, source):
    if vol_id == "flinch":
        return False
    return None


def _owntempo_try_volatile(b, p, st, vol_id, source):
    if vol_id == "confusion":
        return False
    return None


def _clearbody_try_boost(b: "Battle", p: "Pokemon", st, boosts: dict, source, effect):
    if source is None or source is p:
        return None
    out = {k: v for k, v in boosts.items() if v >= 0}
    if len(out) != len(boosts):
        b.log(f"{p.name}'s Clear Body prevents stat loss!")
        if not getattr(effect, "secondaries", None):
            _shown(p)       # Showdown: no message (so no reveal) against a move with secondary effects
    return out


def _keeneye_try_boost(b: "Battle", p: "Pokemon", st, boosts: dict, source, effect):
    if source is None or source is p:
        return None
    if boosts.get("accuracy", 0) < 0:
        out = dict(boosts)
        del out["accuracy"]
        b.log(f"{p.name}'s Keen Eye prevents accuracy loss!")
        if not getattr(effect, "secondaries", None):
            _shown(p)       # Showdown: no message (so no reveal) against a move with secondary effects
        return out
    return None


# ---------------------------------------------------------------- contact effects
def _contact_status(status: str, num: int, den: int):
    def on_damaging_hit(b: "Battle", p: "Pokemon", st, damage: int, source: "Pokemon", move: "ActiveMove"):
        if damage and move.has_flag("contact") and b.rng.chance(num, den):
            if b.set_status(source, status, source=p, effect="ability"):
                _shown(p)
    return {"on_damaging_hit": on_damaging_hit}


def _effectspore_hit(b: "Battle", p: "Pokemon", st, damage: int, source: "Pokemon", move: "ActiveMove"):
    if damage and move.has_flag("contact") and b.rng.chance(1, 10):
        status = b.rng.sample(["slp", "par", "psn"])
        if b.set_status(source, status, source=p, effect="ability") and status != "slp":
            _shown(p)       # Showdown's slp message names moves only: an Effect Spore sleep does not reveal it


def _synchronize_after_status(b: "Battle", p: "Pokemon", st, status: str, source, effect):
    if source is None or source is p or status in ("slp", "frz"):
        return
    if status == "tox":
        status = "psn"   # gen 3-4: Synchronize passes regular poison
    b.log(f"{p.name}'s Synchronize activated!")
    if b.set_status(source, status, source=p, effect="ability"):
        _shown(p)       # Showdown gen 3: no message of its own; only the passed status names it


def _rockhead_damage(b, p, st, damage, source, effect):
    if effect == "recoil":
        return 0
    return None


def _raindish_residual(b: "Battle", p: "Pokemon", st):
    if b.field.weather == "raindance":
        if b.heal(p, p.maxhp // 16, effect="raindish"):
            b.log(f"{p.name}'s Rain Dish restored its HP")
            _shown(p)


def _damp_try_move(b: "Battle", p: "Pokemon", st, move: "ActiveMove", source: "Pokemon"):
    # attached to any active Pokemon; checked by the battle for both sides
    if move.id in ("explosion", "selfdestruct"):
        b.log(f"{p.name}'s Damp prevents {source.name} from using {move.name}!")
        _shown(p)
        return False
    return None


def _pressure_deduct(b, p, st, move, source):
    return 1


def _pressure_start(b: "Battle", p: "Pokemon", st) -> None:
    # Showdown gen 3 announces Pressure to its owner only (addSplit, silent for the opponent): not public
    b.log(f"{p.name} is exerting its pressure!")


def _serenegrace_modify_move(b: "Battle", p: "Pokemon", st, move: "ActiveMove"):
    move.secondary_multiplier = 2


def _sturdy_try_hit(b: "Battle", p: "Pokemon", st, move: "ActiveMove", source: "Pokemon"):
    if move.ohko:
        b.log(f"{p.name}'s Sturdy blocks the OHKO move!")
        _shown(p)
        return "absorbed"
    return None


ABILITIES: dict[str, dict[str, Any]] = {
    "arenatrap": {},          # trapping is evaluated in Battle.is_trapped
    "magnetpull": {},
    "battlearmor": {"blocks_crit": True},
    "shellarmor": {"blocks_crit": True},
    "blaze": _pinch("Fire"),
    "overgrow": _pinch("Grass"),
    "swarm": _pinch("Bug"),
    "torrent": _pinch("Water"),
    "chlorophyll": _weather_speed("sunnyday"),
    "swiftswim": _weather_speed("raindance"),
    "clearbody": {"on_try_boost": _clearbody_try_boost},
    "keeneye": {"on_try_boost": _keeneye_try_boost},
    "damp": {"on_any_try_move": _damp_try_move},
    "earlybird": {},          # handled in Battle._before_move
    "effectspore": {"on_damaging_hit": _effectspore_hit},
    "poisonpoint": _contact_status("psn", 1, 3),
    "flashfire": {"on_try_hit": _flashfire_try_hit},
    "guts": {"on_modify_atk": _guts, "ignores_burn": True},
    "illuminate": {},
    "immunity": _status_block("psn", "tox"),
    "insomnia": _status_block("slp"),
    "innerfocus": {"on_try_add_volatile": _innerfocus_try_volatile},
    "owntempo": {"on_try_add_volatile": _owntempo_try_volatile},
    "oblivious": {},
    "intimidate": {"on_start": _intimidate_start},
    "levitate": {"on_immunity": _levitate_immunity},
    "lightningrod": {},       # redirection only matters in doubles
    "magmaarmor": {"on_immunity": _magmaarmor_immunity, **_status_block("frz")},
    "marvelscale": {"on_modify_def": _marvelscale},
    "naturalcure": {"on_switch_out": _naturalcure_switch_out},
    "pressure": {"on_deduct_pp": _pressure_deduct, "on_start": _pressure_start},
    "purepower": {"on_modify_atk": _purepower},
    "raindish": {"on_residual": _raindish_residual},
    "rockhead": {"on_damage": _rockhead_damage},
    "sandstream": {"on_start": _sandstream_start},
    "sandveil": {"on_immunity": _sandveil_immunity, "on_modify_accuracy": _sandveil_accuracy},
    "serenegrace": {"on_modify_move": _serenegrace_modify_move},
    "sturdy": {"on_try_hit": _sturdy_try_hit},
    "synchronize": {"on_after_set_status": _synchronize_after_status},
    "thickfat": {"on_foe_base_power": _thickfat},
    "trace": {"on_start": _trace_start},
    "truant": {"on_switch_in": _truant_switch_in, "on_before_move": _truant_before_move, "on_residual": _truant_residual},
    "voltabsorb": {"on_try_hit": _voltabsorb_try_hit},
    "waterabsorb": {"on_try_hit": _waterabsorb_try_hit},
}
