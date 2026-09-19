"""Move-specific logic for pool moves whose behaviour is not fully declarative.

Hooks (all optional), called by :class:`engine.battle.Battle`:

    before_turn(b, user, move)                       at the start of the turn (Focus Punch)
    on_modify_move(b, user, move)                    mutate the ActiveMove before targeting
    on_try(b, user, target, move) -> False|"done"|None   before any hit attempt
    on_try_immunity(b, user, target, move) -> False  extra immunity (Leech Seed vs Grass)
    on_try_hit(b, user, target, move) -> False       after accuracy, before the hit
    base_power(b, user, target, move) -> int
    damage(b, user, target, move) -> int|False       fixed-damage moves
    on_hit(b, user, target, move) -> False|None      after damage, on a real target
    on_hit_field(b, user, move) -> False|None        target == "all"
    on_after_hit(b, user, target, move, hit_sub)     after a successful hit (incl. Substitute)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..battle import ActiveMove, Battle
    from ..state import Pokemon

NO_ENCORE = {"assist", "copycat", "encore", "mefirst", "metronome", "mimic", "mirrormove",
             "naturepower", "sketch", "sleeptalk", "struggle", "transform"}


# ------------------------------------------------------------------ helpers
def _fail(b: "Battle", msg: str | None = None) -> bool:
    if msg:
        b.log(msg)
    return False


# ------------------------------------------------------------------ Focus Punch / Fake Out / Pursuit
def _focuspunch_before_turn(b: "Battle", user: "Pokemon", move: "ActiveMove") -> None:
    user.volatiles["focuspunch"] = {"duration": 1}
    b.log(f"{user.name} is tightening its focus!")


def _focuspunch_try(b: "Battle", user: "Pokemon", target, move):
    if user.hurt_this_turn:
        return _fail(b, f"{user.name} lost its focus and couldn't move!")
    return None


def _fakeout_try(b: "Battle", user: "Pokemon", target, move):
    if user.active_move_actions > 1:
        return _fail(b, "But it failed!")
    return None


def _pursuit_base_power(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove") -> int:
    if b.pursuit_target is target:
        return move.base_power * 2
    return move.base_power


# ------------------------------------------------------------------ fixed / variable damage
def _counter_damage(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove"):
    hits = [d for d in user.damage_taken_this_turn
            if d["source"] is not None and d["source"].side is not user.side
            and (d["category"] == "Physical" or d["base_id"] == "hiddenpower")]
    if not hits:
        return False
    last = hits[-1]
    src = last["source"]
    if src is not target or src.fainted or not src.is_active:
        return False
    return 2 * last["damage"]


def _endeavor_try(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    if target is None or user.hp >= target.hp:
        return _fail(b, "But it failed!")
    return None


def _endeavor_damage(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    return target.hp - user.hp


def _psywave_damage(b: "Battle", user: "Pokemon", target, move):
    return max(1, (b.rng.range(50, 151) * user.level) // 100)


def _return_base_power(b, user: "Pokemon", target, move):
    return max(1, (user.happiness * 10) // 25)


def _reversal_base_power(b, user: "Pokemon", target, move):
    ratio = max((user.hp * 48) // user.maxhp, 1)
    if ratio < 2:
        return 200
    if ratio < 5:
        return 150
    if ratio < 10:
        return 100
    if ratio < 17:
        return 80
    if ratio < 33:
        return 40
    return 20


def _beatup_try(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove"):
    participants = [m for m in user.side.team if not m.fainted and not m.status]
    if not participants or target is None or target.fainted:
        return _fail(b, "But it failed!")
    hits = 0
    for member in participants:
        if target.fainted or user.fainted:
            break
        atk = member.species.base_stats["atk"]
        df = max(1, target.species.base_stats["def"])
        base = (((2 * user.level) // 5 + 2) * 10 * atk // df) // 50 + 2
        dmg = max(1, b.rng.damage_roll(base))
        b.log(f"{member.name}'s attack!")
        if "substitute" in target.volatiles:
            b.damage_substitute(target, dmg, user, move)
        else:
            b.damage(target, dmg, source=user, effect=move)
        hits += 1
    b.log(f"Hit {hits} time(s)!")
    return "done"


# ------------------------------------------------------------------ type / accuracy tweaks
def _struggle_modify(b: "Battle", user, move: "ActiveMove") -> None:
    if b.rules["struggle"] == "gen1_normal":
        move.recoil = (1, 2)      # Normal-type, half the damage dealt as recoil
    else:
        move.type = "???"         # gen 2-3: typeless, 1/4 recoil (from data)


def _hiddenpower_modify(b, user, move: "ActiveMove") -> None:
    # Untyped Hidden Power (no IV-derived type available): Showdown gen 3 falls back to Dark.
    move.type = "Dark"
    move.category = "Special"
    move.base_power = 70


def _thunder_modify(b: "Battle", user, move: "ActiveMove") -> None:
    if b.field.weather == "raindance":
        move.accuracy = True
    elif b.field.weather == "sunnyday":
        move.accuracy = 50


def _solarbeam_try(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    if "twoturnmove" in user.volatiles:
        user.volatiles.pop("twoturnmove")
        return None
    if b.field.weather == "sunnyday":
        return None
    user.volatiles["twoturnmove"] = {"move": "solarbeam", "duration": 2}
    b.log(f"{user.name} took in sunlight!")
    return "charging"


def _solarbeam_base_power(b: "Battle", user, target, move: "ActiveMove") -> int:
    if b.field.weather in ("raindance", "sandstorm", "hail"):
        return b.modify(move.base_power, 0.5)
    return move.base_power


# ------------------------------------------------------------------ self-targeting utility moves
def _rest_try(b: "Battle", user: "Pokemon", target, move):
    if user.hp >= user.maxhp or user.status == "slp" or user.has_ability("insomnia", "vitalspirit"):
        return _fail(b, "But it failed!")
    return None


def _rest_hit(b: "Battle", user: "Pokemon", target, move):
    if user.status:
        b.cure_status(user, silent=True)
    user.status = "slp"
    user.status_state = {"time": 3, "rest": True}
    b.log(f"{user.name} went to sleep and became healthy!")
    b.heal(user, user.maxhp, effect="rest")
    b.update(user)
    return None


def _sleeptalk_try(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    if user.status != "slp":
        return _fail(b, "But it failed!")
    options = [ms for ms in user.moves
               if ms.id != "sleeptalk" and not b.dex.move(ms.id).has_flag("nosleeptalk")
               and not b.dex.move(ms.id).has_flag("charge")]
    if not options:
        return _fail(b, "But it failed!")
    choice = b.rng.sample(options)
    if choice.pp <= 0:
        return _fail(b, f"{user.name} has no PP left for {b.dex.move(choice.id).name}!")
    b.use_move(user, b.dex.move(choice.id), source_effect="sleeptalk")
    return "done"


def _refresh_hit(b: "Battle", user: "Pokemon", target, move):
    if user.status in ("brn", "par", "psn", "tox"):
        b.cure_status(user)
        return None
    return _fail(b, "But it failed!")


def _team_cure_hit(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    b.log(f"A bell chimed!" if move.id == "healbell" else "A soothing aroma wafted through the area!")
    for m in user.side.team:
        if not m.fainted and m.status:
            b.cure_status(m)
    return None


def _substitute_try_hit(b: "Battle", user: "Pokemon", target, move):
    if "substitute" in user.volatiles:
        return _fail(b, f"{user.name} already has a substitute!")
    if user.hp * 4 <= user.maxhp or user.maxhp == 1:
        return _fail(b, "But it does not have enough HP left to make a substitute!")
    return None


def _substitute_hit(b: "Battle", user: "Pokemon", target, move):
    cost = user.maxhp // 4
    b.direct_damage(user, cost)
    user.volatiles["substitute"] = {"hp": cost}
    b.log(f"{user.name} put in a substitute!")
    return None


def _stall_try_hit(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    # Protect/Endure fail if the user moves last, and on failed consecutive-use rolls.
    if not b.queue:
        return _fail(b, "But it failed!")
    st = user.volatiles.get("stall")
    counter = st["counter"] if st else 1
    if not b.rng.chance(1, counter):
        user.volatiles.pop("stall", None)
        return _fail(b, "But it failed!")
    user.volatiles["stall"] = {"counter": min(counter * 2, 8), "duration": 2}
    return None


def _protect_hit(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    # the volatile itself is added by the generic volatileStatus path
    b.log(f"{user.name} {'protected itself' if move.id == 'protect' else 'braced itself'}!")
    return None


def _batonpass_try_hit(b: "Battle", user: "Pokemon", target, move):
    if not user.side.switch_candidates():
        return _fail(b, "But it failed!")
    return None


def _batonpass_hit(b: "Battle", user: "Pokemon", target, move):
    b.request_self_switch(user, copy_volatiles=True)
    return None


def _psychup_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    user.boosts = dict(target.boosts)
    b.log(f"{user.name} copied {target.name}'s stat changes!")
    return None


def _painsplit_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    avg = max(1, (user.hp + target.hp) // 2)
    b.set_hp(target, avg)
    b.set_hp(user, avg)
    b.log("The battlers shared their pain!")
    return None


def _meanlook_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    if not b.add_volatile(target, "trapped", source=user):
        return _fail(b, "But it failed!")
    b.log(f"{target.name} can no longer escape!")
    return None


def _curse_modify(b, user: "Pokemon", move: "ActiveMove") -> None:
    if not user.has_type("Ghost"):
        move.target = "self"


def _curse_try_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    if target is not user and "curse" in target.volatiles:
        return _fail(b, "But it failed!")
    return None


def _curse_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    if target is user:
        if not b.boost(user, {"atk": 1, "def": 1, "spe": -1}, source=user, effect=move):
            return _fail(b)
        return None
    b.direct_damage(user, user.maxhp // 2)
    target.volatiles["curse"] = {"source": user}
    b.log(f"{user.name} cut its own HP and laid a curse on {target.name}!")
    return None


def _encore_try_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove"):
    last = target.last_move
    if "encore" in target.volatiles or not last or last in NO_ENCORE:
        return _fail(b, "But it failed!")
    slot = target.get_move_slot(last)
    if slot is None or slot.pp <= 0:
        return _fail(b, "But it failed!")
    move.volatile_state = {"move": last}
    return None


def _leechseed_try_immunity(b, user, target: "Pokemon", move):
    if target.has_type("Grass"):
        return False
    return None


def _leechseed_try_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove"):
    if "leechseed" in target.volatiles:
        return _fail(b, "But it failed!")
    move.volatile_state = {"source_side": user.side}
    return None


def _brickbreak_try_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    foe = user.side.foe
    for sc in ("reflect", "lightscreen"):
        if sc in foe.conditions:
            b.remove_side_condition(foe, sc)
            b.log(f"{user.name} shattered {foe.name}'s {sc}!")
    return None


def _knockoff_after_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move, hit_sub: bool):
    if hit_sub or not target.item:
        return
    item = target.item
    target.item_consumed = item
    target.item = None
    b.log(f"{user.name} knocked off {target.name}'s {b.dex.items[item].name if item in b.dex.items else item}!")


def _thief_after_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move, hit_sub: bool):
    if hit_sub or user.item or not target.item:
        return
    user.item = target.item
    target.item = None
    b.log(f"{user.name} stole {target.name}'s {b.dex.items[user.item].name if user.item in b.dex.items else user.item}!")


def _rapidspin_after_hit(b: "Battle", user: "Pokemon", target, move, hit_sub: bool):
    if user.volatiles.pop("leechseed", None) is not None:
        b.log(f"{user.name} blew away Leech Seed!")
    if "spikes" in user.side.conditions:
        b.remove_side_condition(user.side, "spikes")
        b.log(f"{user.name} blew away the spikes!")


def _haze_field(b: "Battle", user: "Pokemon", move):
    for side in b.sides:
        p = side.active
        if p and not p.fainted:
            p.boosts = {k: 0 for k in p.boosts}
    b.log("All stat changes were eliminated!")
    return None


def _perishsong_field(b: "Battle", user: "Pokemon", move):
    affected = False
    for side in b.sides:
        p = side.active
        if p and not p.fainted and "perishsong" not in p.volatiles:
            p.volatiles["perishsong"] = {"duration": 4}
            affected = True
    if not affected:
        return _fail(b, "But it failed!")
    b.log("All Pokemon hearing the song will faint in three turns!")
    return None


MOVES: dict[str, dict[str, Any]] = {
    "focuspunch": {"before_turn": _focuspunch_before_turn, "on_try": _focuspunch_try},
    "fakeout": {"on_try": _fakeout_try},
    "pursuit": {"base_power": _pursuit_base_power},
    "counter": {"damage": _counter_damage},
    "endeavor": {"on_try": _endeavor_try, "damage": _endeavor_damage},
    "psywave": {"damage": _psywave_damage},
    "return": {"base_power": _return_base_power},
    "reversal": {"base_power": _reversal_base_power},
    "beatup": {"on_try": _beatup_try},
    "struggle": {"on_modify_move": _struggle_modify},
    "hiddenpower": {"on_modify_move": _hiddenpower_modify},
    "thunder": {"on_modify_move": _thunder_modify},
    "solarbeam": {"on_try": _solarbeam_try, "base_power": _solarbeam_base_power},
    "rest": {"on_try": _rest_try, "on_hit": _rest_hit},
    "sleeptalk": {"on_try": _sleeptalk_try},
    "refresh": {"on_hit": _refresh_hit},
    "healbell": {"on_hit": _team_cure_hit},
    "aromatherapy": {"on_hit": _team_cure_hit},
    "substitute": {"on_try_hit": _substitute_try_hit, "on_hit": _substitute_hit, "manual_volatile": True},
    "protect": {"on_try_hit": _stall_try_hit, "on_hit": _protect_hit},
    "endure": {"on_try_hit": _stall_try_hit, "on_hit": _protect_hit},
    "batonpass": {"on_try_hit": _batonpass_try_hit, "on_hit": _batonpass_hit},
    "psychup": {"on_hit": _psychup_hit},
    "painsplit": {"on_hit": _painsplit_hit},
    "meanlook": {"on_hit": _meanlook_hit},
    "curse": {"on_modify_move": _curse_modify, "on_try_hit": _curse_try_hit, "on_hit": _curse_hit, "manual_volatile": True},
    "encore": {"on_try_hit": _encore_try_hit},
    "leechseed": {"on_try_immunity": _leechseed_try_immunity, "on_try_hit": _leechseed_try_hit},
    "brickbreak": {"on_try_hit": _brickbreak_try_hit},
    "knockoff": {"on_after_hit": _knockoff_after_hit},
    "thief": {"on_after_hit": _thief_after_hit},
    "rapidspin": {"on_after_hit": _rapidspin_after_hit},
    "haze": {"on_hit_field": _haze_field},
    "perishsong": {"on_hit_field": _perishsong_field},
}
