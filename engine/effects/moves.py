"""Move-specific logic for pool moves whose behaviour is not fully declarative.

Hooks (all optional), called by :class:`engine.battle.Battle`:

    before_turn(b, user, move)                       at the start of the turn (Focus Punch)
    on_modify_move(b, user, move)                    mutate the ActiveMove before targeting
    on_base_power(b, user, st, bp, move, target)     the move's own BasePower modifier (calls b.chain_modify)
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

from ..dex import PHYSICAL_TYPES

if TYPE_CHECKING:
    from ..battle import ActiveMove, Battle
    from ..state import Pokemon

# Moves Encore cannot lock in.  Showdown uses the ``failencore`` move flag; this set covers pools whose data
# predates the flag.  Sleep Talk is NOT in it: Encore can lock a Pokemon into Sleep Talk.
NO_ENCORE = {"encore", "mimic", "mirrormove", "sketch", "struggle", "transform"}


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
def _counter_like(b: "Battle", user: "Pokemon", target: "Pokemon", special: bool):
    def qualifies(d):
        # (gen 1 Counter, Normal and Fighting moves only, is counter_rule=gen1's own path; this is the gen 2-3 rule
        # whatever the pool)
        if b.rules["category_rule"] == "by_move":   # gen 4+: the recorded category decides, Hidden Power included
            return d["category"] == ("Special" if special else "Physical")
        if special:
            return d["category"] == "Special" and d["base_id"] != "hiddenpower"
        return d["category"] == "Physical" or d["base_id"] == "hiddenpower"
    hits = [d for d in user.damage_taken_this_turn if d["source"] is not None and d["source"].side is not user.side and qualifies(d)]
    if not hits:
        return False
    last = hits[-1]
    src = last["source"]
    if src is not target or src.fainted or not src.is_active:
        return False
    if b.rules["counter_last_move"] and src.last_move != last["move"]:
        # Showdown gen 2 counter / mirrorcoat damageCallback: the hit must come from the attacker's lastMove, so a
        # move called by Sleep Talk (lastMove stays Sleep Talk) cannot be countered (differential gen2ou case 171)
        return False
    return 2 * last["damage"]


def _counter_damage(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove"):
    if b.rules["counter_rule"] == "gen1":
        # Showdown gen 1 Counter: twice the last damage dealt in the battle, if the foe's side last used a damaging
        # Normal / Fighting move and did not last select Counter (even across switches)
        last = target.side.last_used_move
        mv = b.dex.moves.get(last) if last else None
        counterable = mv is not None and mv.type in ("Normal", "Fighting") and mv.base_power > 0
        if target.side.last_enemy_selected != "counter" and counterable and b.last_damage > 0:
            return 2 * b.last_damage
        return False
    return _counter_like(b, user, target, special=False)


def _mirrorcoat_damage(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove"):
    return _counter_like(b, user, target, special=True)


def _superfang_damage(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    return max(1, target.hp // 2)


# ------------------------------------------------------------------ gen 1-2 additions
def _partialtrap_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move: "ActiveMove"):
    """Wrap / Clamp / Fire Spin / Bind: lock the user (gen 1 rule) or start the chip timer (gen 2+)."""
    if target.fainted:              # the hit knocked it out: nothing is trapped and the user is not locked in
        user.volatiles.pop("partialtrappinglock", None)
        return None
    if b.rules["partial_trap"] == "gen1_skip":
        # Showdown gen 1: the user is locked in for 2-5 uses (residual timer) repeating the first damage; every use,
        # the last one included, (re)starts a 2-turn partiallytrapped on the target (the move's volatileStatus,
        # partiallytrapped.onRestart; the turn-start cleanup ends it once the lock is gone: wide differential gen1ou
        # case 1500721)
        lock = user.volatiles.get("partialtrappinglock")
        if lock is None:
            turns = b.rng.sample([2, 2, 2, 3, 3, 3, 4, 5])
            lock = user.volatiles["partialtrappinglock"] = {
                "move": move.id, "duration": turns, "total": turns, "damage": getattr(move, "last_damage", 0), "locked": target}
            target.volatiles["partiallytrapped"] = {"source": user, "move": move.name, "duration": 2}
            b.log(f"{target.name} was trapped by {move.name}!")
        st = target.volatiles.setdefault("partiallytrapped", {"source": user, "move": move.name})
        st["duration"], st["source"] = 2, user
    else:
        st = target.volatiles.get("partiallytrapped")
        if st is not None:
            st["move"] = move.name
    return None


def _bellydrum_hit(b: "Battle", user: "Pokemon", target, move):
    if b.rules["damage_formula"] == "gen2":
        return _bellydrum_gen2(b, user)
    if user.hp * 2 <= user.maxhp or user.boosts["atk"] >= 6:
        return _fail(b, "But it failed!")
    b.direct_damage(user, user.maxhp // 2)
    user.boosts["atk"] = 6
    if b.gen1_mod_stats():                   # gen 1 damage reads the stored modified stat: it must follow the stage
        user.mod_stats["atk"] = min(999, user.stats["atk"] * 4)
    b.log(f"{user.name} cut its own HP and maximized its Attack!")
    return None


def _swagger_try_hit_gen2(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    # Showdown gen 2 swagger.onTryHit: misses if the target's Attack is already +6 or at 999
    if b.rules["damage_formula"] == "gen2" and target is not user and (
            target.boosts["atk"] >= 6 or b.old_stat(target, "atk", noburn=True) == 999):
        return _fail(b, f"{user.name}'s attack missed!")
    return None


def _bellydrum_gen2(b: "Battle", user: "Pokemon"):
    """Showdown gen 2 Belly Drum: at half HP or less it still raises Attack by 2 (and fails); otherwise it pays
    half HP and raises Attack two stages at a time only while the stat stays below 999."""
    if user.boosts["atk"] >= 6:
        return _fail(b, "But it failed!")
    if user.hp * 2 <= user.maxhp:
        b.boost(user, {"atk": 2}, source=user, effect=None)
        return _fail(b, "But it failed!")
    b.direct_damage(user, user.maxhp // 2)
    original = cur = user.boosts["atk"]
    while cur < 6:
        loop = cur
        cur += 1
        if cur < 6:
            cur += 1
        user.boosts["atk"] = loop
        if b.old_stat(user, "atk", noburn=True) < 999:
            user.boosts["atk"] = cur
            continue
        user.boosts["atk"] = cur - 1
        break
    gained = user.boosts["atk"] - original
    user.boosts["atk"] = original
    b.boost(user, {"atk": gained}, source=user, effect=None)
    return None


def _gen1_recover_hit(b: "Battle", user: "Pokemon", target, move):
    """Gen 1 Recover / Soft-Boiled (Showdown gen 1 mod, which removes the declarative heal): half max HP, failing
    at full HP and when the user is exactly 255 or 511 below max HP (unless its HP is a multiple of 256)."""
    if move.heal:
        return None                       # gen 2+ data: the ordinary heal path handles it
    missing = user.maxhp - user.hp
    if missing == 0 or (missing in (255, 511) and user.hp % 256 != 0):
        return _fail(b, "But it failed!")
    b.heal(user, user.maxhp // 2, effect=move)
    return None


def _weather_heal_hit(b: "Battle", user: "Pokemon", target, move):
    w = b.field.weather
    frac = (2, 3) if w == "sunnyday" else (1, 4) if w in ("raindance", "sandstorm", "hail") else (1, 2)
    if not b.heal(user, (user.maxhp * frac[0]) // frac[1], effect=move):
        return _fail(b, f"{user.name}'s HP is full!")
    return None


def _nightmare_try_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    if target.status != "slp" or "nightmare" in target.volatiles:
        return _fail(b, "But it failed!")
    return None


def _present_modify(b: "Battle", user: "Pokemon", move: "ActiveMove") -> None:
    # Showdown present.onModifyMove: random(10) < 2 heals the target 1/4 (through the normal hit checks), < 6 is
    # 40 BP, < 9 is 80 BP, else 120 BP.  The heal sets move.infiltrates, which the gen 2 and gen 3-4 Substitutes do
    # not check: against a Substitute it fails (Battle._hit_once; differential gen2ou case 1700620)
    roll = b.rng.range(0, 10)
    if roll < 2:
        move.category = "Status"
        move.ignore_immunity = False          # still a Normal-type hit for immunity (Ghost) purposes
        move.heal = (1, 4)
        move.base_power = 0
    else:
        move.base_power = 40 if roll < 6 else 80 if roll < 9 else 120


def _triattack_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    # Showdown: gen 1 Tri Attack has no effect. The gen 2 mod samples statusRoll from (par, frz, brn) on the hit and
    # applies it with the 20% secondary, i.e. floor(20 * 255 / 100) = 51/256; gen 3+ rolls 20%, then samples from
    # (brn, par, frz). The list orders matter only for a pinned RNG (labeled differential mode, gen2ou)
    rule = b.rules["accuracy_rule"]
    if target.fainted or rule == "gen1":
        return None
    if rule == "gen2":
        status = b.rng.sample(["par", "frz", "brn"])
        if status == "brn" and target.status == "frz":
            # gen 2 frz.onAfterMoveSecondary: a "brn" statusRoll thaws the target whether or not the secondary
            # succeeds (differential gen2ou case 104, labeled mode)
            b.cure_status(target)
            return None
        if not b.rng.chance(51, 256):
            return None
    elif b.rng.chance(20, 100):
        status = b.rng.sample(["brn", "par", "frz"])
    else:
        return None
    b.set_status(target, status, source=user, effect=move)
    return None


def _imprison_try_hit(b: "Battle", user: "Pokemon", target, move):
    # Showdown gen 3-4: fails unless a foe knows at least one of the user's moves
    foe = user.foe
    if foe is None or foe.fainted or not any(foe.shares_move(m.id) for m in user.moves if m.id != "struggle"):
        return _fail(b, "But it failed!")
    return None


def _destinybond_try(b: "Battle", user: "Pokemon", target, move):
    # Showdown gen 3-6 onPrepareHit: an existing bond is removed, then the move sets a fresh one
    user.volatiles.pop("destinybond", None)
    return None


def _endeavor_try(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    if target is None or user.hp >= target.hp:
        return _fail(b, "But it failed!")
    return None


def _endeavor_damage(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    return target.hp - user.hp


def _psywave_damage(b: "Battle", user: "Pokemon", target, move):
    return max(1, (b.rng.range(50, 151) * user.level) // 100)


def _return_base_power(b, user: "Pokemon", target, move):
    return max(1, (user.happiness * 10) // 25)      # happiness is clamped to 0-255 -> at most 102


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


def _beatup_modify(b: "Battle", user: "Pokemon", move: "ActiveMove") -> None:
    """Gen 3 Beat Up (Showdown gen 3 moves.ts): typeless and special, one hit per party member that is
    neither fainted nor statused, in the side's slot order.  Each hit goes through the normal pipeline
    (Protect, accuracy, Substitute per hit, crits, Light Screen); Battle.get_damage swaps in that
    member's base Attack against the target's base Defense."""
    move.type = "???"
    if b.rules["category_rule"] != "by_move":
        move.category = "Special"       # by_move: the per-move category (Physical) already set on the ActiveMove
    move.beatup_allies = [m for m in user.side.slot_order if not m.fainted and not m.status]
    move.multihit = len(move.beatup_allies)


def _beatup_base_power(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    allies = getattr(move, "beatup_allies", None)
    if allies is None:            # outside a real use (e.g. a damage estimate): plain 10 power
        return move.base_power
    return 10 if allies else None


# ------------------------------------------------------------------ type / accuracy tweaks
def _struggle_modify(b: "Battle", user, move: "ActiveMove") -> None:
    if b.rules["struggle"] == "gen1_normal":
        move.recoil = (1, 2)      # Normal-type, half the damage dealt as recoil
    else:
        move.type = "???"         # gen 2-3: typeless, 1/4 recoil (from data)


def _hiddenpower_modify(b, user, move: "ActiveMove") -> None:
    # Showdown: type and power from the user's IVs (Pokemon.hp_type / hp_power), for the plain move and the typed
    # variants alike; gen 1-3 then take the category from the type
    move.type = user.hp_type
    move.base_power = user.hp_power
    if b.rules["category_rule"] == "by_move":
        move.category = "Special"       # gen 4+: Hidden Power is always special
    else:
        move.category = "Physical" if move.type in PHYSICAL_TYPES else "Special"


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


def _solarbeam_on_base_power(b: "Battle", user, st, bp: int, move: "ActiveMove", target) -> None:
    if b.field.weather in ("raindance", "sandstorm", "hail"):
        b.chain_modify(0.5)       # part of the BasePower chain (Showdown onBasePower)


# ------------------------------------------------------------------ self-targeting utility moves
def _rest_try(b: "Battle", user: "Pokemon", target, move):
    # gen 2 (Showdown gen 2 rest.onTry): only full HP fails, so a sleeping Pokemon can Rest again via Sleep Talk
    asleep_fails = user.status == "slp" and b.rules["sleep_rule"] != "gen2"
    missing = user.maxhp - user.hp
    # gen 1 recovery glitch (Showdown gen 1 rest): fails 255 or 511 HP below max unless HP is a multiple of 256
    glitch = b.rules["sleep_rule"] == "gen1" and missing in (255, 511) and user.hp % 256 != 0
    if user.hp >= user.maxhp or asleep_fails or glitch or user.has_ability("insomnia", "vitalspirit"):
        return _fail(b, "But it failed!")
    return None


def _rest_hit(b: "Battle", user: "Pokemon", target, move):
    # Showdown gen 2 rest.onHit: an already sleeping Pokemon (Rest via Sleep Talk) only gets a new sleep counter, so
    # its sleep-bound volatiles (Nightmare) go on (wide differential gen2ou case 700847); gen 3 Rest fails while asleep
    if user.status and user.status != "slp":
        b.cure_status(user, silent=True)
    user.status = "slp"
    # Showdown: Rest sets time 3 (gen 2+, the Pokemon acts on the 3rd attempt) or 2 (gen 1, where the waking
    # turn is lost); the sleep's source is the user itself, so Sleep Clause Mod ignores it.
    user.status_state = {"time": 2 if b.rules["sleep_rule"] == "gen1" else 3, "rest": True,
                         "self_inflicted": True, "skipped": 0}
    b.log(f"{user.name} went to sleep and became healthy!")
    b.heal(user, user.maxhp, effect="rest")
    b.update(user)
    return None


def _sleeptalk_try(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    if user.status != "slp":
        return _fail(b, "But it failed!")
    # gen 3 inherits gen 4's onTryHit: no Sleep Talk under Encore, or under a Choice lock from an earlier move
    if b.rules["sleep_rule"] == "gen3" and (
            "encore" in user.volatiles
            or ("choicelock" in user.volatiles and not getattr(move, "fresh_choice_lock", False))):
        return _fail(b, "But it failed!")
    options = [ms for ms in user.moves
               if ms.id != "sleeptalk" and not b.dex.move(ms.id).has_flag("nosleeptalk")
               and not b.dex.move(ms.id).has_flag("charge")]
    if not options:
        return _fail(b, "But it failed!")
    choice = b.rng.sample(options)
    if choice.pp <= 0 and b.rules["sleep_rule"] != "gen2":     # gen 2 Sleep Talk calls a move with no PP left
        return _fail(b, f"{user.name} has no PP left for {b.dex.move(choice.id).name}!")
    # the opponent sees "X used Surf! [from] Sleep Talk": one of its own moves is now public (--observe pass)
    user.revealed_moves.add(choice.id)
    # Showdown: Pressure against the called move is charged to Sleep Talk (the calling move)
    b.use_move(user, b.dex.move(choice.id), source_effect="sleeptalk", pressure_slot=user.get_move_slot("sleeptalk"))
    return "done"


def _refresh_hit(b: "Battle", user: "Pokemon", target, move):
    if user.status in ("brn", "par", "psn", "tox"):
        b.cure_status(user)
        return None
    return _fail(b, "But it failed!")


def _team_cure_hit(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    b.log("A bell chimed!" if move.id == "healbell" else "A soothing aroma wafted through the area!")
    for m in user.side.team:
        if not m.fainted and m.status:
            b.cure_status(m)
    return None


def _substitute_try_hit(b: "Battle", user: "Pokemon", target, move):
    if "substitute" in user.volatiles:
        return _fail(b, f"{user.name} already has a substitute!")
    gen1 = b.rules["substitute_rule"] == "gen1"
    # gen 1 (Showdown gen 1 substitute): only fails below a quarter; at exactly a quarter the user faints
    if (user.hp * 4 < user.maxhp) if gen1 else (user.hp * 4 <= user.maxhp or user.maxhp == 1):
        return _fail(b, "But it does not have enough HP left to make a substitute!")
    return None


def _substitute_hit(b: "Battle", user: "Pokemon", target, move):
    cost = user.maxhp // 4
    gen1 = b.rules["substitute_rule"] == "gen1"
    if not gen1 or user.maxhp > 3:
        b.direct_damage(user, cost)
    if user.fainted:
        return None
    # gen 1: the doll has floor(max HP / 4) + 1 HP and ends a partial trap on the user
    user.volatiles["substitute"] = {"hp": cost + 1 if gen1 else cost}
    if gen1:
        user.volatiles.pop("partiallytrapped", None)
    b.log(f"{user.name} put in a substitute!")
    return None


def _stall_try_hit(b: "Battle", user: "Pokemon", target, move: "ActiveMove"):
    # Protect/Endure fail if the user moves last, and on failed consecutive-use rolls.
    if not b.queue:
        return _fail(b, "But it failed!")
    if b.rules["substitute_rule"] == "gen2" and "substitute" in user.volatiles:
        return _fail(b, "But it failed!")    # gen 2 substitute.onTryPrimaryHit: stalling moves fail behind a doll
    st = user.volatiles.get("stall")
    if b.rules["protect_rule"] == "gen2":
        # Showdown gen 2 stall: floor(counter)/255 with the counter starting at 127 and halving on each success;
        # a failure leaves the counter in place until it expires
        if st is not None and not b.rng.chance(int(st["counter"]) or 127, 255):
            return _fail(b, "But it failed!")
        if st is None:
            user.volatiles["stall"] = {"counter": 127, "duration": 2}
        else:
            st["counter"] /= 2
            st["duration"] = 2
        return None
    counter = st["counter"] if st else 1
    if not b.rng.chance(1, counter):
        # Showdown gen 3-8 stall.onStallMove keeps the volatile on a failed roll (only gen 9 deletes it); it expires
        # at this turn's residual either way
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
    if b.gen1_mod_stats():
        b.recompute_mod_stats(user, status_drop=False)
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
    if target is not user and "substitute" in target.volatiles:
        # Showdown gen 2-4 (gen 4 mod curse.onModifyMove): a Ghost's Curse does nothing against a Substitute, so it
        # fails and costs no HP (wide differential gen2ou case 400130)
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
    if "encore" in target.volatiles or not last or last in NO_ENCORE or b.dex.move(last).has_flag("failencore"):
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


def _knockoff_on_base_power(b: "Battle", user: "Pokemon", st, bp: int, move: "ActiveMove", target) -> None:
    # knock_off_rule = modern (gen 6+): x1.5 against a target that still holds an item (the 65 power is move_numbers' job)
    if b.rules["knock_off_rule"] == "modern" and target is not None and target.item:
        b.chain_modify(1.5)


def _knockoff_after_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move, hit_sub: bool):
    if hit_sub or not target.item:
        return
    item = target.item
    target.item_consumed = item
    # gen 3-4 (Showdown master): an item it obtains later (Thief) is lost again each time it switches in (Battle._place)
    target.item_knocked_off = True
    target.revealed_item = True
    target.item = None
    b.log(f"{user.name} knocked off {target.name}'s {b.dex.items[item].name if item in b.dex.items else item}!")


def _thief_after_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move, hit_sub: bool):
    if hit_sub or b.rules["thief_secondary"]:
        return                  # thief_secondary: the steal is the move's secondary (_thief_secondary_hit)
    _thief_steal(b, user, target)


def _thief_secondary_hit(b: "Battle", user: "Pokemon", target: "Pokemon", move):
    # Showdown gen 2 mod: a 100% secondary's onHit. moveHit has already skipped a fainted target and made the
    # effect-chance roll (255/256 under the gen 2 rule); differential gen2ou case 229
    _thief_steal(b, user, target)


def _thief_steal(b: "Battle", user: "Pokemon", target: "Pokemon"):
    if user.item or not target.item:
        return
    user.item, user.stale_item = target.item, None
    target.revealed_item = True
    user.revealed_item = True
    target.item = None
    b.log(f"{user.name} stole {target.name}'s {b.dex.items[user.item].name if user.item in b.dex.items else user.item}!")


def _rapidspin_after_hit(b: "Battle", user: "Pokemon", target, move, hit_sub: bool):
    # a self effect in Showdown, so it also works when the hit lands on a Substitute
    if user.volatiles.pop("leechseed", None) is not None:
        b.log(f"{user.name} blew away Leech Seed!")
    if "spikes" in user.side.conditions:
        b.remove_side_condition(user.side, "spikes")
        b.log(f"{user.name} blew away the spikes!")
    if user.volatiles.pop("partiallytrapped", None) is not None:
        b.log(f"{user.name} was freed from the trap!")


def _haze_field(b: "Battle", user: "Pokemon", move):
    for side in b.sides:
        p = side.active
        if p and not p.fainted:
            p.boosts = {k: 0 for k in p.boosts}
            if b.gen1_mod_stats():
                b.recompute_mod_stats(p, status_drop=False)    # Showdown gen 1 clearBoosts: stored stats reset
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
    "beatup": {"on_modify_move": _beatup_modify, "base_power": _beatup_base_power},
    "struggle": {"on_modify_move": _struggle_modify},
    "hiddenpower": {"on_modify_move": _hiddenpower_modify},
    "thunder": {"on_modify_move": _thunder_modify},
    "solarbeam": {"on_try": _solarbeam_try, "on_base_power": _solarbeam_on_base_power},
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
    "knockoff": {"on_after_hit": _knockoff_after_hit, "on_base_power": _knockoff_on_base_power},
    "thief": {"on_after_hit": _thief_after_hit, "on_secondary_hit": _thief_secondary_hit},
    "rapidspin": {"on_after_hit": _rapidspin_after_hit},
    "haze": {"on_hit_field": _haze_field},
    "imprison": {"on_try_hit": _imprison_try_hit},
    "destinybond": {"on_try": _destinybond_try},
    "perishsong": {"on_hit_field": _perishsong_field},
    # gen 1-2 pool additions
    "mirrorcoat": {"damage": _mirrorcoat_damage},
    "superfang": {"damage": _superfang_damage},
    "bellydrum": {"on_hit": _bellydrum_hit},
    "moonlight": {"on_hit": _weather_heal_hit},
    "morningsun": {"on_hit": _weather_heal_hit},
    "synthesis": {"on_hit": _weather_heal_hit},
    "nightmare": {"on_try_hit": _nightmare_try_hit},
    "present": {"on_modify_move": _present_modify},
    "swagger": {"on_try_hit": _swagger_try_hit_gen2},
    "recover": {"on_hit": _gen1_recover_hit},
    "softboiled": {"on_hit": _gen1_recover_hit},
    "triattack": {"on_hit": _triattack_hit},
    **{m: {"on_hit": _partialtrap_hit} for m in ("wrap", "clamp", "firespin", "bind", "whirlpool", "sandtomb")},
}
