"""Real-Showdown bot client, part 1: an engine Battle rebuilt from what a Showdown client can see.

Our bot decides from an engine Battle (its policies read ``engine.observe`` views and the search copies the battle;
``determinize`` redraws everything hidden). A client on a real Showdown server has no engine: it has poke-env's
battle object, built from the protocol. ``view_battle`` copies that public state into a fresh engine Battle:

* our side: the team we sent (its sets are known), with exact HP, PP, status, boosts, volatiles and the active slot;
* the opponent: revealed Pokemon with their species, HP percentage, status, boosts, revealed moves and active slot;
  unrevealed slots get placeholder sets, which the search redraws (determinize) for every guessed world.

Nothing is run through the engine's switch-in code (no Intimidate, no weather setters): the fields are written as
Showdown reports them. ``order_for`` turns the bot's engine Action back into a poke-env order.

Known gaps (the fidelity check measures them, see bridge/bot_check.py): the opponent's exact HP and boosts are
rounded to what Showdown shows, the weather and side-condition durations are not reported by Showdown, and volatile
counters (Substitute HP, turns left) are missing. Items and abilities of the opponent appear only once revealed.
"""
from __future__ import annotations

import random

from bridge.engine_battle import _rules_and_dex, to_pokemon_set
from bridge.teams import to_id

# poke-env enum -> engine names (engine/observe.py, engine/state.py)
STATUS = {"BRN": "brn", "PAR": "par", "PSN": "psn", "TOX": "tox", "SLP": "slp", "FRZ": "frz"}
SIDE_CONDITIONS = {"SPIKES": "spikes", "LIGHT_SCREEN": "lightscreen", "REFLECT": "reflect",
                   "SAFEGUARD": "safeguard", "MIST": "mist"}
# poke-env Effect -> engine public volatile (engine/observe.py PUBLIC_VOLATILES)
VOLATILES = {"SUBSTITUTE": "substitute", "CONFUSION": "confusion", "LEECH_SEED": "leechseed",
             "TAUNT": "taunt", "ENCORE": "encore", "TORMENT": "torment", "CURSE": "curse",
             "IMPRISON": "imprison", "DESTINY_BOND": "destinybond", "FOCUS_PUNCH": "focuspunch",
             "TRAPPED": "trapped", "PARTIALLY_TRAPPED": "partiallytrapped", "PERISH0": "perishsong",
             "PERISH1": "perishsong", "PERISH2": "perishsong", "PERISH3": "perishsong"}
WEATHER = {"RAINDANCE": "raindance", "SUNNYDAY": "sunnyday", "SANDSTORM": "sandstorm", "HAIL": "hail"}
# placeholder species for unrevealed opponent slots (the search redraws them; any species the engine knows)
PLACEHOLDERS = ("snorlax", "gengar", "dragonite", "starmie", "tyranitar", "zapdos", "blissey", "jolteon",
                "vaporeon", "alakazam", "machamp", "heracross")
PLACEHOLDER_MOVE = "bodyslam"                 # in the engine's Gen 3 dex ("tackle" is not)


def _enum_name(x) -> str:
    return getattr(x, "name", str(x) if x is not None else "")


def _own_sets(team_dicts: list[dict], dex, gen: int, rules, rng: random.Random):
    from engine.hidden_power import normalize_set
    psets = []
    for s in team_dicts:
        pset = to_pokemon_set(s, dex, gen, rng)
        problems = normalize_set(pset, dex, rules)
        if problems:
            raise ValueError(f"{s['species']}: {'; '.join(problems)}")
        psets.append(pset)
    return psets


def _placeholder(dex, gen: int, rng: random.Random, rules, taken: set[str]):
    from engine.hidden_power import normalize_set
    sid = next(s for s in PLACEHOLDERS if s not in taken and s in dex.species)
    taken.add(sid)
    pset = to_pokemon_set({"name": sid, "species": sid, "item": "", "ability": "", "moves": [PLACEHOLDER_MOVE],
                           "nature": "hardy", "evs": None, "ivs": None, "gender": "", "shiny": False,
                           "level": rules["level"], "happiness": 255, "hp_type": ""}, dex, gen, rng)
    normalize_set(pset, dex, rules)
    return pset


def view_battle(pb, own_team: list[dict], fmt: str = "gen3ou", seed: int = 1, pp_used: dict | None = None):
    """Rebuild an engine Battle from poke-env battle ``pb``. ``own_team`` = the unpacked team we sent.

    ``pp_used`` counts our moves used per (species, move) in this battle (see bridge/bot_client.py).
    Our side is side 0 of the returned Battle; the opponent is side 1."""
    from engine.battle import Battle
    rules, dex, gen = _rules_and_dex(fmt)
    rng = random.Random(seed)
    own = _own_sets(own_team, dex, gen, rules, rng)
    revealed = list(pb.opponent_team.values())
    size = rules["team_size"]
    taken = {to_id(pk.species) for pk in revealed}
    foe = [foe_set(pk, dex, gen, rng, rules) for pk in revealed]
    while len(foe) < size:
        foe.append(_placeholder(dex, gen, rng, rules, taken))
    battle = Battle(dex, own, foe, seed=seed, rules=rules, log=False)
    battle.turn = pb.turn
    forced = pb.force_switch if isinstance(pb.force_switch, bool) else any(pb.force_switch or [])
    battle.phase = "switch" if forced else "move"      # a forced switch: our replacement is awaited (side 0)
    battle.awaiting = [0] if forced else []
    entries, req = _own_entries(pb)
    _sync_side(battle.sides[0], list(pb.team.values()), own=True, entries=entries, req=req, used=pp_used)
    _sync_side(battle.sides[1], revealed, own=False)
    _sync_field(battle, pb)
    _link_volatile_sources(battle)
    _mark_trapped(battle, bool(getattr(pb, "trapped", False)))
    return battle


def _mark_trapped(battle, trapped: bool) -> None:
    """Showdown's request says whether our active Pokemon is trapped (``trapped``: an ability such as Arena Trap, or a
    move such as Mean Look). The view may not know the trapper's ability, so it takes Showdown's word: the active holds
    a trap from the foe's active Pokemon, which the engine reads as ongoing while that Pokemon is on the field."""
    if not trapped:
        return
    ours = battle.sides[0].active
    foe = battle.sides[1].active
    if ours is None or foe is None or ours.fainted:
        return
    ours.volatiles.setdefault("trapped", {})["source"] = foe


def _link_volatile_sources(battle) -> None:
    """The public view does not send who set a volatile or how much of a substitute is left, so the rebuilt volatiles lack
    fields the engine reads. The engine needs them:
    Leech Seed's residual reads ``source_side`` (KeyError otherwise), and a partial or Mean Look trap counts as ongoing
    only while its source is on the field (a trap with no source is treated as permanent, so the engine refuses the
    switches the search then picks). Both can only be set by the other side, so the source is that side's active
    Pokemon: the trapper and the Leech Seed user are on the field while they hold the Pokemon."""
    for i in (0, 1):
        foe = battle.sides[1 - i].active
        for p in battle.sides[i].team:
            seed = p.volatiles.get("leechseed")
            if seed is not None and "source_side" not in seed:
                seed["source_side"] = battle.sides[1 - i]
            for vid in ("partiallytrapped", "trapped"):
                trap = p.volatiles.get(vid)
                if trap is not None and "source" not in trap and foe is not None:
                    trap["source"] = foe
            sub = p.volatiles.get("substitute")
            if sub is not None and "hp" not in sub:
                # Showdown does not report a substitute's HP: take a full one (gen 3 cost, maxhp // 4). It is an estimate.
                sub["hp"] = max(1, p.maxhp // 4)


def foe_set(pk, dex, gen: int, rng: random.Random, rules):
    """A revealed opponent Pokemon as a set: its species and the moves it has shown (the rest is redrawn)."""
    from engine.hidden_power import normalize_set
    moves = [to_id(m) for m in pk.moves][:4] or [PLACEHOLDER_MOVE]
    pset = to_pokemon_set({"name": pk.species, "species": pk.species, "item": "", "ability": "", "moves": moves,
                           "nature": "hardy", "evs": None, "ivs": None, "gender": "", "shiny": False,
                           "level": rules["level"], "happiness": 255, "hp_type": ""}, dex, gen, rng)
    normalize_set(pset, dex, rules)
    return pset


STATUS_IDS = {"brn", "par", "psn", "tox", "slp", "frz"}


def _own_entries(pb) -> tuple[dict, dict]:
    """Our side's entries of the latest ``|request|`` (keyed by species id), and the request itself.

    The request is Showdown's own account of our side: exact HP, status, item, and the PP of the active moves.
    poke-env's objects can lag it (a burn, or a PP after the move), so these fields are read from it."""
    req = getattr(pb, "last_request", None) or {}
    entries = (req.get("side") or {}).get("pokemon", []) or []
    return {to_id(e["details"].split(",")[0]): e for e in entries}, req


def _pp_key(move_id: str) -> str:
    """Hidden Power has one PP pool whatever its type."""
    return "hiddenpower" if move_id.startswith("hiddenpower") else move_id


def _apply_bench_pp(p, used: dict) -> None:
    """A Pokemon that is not active: its PP only changes when it uses a move, so it is its PP when it was last
    active less the moves counted since (bridge/bot_client.py counts them from the |move| lines)."""
    for ms in p.moves:
        ms.pp = max(0, ms.maxpp - used.get((p.species.id, _pp_key(ms.id)), 0))


def _apply_request(p, entry: dict, req: dict) -> None:
    cond = (entry.get("condition") or "").split()
    hp_text = cond[0] if cond else "0"
    hp = int(hp_text.split("/")[0]) if "/" in hp_text else 0
    p.fainted = hp <= 0 or "fnt" in cond
    p.hp = 0 if p.fainted else hp
    status = cond[1] if len(cond) > 1 else None
    p.status = status if (not p.fainted and status in STATUS_IDS) else None
    p.item = entry.get("item") or None
    if entry.get("active") and req.get("active"):
        # the request names Hidden Power generically; the engine set has the typed id (hiddenpowergrass)
        slot_ids = {_pp_key(ms.id): ms.id for ms in p.moves}
        active_moves = {slot_ids.get(_pp_key(to_id(m.get("id", ""))), to_id(m.get("id", ""))): m
                        for m in req["active"][0].get("moves", [])}
        for ms in p.moves:
            if ms.id in active_moves:
                # a disabled move is not usable, whatever its PP (Showdown's own list of legal moves)
                ms.pp = 0 if active_moves[ms.id].get("disabled") else int(active_moves[ms.id]["pp"])
            else:
                # Showdown leaves out a move it cannot use (no PP left): it must not stay usable in the view
                ms.pp = 0
        # A Choice item locks the Pokemon into the move it used: Showdown disables all its other moves. The lock is
        # not in poke-env's objects, so it is read from those disabled flags (a Taunt on a Choice user also leaves one
        # enabled damaging move; then the view locks it too, which keeps the same legal moves).
        enabled = [mid for mid, m in active_moves.items() if not m.get("disabled")]
        if p.item in CHOICE_ITEMS and len(active_moves) > 1 and len(enabled) == 1 and not p.fainted:
            p.volatiles["choicelock"] = {"move": enabled[0]}
        # poke-env reports Encore without its move; the engine only applies an Encore that names one
        if "encore" in p.volatiles and len(enabled) == 1:
            p.volatiles["encore"] = {"move": enabled[0]}
        elif "encore" in p.volatiles and not p.volatiles["encore"].get("move"):
            p.volatiles.pop("encore")


def _move_id(mv) -> str:
    """An opponent's revealed move as an engine id. Showdown does not say a foe's Hidden Power type, so it stays
    the generic Hidden Power (poke-env's type for it is only a default, not something the battle showed)."""
    return to_id(mv.id)


CHOICE_ITEMS = {"choiceband", "choicescarf", "choicespecs"}


def _sync_side(side, pokes, own: bool, entries: dict | None = None, req: dict | None = None,
               used: dict | None = None) -> None:
    by_species = {p.species.id: p for p in side.team}     # engine Pokemon -> engine species id
    side.active = None
    fainted_active = None
    for pk in pokes:
        p = by_species.get(to_id(pk.species))              # poke-env species name -> the same id
        if p is None:
            continue                                  # a species the engine set does not have (cannot happen for our team)
        _sync_pokemon(p, pk, own)
        if own and entries and p.species.id in entries:
            _apply_request(p, entries[p.species.id], req or {})
            if not pk.active or pk.fainted:          # a fainted active has no request entry for its moves: count it
                _apply_bench_pp(p, used or {})
        if pk.active and not pk.fainted:
            side.active = p
        elif pk.active:
            fainted_active = p            # the engine keeps a fainted active in its slot until the replacement
    if side.active is None:
        side.active = fainted_active or next((p for p in side.team if p.is_active), None)
    for p in side.team:                              # exactly one active Pokemon, as in the engine
        p.is_active = p is side.active
    side.slot_order = ([side.active] if side.active else []) + [p for p in side.team if p is not side.active]


def _sync_pokemon(p, pk, own: bool) -> None:
    p.revealed = True
    p.fainted = bool(pk.fainted)
    if own:
        p.hp = 0 if p.fainted else int(pk.current_hp)
        for ms in p.moves:
            pm = pk.moves.get(ms.id)
            if pm is not None:
                ms.pp = int(pm.current_pp)
        p.item = pk.item or None
    else:
        frac = 0.0 if p.fainted else float(pk.current_hp_fraction or 0.0)
        p.hp = 0 if p.fainted else max(1, round(frac * p.maxhp))
        p.revealed_moves = {_move_id(m) for m in pk.moves.values()}
        if pk.item and pk.item != "unknown_item":
            p.revealed_item = True
            p.item = to_id(pk.item) or None
        if pk.ability and pk.ability != "unknown_ability":
            p.revealed_ability = True
            p.ability = to_id(pk.ability)
    status = None if p.fainted else STATUS.get(_enum_name(pk.status))
    p.status = status
    p.status_state = {}
    for key in p.boosts:
        p.boosts[key] = int(pk.boosts.get(key, 0)) if not p.fainted else 0
    p.volatiles = {}
    if p.fainted:
        return
    for eff in pk.effects:
        name = _enum_name(eff)
        vid = VOLATILES.get(name)
        if vid:
            p.volatiles[vid] = {}
            if name.startswith("PERISH") and name[-1:].isdigit():
                p.volatiles[vid]["duration"] = int(name[-1:])   # turns left before the faint (PERISH0 = now)


def _sync_field(battle, pb) -> None:
    weather = None
    for w in (pb.weather or {}):
        weather = WEATHER.get(_enum_name(w), None)
    battle.field.weather = weather
    battle.field.weather_turns = None                  # Showdown does not report weather turns
    for side, conds in ((battle.sides[0], pb.side_conditions), (battle.sides[1], pb.opponent_side_conditions)):
        side.conditions = {}
        for cond, value in (conds or {}).items():
            name = SIDE_CONDITIONS.get(_enum_name(cond))
            if name:
                side.conditions[name] = {"layers": int(value)} if name == "spikes" else {}


def order_for(action, battle, pb):
    """The poke-env order for the engine Action ``action`` chosen on the view ``battle`` (our side is 0).
    Returns None when the action has no counterpart in the poke-env battle (the caller falls back to a default)."""
    me = battle.sides[0]
    if action.kind == "move":
        if action.index < 0 or me.active is None:
            return None
        move_id = me.active.moves[action.index].id if action.index < len(me.active.moves) else None
        for mv in pb.available_moves:
            if move_id and to_id(mv.id) == to_id(move_id):
                return ("move", mv)
        return None
    if action.kind == "switch":
        species = to_id(me.team[action.index].species.id)
        for pk in pb.available_switches:
            if to_id(pk.species) == species:
                return ("switch", pk)
        return None
    return None
