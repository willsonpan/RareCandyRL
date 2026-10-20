"""Our engine behind the Showdown façade: the Backend that bridge/server.py drives.

One engine Battle plus a SideProtocol per side (bridge/protocol.py). On top of the protocol
layer, this adds what the recorded frames show the real server doing differently:
  * the server writes the header (|player| .. |rule|) and the endings, so those lines are dropped
  * requests carry no rqid (the server numbers them) and no 'ability' key; Hidden Power reads
    "Hidden Power Grass 70" with id 'hiddenpower', and 'hiddenpowergrass' in the side's move list
  * ability traps (Arena Trap, Shadow Tag, Magnet Pull) stay hidden behind maybeTrapped until the
    player tries to switch, which gets [Unavailable choice] and an updated request
    (frames_ladder.txt, the Dugtrio game)
  * Showdown's error texts for disabled moves, missing moves and wrong response kinds
"""
from __future__ import annotations

from bridge.protocol import ChoiceError, SideProtocol, _index, to_id
import random
from functools import lru_cache

DROP = {"init", "title", "player", "teamsize", "gen", "tier", "rule", "win", "tie"}
ARENA_TRAP = {"diglett", "dugtrio", "trapinch"}     # Gen 3 species that may have a trapping ability
SHADOW_TAG = {"wobbuffet", "wynaut"}
MAGNET_PULL = {"magnemite", "magneton"}
VISIBLE_LOCKS = {"trapped", "partiallytrapped", "mustrecharge", "lockedmove", "twoturnmove",
                 "rollout", "bide", "uproar"}        # traps and move locks the player can see
FORMAT_GEN = {"gen1ou": 1, "gen2ou": 2, "gen3ou": 3}
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
ENGINE_MAX_TURNS = 100_000

def _types(p) -> set[str]:
    t = getattr(p, "types", None) or getattr(p.species, "types", None) or ()
    return {x.lower() for x in ([t] if isinstance(t, str) else t)}


def could_trap(foe, me) -> bool:
    """Showdown's maybeTrapped test: could the foe's species have an ability that traps `me`?"""
    if foe is None or me is None or foe.fainted:
        return False
    sid = to_id(foe.species.id)
    if sid in SHADOW_TAG:
        return True
    if sid in ARENA_TRAP:
        return "flying" not in _types(me) and to_id(me.ability or "") != "levitate"
    if sid in MAGNET_PULL:
        return "steel" in _types(me)
    return False


def hidden_power_of(p, gen: int, dv_rules: bool | None = None):
    """(Type, power) of p's Hidden Power, or None. The formula follows the stat rules: DVs under the Gen 1-2 stat
    formula (also in a Gen 3 game with that rule changed), IVs otherwise. Without dv_rules, gens 1-2 use DVs."""
    if p is None or gen < 2 or not any(ms.id.startswith("hiddenpower") for ms in p.moves):
        return None
    try:
        from engine.hidden_power import hidden_power
        kind, power = hidden_power(dict(p.set.ivs), gen <= 2 if dv_rules is None else dv_rules)
        return str(kind).capitalize(), int(power)
    except Exception:                       # unexpected IV layout: keep the engine's own names
        return None


class EngineBattle:
    def __init__(self, battle, gen: int | None = None):
        self.battle = battle
        self.views = [SideProtocol(battle, s, gen=gen) for s in (0, 1)]
        self.gen = self.views[0].gen
        self.dv_rules = battle.rules["stat_formula"] == "dv_statexp"
        self.sizes = tuple(len(side.team) for side in battle.sides)
        self.species = tuple(tuple(p.species.id for p in side.team) for side in battle.sides)
        self.assignment = None              # set by factories that assign teams (bridge/rule_sweep.py)
        self._revealed = [None, None]       # (my active, foe active) when a hidden trap was revealed
    # ---------------------------------------------------------------- Backend contract
    @property
    def ended(self) -> bool:
        return bool(self.battle.ended)

    @property
    def winner(self):
        w = self.battle.winner
        return w if w in (0, 1) else None

    def set_usernames(self, names) -> None:
        names = tuple(n.replace("|", "") for n in names)
        for view in self.views:
            view.usernames = names

    def updates(self, side: int) -> list[str]:
        return [line for line in self.views[side].update() if (line.split("|") + [""])[1] not in DROP]

    def request(self, side: int):
        view = self.views[side]
        req = view.request()
        if req is None:
            return None
        req.pop("rqid", None)
        engine_req = view._last[0]
        team = self.battle.sides[side]
        for entry, p in zip(req["side"]["pokemon"], team.slot_order):
            entry.pop("ability", None)
            hp = hidden_power_of(p, self.gen, self.dv_rules)
            if hp:
                entry["moves"] = ["hiddenpower" + hp[0].lower() if m.startswith("hiddenpower") else m
                                  for m in entry["moves"]]
        if "active" in req:
            active = req["active"][0]
            hp = hidden_power_of(team.active, self.gen, self.dv_rules)
            for move in active["moves"]:
                if hp and str(move.get("id", "")).startswith("hiddenpower"):
                    move["move"], move["id"] = f"Hidden Power {hp[0]} {hp[1]}", "hiddenpower"
            active.pop("trapped", None)
            shown = self._trap_shown(side, engine_req)
            if shown:
                active[shown] = True
        return req

    def check(self, side: int, choice: str):
        view = self.views[side]
        try:
            view.parse_choice(choice)
            return None, False
        except ChoiceError as exc:
            message = str(exc)
        verb, _, arg = choice.strip().partition(" ")
        verb, arg = verb.lower(), arg.strip()
        last = view._last
        if verb == "switch" and "trapped" in message and last is not None:
            if self._engine_trapped(side, last[0]) and self._trap_shown(side, last[0]) == "maybeTrapped":
                self._revealed[side] = self._pair(side)
                return "[Unavailable choice] Can't switch: The active Pokémon is trapped", True
            return "[Invalid choice] Can't switch: The active Pokémon is trapped", False
        if verb == "move" and "no move matching" in message and last is not None:
            return self._move_error(side, last[0], arg), False
        return message, False

    def commit(self, choices: dict[int, str]) -> None:
        self.battle.step({s: self.views[s].parse_choice(c) for s, c in choices.items()})

    # ---------------------------------------------------------------- traps and errors
    def _pair(self, side: int):
        sides = self.battle.sides
        return (_index(sides[side], sides[side].active), _index(sides[1 - side], sides[1 - side].active))

    def _engine_trapped(self, side: int, engine_req) -> bool:
        return (engine_req.kind == "move" and not any(a.kind == "switch" for a in engine_req.actions)
                and bool(self.battle.sides[side].switch_candidates()))

    def _trap_shown(self, side: int, engine_req):
        """What Showdown shows: 'trapped', 'maybeTrapped' or nothing."""
        b = self.battle
        me, foe = b.sides[side].active, b.sides[1 - side].active
        maybe = self.gen >= 3 and bool(b.rules["abilities"]) and could_trap(foe, me)
        if self._engine_trapped(side, engine_req):
            visible = any(v in (getattr(me, "volatiles", None) or {}) for v in VISIBLE_LOCKS)
            if visible or not maybe or self._revealed[side] == self._pair(side):
                return "trapped"
            return "maybeTrapped"
        return "maybeTrapped" if maybe else None

    def _move_error(self, side: int, engine_req, arg: str) -> str:
        if engine_req.kind == "switch":
            return "[Invalid choice] Can't move: You need a switch response"
        b = self.battle
        p = b.sides[side].active
        if p is None:
            return f"[Invalid choice] Can't move: no move matching {arg}"
        name = self.views[side].names[side][_index(b.sides[side], p)]
        key = to_id(arg.split()[0]) if arg else ""
        slots = list(p.moves)
        if key.isdigit():
            j = int(key) - 1 if 1 <= int(key) <= len(slots) else None
        else:
            j = next((k for k, ms in enumerate(slots) if to_id(ms.id) == key
                      or (key.startswith("hiddenpower") and ms.id.startswith("hiddenpower"))), None)
        if j is None:
            return f"[Invalid choice] Can't move: {name} doesn't have a move matching {arg}"
        mv = b.dex.moves.get(slots[j].id)
        move_name = "Hidden Power" if slots[j].id.startswith("hiddenpower") else (mv.name if mv else slots[j].id)
        return f"[Invalid choice] Can't move: {name}'s {move_name} is disabled"


def engine_teams_factory(fmt: str, teams, seed: int) -> EngineBattle:
    """Gen 3 OU battles with engine-drawn teams; the clients' /utm teams are ignored. This runs the
    real engine behind the façade until building battles from client teams is wired in."""
    if fmt != "gen3ou":
        raise ValueError(f"engine-drawn teams are only wired up for gen3ou, not {fmt}")
    from battle_bot.h2h import new_game
    b, _, _ = new_game("gen3_ou", 0.0, seed)
    if b.rules["team_preview"] or b.rules["bag_items"] or b.rules["open_info"]:
        raise ValueError(f"seed {seed} drew rules outside the comparison")
    return EngineBattle(b)

@lru_cache(maxsize=None)
def _rules_and_dex(fmt: str):
    """The engine preset's rules and dex (what new_game uses), loaded once per format."""
    from battle_bot.rulesets import setup_game
    from engine.rules import PRESETS
    gen = FORMAT_GEN.get(fmt)
    preset = f"gen{gen}_ou"
    if gen is None or preset not in PRESETS:
        raise ValueError(f"no engine preset for {fmt} (presets: {sorted(PRESETS)})")
    rules, dex, _ = setup_game(preset, 0.0, 1, 1)
    return rules, dex, gen


def _species(dex, sid: str):
    try:
        return dex.species[sid]
    except Exception:
        return None


def _ability(raw: str, sp, gen: int) -> str:
    if gen <= 2:
        return ""
    a = to_id(raw or "")
    if a not in ("", "0", "1", "h", "none", "noability") or sp is None:
        return a
    abilities = getattr(sp, "abilities", None) or []
    if isinstance(abilities, dict):                 # Showdown-style slots {"0": .., "1": .., "H": ..}
        name = abilities.get({"1": "1", "h": "H"}.get(a, "0")) or next(iter(abilities.values()), "")
    else:
        name = abilities[1] if a == "1" and len(abilities) > 1 else (abilities[0] if abilities else "")
    return to_id(name)


def _gender(raw: str, sp, gen: int, ivs: dict, rng: random.Random):
    """Showdown: none in Gen 1; Gen 2 from the Attack DV; Gen 3 a coin flip unless the species is fixed."""
    if gen <= 1:
        return None
    if raw in ("M", "F"):
        return raw
    ratio = getattr(sp, "gender_ratio", None) if sp is not None else None
    if not ratio:
        return None
    female = float(ratio.get("F", 0.5))
    if female <= 0 or female >= 1:
        return "F" if female >= 1 else "M"
    if gen == 2:
        return "F" if ivs.get("atk", 31) // 2 < female * 16 else "M"
    return "F" if rng.random() < 0.5 else "M"


def to_pokemon_set(s: dict, dex, gen: int, rng: random.Random):
    """One unpacked /utm set -> engine PokemonSet, with Showdown's defaults for blank fields."""
    from engine.state import PokemonSet
    sid = to_id(s["species"])
    sp = _species(dex, sid)
    moves = [to_id(m) for m in s["moves"]]
    if s.get("hp_type"):
        moves = ["hiddenpower" + to_id(s["hp_type"]) if m == "hiddenpower" else m for m in moves]
    evs = dict(s["evs"]) if s["evs"] is not None else dict.fromkeys(STATS, 252 if gen <= 2 else 0)
    ivs = dict(s["ivs"]) if s["ivs"] is not None else dict.fromkeys(STATS, 31)
    return PokemonSet(
        species=sid, moves=moves, ability=_ability(s["ability"], sp, gen),
        item=(to_id(s["item"]) or None) if gen >= 2 else None,
        nature=(to_id(s["nature"]) or "hardy") if gen >= 3 else "hardy",
        evs=evs, ivs=ivs, level=s["level"], gender=_gender(s["gender"], sp, gen, ivs, rng),
        nickname=s["name"] if s["name"] and to_id(s["name"]) != sid else None,
        happiness=s["happiness"],
    )


def build_battle(fmt: str, teams, seed: int) -> EngineBattle:
    """A started engine battle with the two clients' teams, as the façade's Backend."""
    from engine.battle import Battle
    from engine.hidden_power import normalize_set
    rules, dex, gen = _rules_and_dex(fmt)
    rng = random.Random(seed)
    sides = []
    for team in teams:
        psets = []
        for s in team:
            pset = to_pokemon_set(s, dex, gen, rng)
            problems = normalize_set(pset, dex, rules)
            if problems:
                raise ValueError(f"{s['species']}: {'; '.join(problems)}")
            psets.append(pset)
        sides.append(psets)
    battle = Battle(dex, sides[0], sides[1], seed=seed, rules=rules, log=False, max_turns=ENGINE_MAX_TURNS)
    battle.start()
    return EngineBattle(battle)


client_teams_factory = build_battle