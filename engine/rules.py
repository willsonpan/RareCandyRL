"""Battle rule schema: every selectable rule for generations 1-3, with presets.

Design:
* Mutually exclusive choices are *enumerations* (one field, several values), so two
  contradictory settings (e.g. Struggle typeless AND Normal-type) cannot both be
  selected.  Independent switches are booleans. Independent multi-selects are
  *flags* (a list of option ids; empty means none).
* Each field may declare ``requires``: a mapping ``{other_field: allowed_values}``.
  A configuration violating a requirement is rejected by :meth:`Rules.validate`
  and the interface disables the offending choice.
* Presets are complete assignments (every field set), e.g. ``gen3_ou``.  Players
  start from a preset and may change individual fields.
* ``Rules.vector()`` produces the fixed-length numeric rule vector consumed by the
  models (one-hot per enum, one bit per boolean, scaled ints).

The engine reads a ``Rules`` instance for every generation-dependent decision.
Fields marked ``engine=False`` are recorded and validated but do not yet change
engine behaviour (they need data the project does not have yet, e.g. a gen 4+ pool).
``species_pool`` selects which per-generation Dex (data/gen{1,2,3}) a battle uses.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .bag import BAG_ITEMS, BAG_KIND_LABELS, MAX_PER_ITEM


@dataclass(frozen=True)
class Option:
    value: Any
    label: str
    desc: str = ""
    available: bool = True                     # False: schema slot reserved, data not yet built
    group: str = ""                            # optional heading used to lay out long option lists (bag items)
    requires: dict[str, tuple] = field(default_factory=dict)  # option-level {field: allowed values}


@dataclass(frozen=True)
class RuleField:
    key: str
    group: str
    label: str
    desc: str
    type: str                                  # "enum" | "bool" | "int" | "counts" | "flags"
    options: tuple[Option, ...] = ()           # enum only
    default: Any = None
    requires: dict[str, tuple] = field(default_factory=dict)   # {field: allowed values}
    engine: bool = True                        # implemented in the engine
    minimum: int | None = None
    maximum: int | None = None
    in_vector: bool = True                     # False: kept out of Rules.vector() (the v2 rule fields; the vector length is frozen)

    def active(self, value: Any) -> bool:
        """Whether *value* turns this rule 'on' (requirements only apply to active values)."""
        if self.type == "bool":
            return value is True
        if self.type == "counts":
            return bool(value)
        if self.type == "flags":
            return bool(value)
        return value != self.default

    def allowed(self, value: Any) -> bool:
        if self.type == "enum":
            return any(o.value == value for o in self.options)
        if self.type == "bool":
            return isinstance(value, bool)
        if self.type == "int":
            return isinstance(value, int) and not isinstance(value, bool) and \
                (self.minimum is None or value >= self.minimum) and (self.maximum is None or value <= self.maximum)
        if self.type == "counts":   # {option value: count}, every key an option, every count within [min, max]
            keys = {o.value for o in self.options}
            return isinstance(value, dict) and all(
                k in keys and isinstance(n, int) and not isinstance(n, bool)
                and (self.minimum or 0) <= n <= (self.maximum if self.maximum is not None else n)
                for k, n in value.items())
        if self.type == "flags":    # unique subset of the option values; empty = nothing selected
            if not isinstance(value, (list, tuple)):
                return False
            keys = {o.value for o in self.options}
            seen: set = set()
            for x in value:
                if x not in keys or x in seen:
                    return False
                seen.add(x)
            return True
        return False


def _enum(key, group, label, desc, options, default, requires=None, engine=True, in_vector=True):
    return RuleField(key, group, label, desc, "enum", tuple(Option(*o) for o in options), default, requires or {}, engine,
                     in_vector=in_vector)


def _bool(key, group, label, desc, default, requires=None, engine=True, in_vector=True):
    return RuleField(key, group, label, desc, "bool", (), default, requires or {}, engine, in_vector=in_vector)


def _int(key, group, label, desc, default, lo, hi, requires=None, engine=True):
    return RuleField(key, group, label, desc, "int", (), default, requires or {}, engine, lo, hi)


def _counts(key, group, label, desc, options, hi, requires=None):
    """Per-option non-negative counts, e.g. how many of each bag item a player may bring (default: none)."""
    return RuleField(key, group, label, desc, "counts", tuple(Option(*o) for o in options), {}, requires or {}, True, 0, hi)


def _flags(key, group, label, desc, options, default=None, requires=None, engine=True):
    """Independent multi-select; value is a list of option ids (empty = none)."""
    opts = tuple(o if isinstance(o, Option) else Option(*o) for o in options)
    return RuleField(key, group, label, desc, "flags", opts, list(default or []), requires or {}, engine)


G_CORE = "Core mechanics"
G_STATUS = "Status conditions"
G_DMG = "Damage and accuracy"
G_FIELD = "Weather and hazards"
G_MOVES = "Move behaviour"
G_FORMAT = "Format and team building"
G_CLAUSE = "Clauses"
G_BAG = "Bag items (consumables)"

FIELDS: tuple[RuleField, ...] = (
    # ---------------------------------------------------------------- core
    _enum("species_pool", G_CORE, "Species / move pool",
          "Which Pokemon, moves, items and abilities exist. Each pool is the top 99.5% of that generation's OU ladder.",
          [("gen3", "Gen 3 pool (73 species / 113 moves / 44 abilities / 16 items)", ""),
           ("gen2", "Gen 2 pool (56 species / 102 moves / 6 items, no abilities)", ""),
           ("gen1", "Gen 1 pool (27 species / 47 moves, no items or abilities)", "")], "gen3"),
    _enum("type_chart", G_CORE, "Type chart",
          "Which types exist and how they interact. If the chart lacks a type the pool uses, Pokemon and moves are retyped to their "
          "historical typing where one exists (Magnemite is pure Electric under the gen 1 chart) and otherwise lose that type; "
          "anything left with no type is removed from the pool. The team builder lists the changes.",
          [("gen2_5", "17 types, gen 2-5 (Dark and Steel; Steel resists Ghost and Dark)", ""),
           ("gen1", "15 types, gen 1 (no Dark/Steel; Psychic immune to Ghost; Bug and Poison mutually super effective; Ice neutral to Fire)", ""),
           ("gen6_plus", "18 types, gen 6+ (Fairy; Steel no longer resists Ghost and Dark)", "Needs gen 6+ dex data; not available yet.", False)],
          "gen2_5"),
    _enum("stat_formula", G_CORE, "Stat formula",
          "Gen 1-2 use DVs (0-15) and stat experience, no natures. Gen 3 uses IVs (0-31), EVs and natures.",
          [("iv_ev_nature", "IVs / EVs / natures (gen 3)", ""),
           ("dv_statexp", "DVs / stat experience, no natures (gen 1-2)", "Natures are ignored; IVs are halved to DVs; stat experience is maxed.")],
          "iv_ev_nature"),
    _enum("special_stat", G_CORE, "Special stat",
          "Gen 1 has a single Special stat used for both attacking and defending.",
          [("split", "Sp. Atk and Sp. Def (gen 2+)", ""), ("single", "Single Special stat (gen 1)", "Sp. Def is replaced by Sp. Atk. Requires the DV formula.")], "split",
          requires={"stat_formula": ("dv_statexp",)}),
    _bool("abilities", G_CORE, "Abilities", "Abilities exist and take effect (gen 3+). Off: every Pokemon behaves as if it had no ability.", True),
    _bool("held_items", G_CORE, "Held items", "Held items take effect (gen 2+). Off: items are removed at the start of the battle.", True),
    _int("level", G_CORE, "Level", "Level of every Pokemon.", 100, 1, 100),
    _enum("faint_handling", G_CORE, "Fainting before the end of the turn",
          "What happens to the rest of the turn when a Pokemon faints during the move phase (Showdown gen 1-3 behaviour: "
          "the replacement is sent out at once, so it is on the field for the end-of-turn effects and takes that turn's weather damage).",
          [("gen3", "Every remaining action is cancelled; the replacement enters immediately (gen 3)",
            "Remaining moves, bag items and pending switches of both players are dropped. The replacement enters before end-of-turn effects; "
            "its switch-in ability triggers immediately."),
           ("gen1_2", "Remaining moves are cancelled, pending switches still happen; the replacement enters immediately (gen 2)", ""),
           ("gen1", "The rest of the turn is skipped, end-of-turn timers included; the replacement enters immediately (gen 1)", ""),
           ("gen4_plus", "Remaining moves still execute; replacements are chosen after the end-of-turn effects (gen 4+)",
            "Needs gen 4+ data; not available yet.", False)], "gen3"),
    _enum("end_of_turn_order", G_CORE, "End-of-turn order",
          "The order in which end-of-turn effects resolve (see the Rule book, 'How a battle works', section 2). Effects of the two active "
          "Pokemon that share a step run for the faster Pokemon first; exact ties are broken at random.",
          [("gen3", "Screens end, Wish, weather, then per Pokemon: Ingrain, Rain Dish, Leftovers/berries, Leech Seed, poison/burn, Nightmare, Curse, trapping, Encore, Taunt; then Perish Song (gen 3-4)", ""),
           ("gen2", "Weather, trapping damage, Perish Song, Leftovers, Safeguard/screens end, berries, Encore (gen 1-2)",
            "Poison, burn, Leech Seed, Nightmare and Curse are not end-of-turn effects in gen 1-2 (see 'Status damage timing'). "
            "Partial trapping lasts 2-4 turns of damage instead of 2-5.")], "gen3"),

    # ---------------------------------------------------------------- damage / accuracy
    _enum("crit_rule", G_DMG, "Critical hits",
          "How critical hits are rolled and what they ignore.",
          [("gen3", "1/16 base, x2 (gen 3)", "High-crit moves 1/8. Ignores the attacker's negative and the defender's positive stages, and screens."),
           ("gen2", "17/256 base, x2 (gen 2)", "High-crit moves 1/4. Ignores stages and screens unless the attacker's offensive stage exceeds the defender's defensive stage."),
           ("gen1", "Base-Speed based (gen 1)", "Chance = base Speed / 512 (high-crit x8). Damage x(2L+5)/(L+5). Ignores all stat stages and screens.")], "gen3"),
    _enum("damage_formula", G_DMG, "Damage and stat calculation",
          "Which generation's damage formula and in-battle stat arithmetic is used (Showdown getDamage / getStat).",
          [("gen3", "Gen 3", "Fixed-point modifiers, stage fractions (2/3, 1/2 ...), x0.85-1.00 roll, minimum 1 damage."),
           ("gen2", "Gen 2", "Stages x1.5 ... x4 and 66/100 ... 25/100, stats capped at 999, stats of 256+ divided by 4 (and wrapped), "
            "crit doubles before the +2, weather / STAB / type steps on integers, 217-255/255 roll; healing moves round up."),
           ("gen1", "Gen 1", "As gen 2 but crits double the level and use unmodified stats, no weather step, each defending type "
            "applied separately (x20/10, x5/10), and a hit can deal 0.")], "gen3"),
    _enum("accuracy_rule", G_DMG, "Accuracy and effect chances",
          "How accuracy checks and secondary-effect chances are rolled.",
          [("percent", "Percent (gen 3+)", "100% moves never miss; 3/3 ... 9/3 accuracy/evasion stages; a 10% effect is 10/100."),
           ("gen2", "Out of 256 (gen 2)", "floor(acc x 255/100)/256 with gen 2's stage tables; 255 (100%) never misses; "
            "a 10% effect is 25/256 and a 100% secondary 255/256."),
           ("gen1", "Out of 256 (gen 1)", "floor(acc x 255/100)/256 with the stat stage table; even 100% moves miss 1/256; "
            "effects are ceil(chance x 256/100)/256 (confusion one less).")], "percent"),
    _enum("category_rule", G_DMG, "Physical / special split",
          "Gen 1-3 decide the category by the move's type; gen 4+ per move.",
          [("by_type", "By type (gen 1-3)", ""),
           ("by_move", "Per move (gen 4+)", "Each move is physical, special or status as in the modern games (Bite and Shadow Ball "
            "change category); Hidden Power is always special.")], "by_type"),
    _bool("explosion_halves_defense", G_DMG, "Explosion halves Defense", "Explosion / Self-Destruct halve the target's Defense (gen 1-4).", True),
    _enum("move_numbers", G_DMG, "Move power and accuracy",
          "Base power and accuracy of the moves in the pool.",
          [("gen3", "Gen 3 numbers", ""),
           ("modern", "Current numbers (gen 6+)", "Base power and accuracy of every pool move whose current value differs "
            "(data/raw/move_patch_modern.json).")], "gen3", in_vector=False),
    _enum("hidden_power_power", G_DMG, "Hidden Power base power",
          "Base power of Hidden Power.",
          [("variable", "Depends on the IVs, 30-70 (gen 2-5)", ""), ("fixed60", "Always 60 (gen 6+)", "")], "variable", in_vector=False),

    # ---------------------------------------------------------------- statuses
    _enum("sleep_rule", G_STATUS, "Sleep",
          "Duration and whether the Pokemon can act on the turn it wakes up.",
          [("gen3", "1-4 turns, acts on waking (gen 3)",
            "Turns spent using Sleep Talk right before switching out are added back when the Pokemon returns."),
           ("gen2", "1-6 turns, acts on waking (gen 2)", ""),
           ("gen1", "1-7 turns including the waking turn, which is lost (gen 1)", "Rest sleeps 2 turns.")], "gen3"),
    _enum("freeze_rule", G_STATUS, "Freeze",
          "How a frozen Pokemon thaws.",
          [("thaw_20", "20% each time it tries to move, or hit by a damaging Fire move (gen 3)", ""),
           ("thaw_10", "25/256 at the end of each turn, or hit by a move that can burn (gen 2)", "Fire Spin does not thaw."),
           ("permanent", "Only a move that can burn thaws it (gen 1)", "Fire Spin does not thaw.")], "thaw_20"),
    _enum("paralysis_speed", G_STATUS, "Paralysis Speed", "Speed multiplier while paralyzed.",
          [("quarter", "x1/4 (gen 1-6)", "Chained with the other Speed modifiers (Swift Swim, Chlorophyll)."),
           ("half", "x1/2 (gen 7+)", "Applied after every other Speed modifier, rounded down.")], "quarter"),
    _enum("full_paralysis", G_STATUS, "Full paralysis chance", "Chance that a paralyzed Pokemon cannot move.",
          [("quarter", "1/4 (gen 3+)", ""), ("63_256", "63/256, about 24.6% (gen 1-2)", "")], "quarter"),
    _enum("burn_damage", G_STATUS, "Burn damage", "Burn damage per turn.",
          [("eighth", "1/8 max HP (gen 2-6)", ""), ("sixteenth", "1/16 max HP (gen 1, gen 7+)", "")], "eighth"),
    _enum("poison_damage", G_STATUS, "Poison damage", "Regular poison damage per turn (Toxic always uses 1/16 x counter).",
          [("eighth", "1/8 max HP (gen 2+)", ""), ("sixteenth", "1/16 max HP (gen 1)", "Leech Seed also drains 1/16.")], "eighth"),
    _enum("status_damage_timing", G_STATUS, "Status damage timing",
          "When poison, burn, Leech Seed, Nightmare and Curse damage is applied.",
          [("end_of_turn", "At the end of the turn (gen 3+)", ""),
           ("after_move", "Right after the afflicted Pokemon's own move (gen 1-2)",
            "Also after it switches in, and when sleep or paralysis stops its move. Nothing is applied on a turn where the foe fainted, "
            "or after Baton Pass. Toxic's counter advances before each tick.")], "end_of_turn"),
    _enum("toxic_switch", G_STATUS, "Bad poison on switching out",
          "What happens to Toxic's counter when the Pokemon switches out.",
          [("reset_counter", "Counter resets, stays badly poisoned (gen 3+)", ""),
           ("becomes_poison", "Becomes regular poison (gen 1-2)", "")], "reset_counter"),
    _bool("leech_seed_toxic_counter", G_STATUS, "Leech Seed shares the Toxic counter",
          "Leech Seed drain grows with (and advances) the Toxic counter (gen 1). Off (gen 2+): Leech Seed always drains a flat 1/8.", False),
    _bool("status_stat_glitch", G_STATUS, "Stat-recalculation glitch",
          "Paralysis' Speed drop and burn's Attack drop are undone by any later stat change (gen 1).", False),

    _enum("status_immunities", G_STATUS, "Type-based status immunities",
          "Extra immunities that appeared in later generations.",
          [("gen3", "None (gen 3)", ""),
           ("modern", "Powder moves fail against Grass types; Electric types cannot be paralysed (gen 6-7)", "")],
          "gen3", in_vector=False),

    # ---------------------------------------------------------------- field
    _enum("weather", G_FIELD, "Weather",
          "Which weather sources exist.",
          [("moves_and_abilities", "Moves (5 turns) and abilities (permanent) (gen 3)", ""),
           ("moves_only", "Moves only, 5 turns (gen 2)", ""),
           ("none", "No weather (gen 1)", "Weather moves fail; Sand Stream does nothing.")], "moves_and_abilities"),
    _enum("sandstorm_damage", G_FIELD, "Sandstorm chip damage", "Damage to non-Rock/Ground/Steel Pokemon each turn.",
          [("sixteenth", "1/16 (gen 3+)", ""), ("eighth", "1/8 (gen 2)", "")], "sixteenth",
          requires={"weather": ("moves_and_abilities", "moves_only")}),
    _enum("spikes_layers", G_FIELD, "Spikes", "Maximum Spikes layers on a side.",
          [(3, "Up to 3 layers: 1/8, 1/6, 1/4 (gen 3+)", ""), (1, "One layer: 1/8 (gen 2)", ""), (0, "No Spikes (gen 1)", "Spikes fails.")], 3),
    _bool("sand_spdef_boost", G_FIELD, "Sandstorm Special Defense boost",
          "Rock types have x1.5 Special Defense in a sandstorm (gen 4+).", False,
          requires={"weather": ("moves_and_abilities", "moves_only")}, in_vector=False),
    _enum("ability_weather_turns", G_FIELD, "Weather from abilities",
          "How long the weather started by an ability (Drizzle, Drought, Sand Stream) lasts.",
          [("permanent", "Permanent (gen 3)", ""), ("five", "5 turns, like a weather move (gen 6+)", "")], "permanent",
          requires={"weather": ("moves_and_abilities",)}, in_vector=False),
    _enum("spikes_damage", G_FIELD, "Spikes damage",
          "How much a Pokemon switching in takes from Spikes.",
          [("fixed", "Fixed fraction per layer, whatever the type (gen 2-3)", ""),
           ("type_scaled", "Scaled by Ground-type effectiveness", "1/8, 1/6, 1/4 times the Ground type's effectiveness against the "
            "Pokemon (x2 for a Bug, x1/2 for a Rock; Flying and Levitate stay immune).")], "fixed", in_vector=False),

    # ---------------------------------------------------------------- moves
    _enum("struggle", G_MOVES, "Struggle",
          "The move used when out of PP.",
          [("typeless", "Typeless, 1/4 recoil of damage dealt (gen 2-3)", "Hits every type neutrally, no STAB."),
           ("gen1_normal", "Normal-type, 1/2 recoil of damage dealt (gen 1)", "Ghost immune, Rock resists, STAB applies.")], "typeless"),
    _enum("knock_off_rule", G_MOVES, "Knock Off",
          "Knock Off's power.",
          [("gen3", "20 power (gen 3)", ""),
           ("modern", "65 power, x1.5 against a target holding an item (gen 6+)", "Removing the item is unchanged.")], "gen3",
          in_vector=False),
    _bool("hyper_beam_recharge_on_ko", G_MOVES, "Hyper Beam recharges after a KO",
          "Off (gen 1): no recharge turn if Hyper Beam knocks out the target.", True),
    _enum("partial_trap", G_MOVES, "Partial trapping (Wrap, Clamp, Fire Spin...)",
          "How multi-turn trapping moves work.",
          [("chip", "Target trapped for 2-5 turns of 1/16 HP damage (2-4 under the gen 2 end-of-turn order), cannot switch (gen 2-3)", ""),
           ("gen1_skip", "User locked in for 2-5 turns; the target cannot move at all while trapped (gen 1)", "")], "chip"),
    _enum("pursuit_rule", G_MOVES, "Pursuit on a switching target",
          "How Pursuit resolves when it intercepts a Pokemon that is switching out (double power). Baton Pass is never "
          "intercepted: Pursuit then hits the incoming Pokemon at normal power, as in Showdown.",
          [("direct", "Hits immediately, skipping paralysis / confusion / flinch / Taunt checks (gen 3-4)",
            "Sleep, freeze and Truant still prevent it."),
           ("full_move", "Runs as an ordinary move with every pre-move check (gen 2)", "")], "direct"),
    _enum("same_type_status", G_MOVES, "No secondary status from the move's own type",
          "Whether a move's secondary status can affect a target that shares the move's type.",
          [("none", "Always possible (gen 3+)", ""),
           ("brn_frz", "Burn and freeze blocked (gen 2)", "Fire Blast cannot burn Fire types; Ice Beam cannot freeze Ice types."),
           ("par_brn_frz", "Paralysis, burn and freeze blocked (gen 1)", "Body Slam cannot paralyze Normal types.")], "none"),
    _enum("substitute_rule", G_MOVES, "Substitute",
          "What a Substitute blocks and how hits on it resolve.",
          [("gen3", "Gen 3", "Blocks every status move aimed at the user; damage is capped at the doll's HP; recoil and "
            "drain use the damage dealt to it."),
           ("gen2", "Gen 2", "Only blocks status-inflicting, stat-lowering and confusing moves (plus Leech Seed, Nightmare, "
            "Pain Split...); Swagger's boost gets through; draining moves always miss; recoil is 1 HP."),
           ("gen1", "Gen 1", "Only blocks poisoning, stat-lowering and confusing moves (plus Mean Look, Nightmare...); "
            "the doll has max HP / 4 + 1; recoil, drain and confusion only happen if it survives; multi-hit moves repeat "
            "the first hit's damage.")], "gen3"),
    _enum("protect_rule", G_MOVES, "Protect / Endure in a row",
          "Success chance of consecutive Protect / Endure.",
          [("gen3", "1/2, then 1/4, then 1/8 (gen 3-4)", ""),
           ("gen2", "127/255, then 63/255, 31/255 ... (gen 2)", "A failed use does not reset the chain.")], "gen3"),
    _enum("counter_rule", G_MOVES, "Counter",
          "What Counter reflects.",
          [("gen2_3", "Physical damage the user just took (gen 2-3)", ""),
           ("gen1", "Last damage dealt in the battle (gen 1)", "Twice the last damage any move dealt, even before a switch, if "
            "the foe's side last used a damaging Normal / Fighting move.")], "gen2_3"),
    _bool("counter_last_move", G_MOVES, "Counter needs the attacker's last move",
          "Counter and Mirror Coat fail unless the hit came from the move the attacker last used, so a move called by "
          "Sleep Talk cannot be countered (gen 2).", False, requires={"counter_rule": ("gen2_3",)}, in_vector=False),
    _bool("gen2_status_immunities", G_STATUS, "Only Poison types resist their status",
          "No type is immune to burn, freeze or poison except Poison types to poison: Tri Attack can burn a Fire type "
          "or freeze an Ice type, and a poisoning move of another type can poison a Steel type (gen 2).", False,
          in_vector=False),
    _bool("sleep_talk_no_last_move", G_MOVES, "Sleep Talk leaves no last move",
          "A Pokemon that used Sleep Talk has no last move afterwards, so Encore fails against it (and so does Counter / "
          "Mirror Coat under the gen 2 Counter rule) (gen 2).", False, in_vector=False),
    _bool("thief_secondary", G_MOVES, "Thief steals as a secondary effect",
          "Thief's steal is a 100% secondary effect: it does not happen when Thief knocks the target out, and under the "
          "gen 2 effect-chance rule it fails 1 time in 256 (gen 2).", False, requires={"held_items": (True,)},
          in_vector=False),
    _bool("phazing_last_only", G_MOVES, "Roar / Whirlwind only as the last action",
          "Roar and Whirlwind fail unless nothing else is left to happen that turn (gen 2).", False),
    _bool("no_flinch_sleeping_frozen", G_MOVES, "Sleeping or frozen targets cannot flinch",
          "A move's flinch chance does nothing against a sleeping or frozen target (gen 2).", False),

    # ---------------------------------------------------------------- format
    # UU / NU are not offered: our gen 1-3 pools are OU-oriented, so those ladders
    # leave only a handful of legal species (e.g. gen 3 NU has three). Use Custom
    # with a ban list if you need a narrower metagame.
    _enum("tier", G_FORMAT, "Tier (banlist)",
          "Smogon tier. OU bans Ubers; Ubers bans nothing; Custom uses only the lists below.",
          [("ubers", "Ubers (no species bans)", ""), ("ou", "OU (bans Ubers)", ""),
           ("custom", "Custom (no tier bans)", "Use the banlists below.")], "ou"),
    _int("team_size", G_FORMAT, "Maximum team size", "Pokemon per team.", 6, 1, 6),
    _bool("team_preview", G_FORMAT, "Team Preview",
          "Before turn 1 both players see whatever opponent information is marked visible below and choose which Pokemon to send out first. "
          "Off (gen 1-4 default): the first Pokemon in team order is the lead. Available on every generation's pool.", False),
    _flags("open_info", G_FORMAT, "Visible to the opponent",
           "Which parts of each player's team the other player (or bot) can see from the start of the battle. "
           "Your own team is always fully visible to you. Anything the opponent later sends out, uses or activates is also visible. "
           "Leave every box unchecked for standard hidden information (only the lead species is known at the start). "
           "Ability and held item are greyed out when those mechanics are off.",
           [("pokemon", "Pokemon", "Species, nickname and types of every Pokemon, including the bench."),
            ("moves", "Moves", "The four moves of each Pokemon. Remaining PP stays hidden."),
            Option("abilities", "Ability", "Each Pokemon's ability.", True, "", {"abilities": (True,)}),
            Option("items", "Held item", "Each Pokemon's held item.", True, "", {"held_items": (True,)})]),
    _bool("species_clause", G_CLAUSE, "Species Clause", "No two Pokemon of the same species on a team.", True),
    _bool("item_clause", G_CLAUSE, "Item Clause", "No two Pokemon holding the same item.", False, requires={"held_items": (True,)}),
    _bool("sleep_clause", G_CLAUSE, "Sleep Clause Mod", "You cannot put a second opposing Pokemon to sleep while one is asleep from your move.", True),
    _bool("freeze_clause", G_CLAUSE, "Freeze Clause Mod", "You cannot freeze a second opposing Pokemon while one is frozen.", True),
    _bool("ohko_clause", G_CLAUSE, "OHKO Clause", "One-hit-KO moves are banned (none in the pool).", True),
    _bool("evasion_moves_clause", G_CLAUSE, "Evasion Moves Clause", "Moves that raise evasion are banned (none in the pool).", True),
    _bool("evasion_items_clause", G_CLAUSE, "Evasion Items Clause", "Accuracy-lowering items are banned (none in the pool).", True,
          requires={"held_items": (True,)}),
    _bool("sleep_moves_clause", G_CLAUSE, "Sleep Moves Clause", "Sleep-inducing moves are banned.", False),
    _bool("baton_pass_trap_clause", G_CLAUSE, "Baton Pass + trapping ban",
          "Baton Pass together with Mean Look, Spider Web or Block on one Pokemon is banned.", True),
    _bool("accuracy_trap_clause", G_CLAUSE, "Accuracy Trap Clause",
          "A Pokemon may not combine a trapping move or ability (Mean Look, Spider Web, Block, Arena Trap, Shadow Tag, "
          "Magnet Pull) with a move that always lowers accuracy (gen 3 OU).", True),
    _bool("one_boost_passer_clause", G_CLAUSE, "One Boost Passer Clause",
          "At most one Baton Passer that can boost its stats, and it may have only one boosting move.", True),
    _bool("speed_pass_clause", G_CLAUSE, "Speed Pass Clause", "No Baton Passer may be able to boost its Speed.", True),
    _bool("one_baton_pass_clause", G_CLAUSE, "One Baton Pass Clause", "At most one Pokemon with Baton Pass.", False),
    _bool("baton_pass_stat_clause", G_CLAUSE, "Baton Pass Stat Clause", "No Baton Passer may have any stat-boosting move.", False),
    _bool("switch_priority_clause", G_CLAUSE, "Switch Priority Clause Mod",
          "When both players switch, the faster Pokemon switches first. Off (extra rule, no Showdown counterpart: Showdown "
          "always orders switches by Speed): player 1 switches first, as in Emerald link battles.", True),
    _bool("self_ko_clause", G_CLAUSE, "Self-KO Clause",
          "If both players' last Pokemon faint together and the final faint was caused by a self-KO move (Explosion, "
          "Self-Destruct, Memento) or a recoil move, the side that used it loses instead of a tie. A Destiny Bond "
          "double KO is still a tie (Showdown's Colosseum / Stadium rule).", False),
    _int("turn_limit", G_CLAUSE, "Turn limit", "The battle is a tie after this many turns. Showdown's fixed limit is 1000; "
         "any other value is an extra rule.", 1000, 50, 5000),
    # ---------------------------------------------------------------- bag items (off in every preset)
    _bool("bag_items", G_BAG, "Consumable items in battle",
          "Trainers may use items from the bag (Potions, Revives, status cures, Elixirs, X items) as their action for the turn: the active Pokemon "
          "does not move. Items are used after switches and before moves, in Speed order. Not part of standard competitive play; off in every preset.", False),
    _counts("bag_contents", G_BAG, "Allowed items and limit per player",
            "How many of each item a player may bring into a battle (0 = not allowed). Both players get the same bag.",
            [(b.id, b.name, b.desc, True, BAG_KIND_LABELS[b.kind]) for b in BAG_ITEMS.values()], MAX_PER_ITEM, requires={"bag_items": (True,)}),
)

FIELD_MAP: dict[str, RuleField] = {f.key: f for f in FIELDS}

# The "v2" rule set: later-generation mechanics added as Gen 3 rules (Track T2, R1-R8). All default to Gen 3 behaviour.
# Every one except ``category_rule`` (an old field that was already in the rule vector) is kept out of the vector.
# ``Rules.sample`` draws them only with ``v2=True`` (after the v1 fields, so v1 draws never change).
V2_FIELD_KEYS: tuple[str, ...] = ("category_rule", "move_numbers", "status_immunities", "sand_spdef_boost",
                                  "hidden_power_power", "knock_off_rule", "ability_weather_turns", "spikes_damage")
# Rule fields added for Showdown parity after the v1 and v2 sets were frozen: set by the presets of the generation
# that has the behaviour, kept out of the rule vector, never drawn by ``Rules.sample`` or the random-rules sweep (a
# sample keeps the default), and ignored by ``_closest_preset``, so no recorded draw or preset label changes.
PARITY_FIELD_KEYS: tuple[str, ...] = ("counter_last_move", "thief_secondary", "sleep_talk_no_last_move",
                                      "gen2_status_immunities")
GROUPS: tuple[str, ...] = (G_CORE, G_DMG, G_STATUS, G_FIELD, G_MOVES, G_FORMAT, G_CLAUSE, G_BAG)

# Banned entities per generation and tier, from Showdown's config/formats.ts and data/mods/genN/rulesets.ts.
# "standard" is the generation's Standard ruleset banlist (every tier, Custom included); "ou" / "ubers" are the
# format banlists.  Baton Pass + trapping combinations are not listed here: they come from the
# ``baton_pass_trap_clause`` field (on in [Gen 3] OU and [Gen 2] OU) via BP_TRAP_COMBOS.
_EMPTY = {"abilities": [], "items": [], "moves": [], "combos": []}
_SLEEP_TRAP = [[s, t] for s in ("hypnosis", "lovelykiss", "sing", "sleeppowder", "spore") for t in ("meanlook", "spiderweb")]
TIER_BANLISTS: dict[str, dict[str, dict[str, list]]] = {
    "gen3": {
        "standard": _EMPTY,
        "ou": {"abilities": ["sandveil", "soundproof"], "items": ["quickclaw"], "moves": ["assist", "swagger"],
               "combos": [["smeargle", "ingrain"]]},
        "ubers": {"abilities": [], "items": [], "moves": ["batonpass"],
                  "combos": [["wobbuffet", "leftovers"], ["wynaut", "leftovers"]]},
    },
    "gen2": {"standard": {**_EMPTY, "combos": _SLEEP_TRAP}, "ou": _EMPTY, "ubers": _EMPTY},
    "gen1": {"standard": {**_EMPTY, "moves": ["dig", "fly"]}, "ou": _EMPTY, "ubers": _EMPTY},
}
BP_TRAP_COMBOS: dict[str, list[list[str]]] = {
    "gen3": [["batonpass", "meanlook"], ["batonpass", "block"], ["batonpass", "spiderweb"]],
    "gen2": [["batonpass", "meanlook"], ["batonpass", "spiderweb"]],
    "gen1": [],
}
# trapping moves / abilities for the Accuracy Trap Clause (Showdown data/rulesets.ts accuracytrapclause)
ACCURACY_TRAP_TRAPPERS = frozenset({"arenatrap", "magnetpull", "shadowtag", "block", "meanlook", "spiderweb"})

# Tier ladders: which species tiers are banned in each selectable tier.
# (UU / NU ladders used to live here; they are gone because the shipped pools
# are too thin once OU+ is banned.)
TIER_BANS: dict[str, set[str]] = {
    "ubers": set(),
    "ou": {"Uber"},
    "custom": set(),
}


def _base_gen3() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in FIELDS:
        if f.type == "counts":
            out[f.key] = dict(f.default or {})
        elif f.type == "flags":
            out[f.key] = list(f.default or [])
        else:
            out[f.key] = f.default
    return out


def _gen2_mechanics(d: dict[str, Any]) -> dict[str, Any]:
    d.update(species_pool="gen2", stat_formula="dv_statexp", abilities=False, crit_rule="gen2", sleep_rule="gen2",
             freeze_rule="thaw_10", toxic_switch="becomes_poison", status_damage_timing="after_move", weather="moves_only",
             sandstorm_damage="eighth", spikes_layers=1, faint_handling="gen1_2", end_of_turn_order="gen2",
             full_paralysis="63_256", pursuit_rule="full_move", damage_formula="gen2", accuracy_rule="gen2",
             same_type_status="brn_frz", no_flinch_sleeping_frozen=True, phazing_last_only=True,
             substitute_rule="gen2", protect_rule="gen2", counter_last_move=True, thief_secondary=True,
             sleep_talk_no_last_move=True, gen2_status_immunities=True,
             one_boost_passer_clause=False, speed_pass_clause=False, accuracy_trap_clause=False, evasion_items_clause=True)
    return d


def _gen1_mechanics(d: dict[str, Any]) -> dict[str, Any]:
    d = _gen2_mechanics(d)
    d.update(species_pool="gen1", type_chart="gen1", special_stat="single", held_items=False, crit_rule="gen1", sleep_rule="gen1",
             damage_formula="gen1", accuracy_rule="gen1", same_type_status="par_brn_frz", no_flinch_sleeping_frozen=False,
             substitute_rule="gen1", counter_rule="gen1", counter_last_move=False, thief_secondary=False,
             sleep_talk_no_last_move=False, gen2_status_immunities=False,
             freeze_rule="permanent", status_stat_glitch=True, weather="none", spikes_layers=0, struggle="gen1_normal",
             hyper_beam_recharge_on_ko=False, partial_trap="gen1_skip",
             burn_damage="sixteenth", poison_damage="sixteenth", leech_seed_toxic_counter=True,
             evasion_items_clause=False, item_clause=False, baton_pass_trap_clause=False, faint_handling="gen1")
    d["sandstorm_damage"] = "sixteenth"   # irrelevant without weather; keep the default value
    return d


def _with_tier(d: dict[str, Any], gen: str, tier: str) -> dict[str, Any]:
    """Clauses of Showdown's [Gen N] OU / Ubers formats (config/formats.ts)."""
    d["tier"] = tier
    if tier == "ubers":
        # [Gen 3] Ubers: Standard + One Baton Pass Clause (Baton Pass itself is banned); no Freeze Clause Mod,
        # One Boost Passer, Speed Pass or Accuracy Trap Clause.  [Gen 1/2] Ubers: Standard only.
        d.update(one_boost_passer_clause=False, speed_pass_clause=False, accuracy_trap_clause=False,
                 baton_pass_trap_clause=False, one_baton_pass_clause=(gen == "gen3"))
        if gen == "gen3":
            d["freeze_clause"] = False
    return d


# Fields that were removed; old saved rooms / localStorage may still send them.
_REMOVED_FIELDS = {"rest_full_heal"}   # was a constant (Rest always heals fully), not a rule any generation varies
# Fields replaced by richer ones: old saved rooms are translated (value -> {new field: value}).
_REPLACED_FIELDS = {
    "miss_1_256": lambda v: {"accuracy_rule": "gen1"} if v else {},
    "same_type_status_immunity": lambda v: {"same_type_status": "par_brn_frz"} if v else {},
}

# Old UU / NU presets redirect to OU so saved rooms / localStorage keep loading.
_REMOVED_PRESETS = {
    "gen3_uu": "gen3_ou", "gen3_nu": "gen3_ou",
    "gen2_uu": "gen2_ou", "gen2_nu": "gen2_ou",
    "gen1_uu": "gen1_ou", "gen1_nu": "gen1_ou",
}


PRESETS: dict[str, dict[str, Any]] = {}
for _gen, _mech in (("gen3", lambda d: d), ("gen2", _gen2_mechanics), ("gen1", _gen1_mechanics)):
    for _tier in ("ou", "ubers"):
        _d = _with_tier(_mech(_base_gen3()), _gen, _tier)
        PRESETS[f"{_gen}_{_tier}"] = _d
PRESET_LABELS: dict[str, str] = {
    **{f"gen{g}_{t}": f"[Gen {g}] {t.upper() if t != 'ubers' else 'Ubers'}" for g in (3, 2, 1) for t in ("ou", "ubers")},
}
PRESET_NOTES: dict[str, str] = {
    "gen2": "Gen 2 (GSC) mechanics and the gen2ou pool: held items, no abilities, DVs, Dark/Steel types.",
    "gen1": "Gen 1 (RBY) mechanics and the gen1ou pool: no items or abilities, one Special stat, 15 types, Speed-based crits, 1/256 miss.",
}


class _Values(dict):
    """The rule values of a ``Rules``: a plain dict, except that comparing with a dict that lacks some v2 fields
    ignores the v2 fields that are at their default (so a record written before the v2 rules existed, e.g. the v1
    golden fixture, still equals the same configuration)."""

    def __eq__(self, other):
        if isinstance(other, dict):
            keys = set(self) | set(other)
            for k in keys:
                if k in self and k in other:
                    if self[k] != other[k]:
                        return False
                elif k in V2_FIELD_KEYS or k in PARITY_FIELD_KEYS:
                    if (self[k] if k in self else other[k]) != FIELD_MAP[k].default:
                        return False
                else:
                    return False
            return True
        return NotImplemented

    def __ne__(self, other):
        res = self.__eq__(other)
        return res if res is NotImplemented else not res

    __hash__ = None


class Rules:
    """A complete, validated rule configuration."""

    def __init__(self, values: dict[str, Any] | None = None, preset: str = "gen3_ou",
                 banned_species: list[str] | None = None, banned_moves: list[str] | None = None,
                 banned_items: list[str] | None = None, banned_abilities: list[str] | None = None):
        preset = _REMOVED_PRESETS.get(preset, preset)
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}")
        self.preset = preset
        self.values: dict[str, Any] = _Values(PRESETS[preset])
        if values:
            values = dict(values)
            # UU / NU were removed; map leftovers from old clients to OU.
            if values.get("tier") in ("uu", "nu"):
                values["tier"] = "ou"
            for k in _REMOVED_FIELDS:
                values.pop(k, None)
            for k, conv in _REPLACED_FIELDS.items():
                if k in values:
                    for nk, nv in conv(values.pop(k)).items():
                        values.setdefault(nk, nv)
            unknown = set(values) - set(FIELD_MAP)
            if unknown:
                raise ValueError(f"unknown rule fields: {sorted(unknown)}")
            self.values.update(values)
        self.banned_species = sorted(set(banned_species or []))
        self.banned_moves = sorted(set(banned_moves or []))
        self.banned_items = sorted(set(banned_items or []))
        self.banned_abilities = sorted(set(banned_abilities or []))
        self.derived: list[str] = self._normalize()
        self.validate()

    def _normalize(self) -> list[str]:
        """Force options whose prerequisites are not met back to their inactive value.

        e.g. turning held items off silently switches off Item Clause and Evasion Items
        Clause; picking the IV/EV formula switches the Special stat back to 'split'.
        Returns the keys that were changed so the interface can show them as derived.
        """
        changed: list[str] = []
        for _ in range(3):   # dependencies are shallow; a few passes reach a fixed point
            for f in FIELDS:
                v = self.values.get(f.key)
                if not f.requires or not f.active(v):
                    continue
                if any(self.values.get(dep) not in allowed for dep, allowed in f.requires.items()):
                    self.values[f.key] = False if f.type == "bool" else {} if f.type == "counts" else [] if f.type == "flags" else f.default
                    changed.append(f.key)
        for f in FIELDS:
            if f.type == "counts" and isinstance(self.values.get(f.key), dict):
                self.values[f.key] = {k: int(n) for k, n in self.values[f.key].items() if isinstance(n, (int, float)) and int(n) > 0}
            elif f.type == "flags":
                raw = list(self.values.get(f.key) or [])
                keep = []
                seen: set = set()
                dropped = False
                for x in raw:
                    if x in seen:
                        dropped = True
                        continue
                    seen.add(x)
                    opt = next((o for o in f.options if o.value == x), None)
                    if opt is None:
                        keep.append(x)   # unknown: leave for validate()
                        continue
                    if opt.requires and any(self.values.get(dep) not in allowed for dep, allowed in opt.requires.items()):
                        dropped = True
                        continue
                    keep.append(x)
                if dropped:
                    changed.append(f.key)
                self.values[f.key] = keep
        return sorted(set(changed))

    # -- access
    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def get(self, key: str, default=None) -> Any:
        return self.values.get(key, default)

    @property
    def gen(self) -> int:
        """Generation of the species/move pool (which Dex to load)."""
        return int(self.values["species_pool"][3:])

    @property
    def chart(self) -> str:
        """Type chart id (``gen1`` / ``gen2_5`` / ``gen6_plus``)."""
        return self.values["type_chart"]

    @property
    def generation_mechanics(self) -> str:
        """Best-effort label of which generation's mechanics this configuration resembles."""
        for g in ("gen3", "gen2", "gen1"):
            mech = {k: v for k, v in PRESETS[f"{g}_ou"].items() if FIELD_MAP[k].group not in (G_FORMAT, G_CLAUSE, G_BAG)}
            if all(self.values[k] == v for k, v in mech.items()):
                return g
        return "custom"

    # -- validation
    def problems(self) -> list[str]:
        out = []
        for f in FIELDS:
            v = self.values.get(f.key)
            if not f.allowed(v):
                out.append(f"{f.label}: invalid value {v!r}")
                continue
            for dep, allowed in f.requires.items():
                if f.active(v) and self.values.get(dep) not in allowed:
                    out.append(f"{f.label} = {v!r} requires {FIELD_MAP[dep].label} in {list(allowed)}")
            if not f.engine and v != f.default:
                out.append(f"{f.label} = {v!r} is not available yet")
            if f.type == "enum" and any(o.value == v and not o.available for o in f.options):
                out.append(f"{f.label} = {v!r} is not available yet")
        return out

    def validate(self) -> None:
        p = self.problems()
        if p:
            raise ValueError("; ".join(p))

    # -- derived
    def banlist(self) -> dict[str, list[str]]:
        """Effective bans: the pool generation's Standard banlist, the selected tier's format banlist (none for
        Custom), Baton Pass + trapping when that clause is on, and the room's own lists."""
        gen = f"gen{self.gen}"
        lists = [TIER_BANLISTS[gen]["standard"]]
        if self.values["tier"] in TIER_BANLISTS[gen]:
            lists.append(TIER_BANLISTS[gen][self.values["tier"]])
        combos: list[list[str]] = []
        for lst in lists:
            combos += [list(c) for c in lst["combos"] if list(c) not in combos]
        if self.values["baton_pass_trap_clause"]:
            combos += [list(c) for c in BP_TRAP_COMBOS[gen] if list(c) not in combos]
        return {
            "abilities": sorted(set().union(*(lst["abilities"] for lst in lists)) | set(self.banned_abilities)),
            "items": sorted(set().union(*(lst["items"] for lst in lists)) | set(self.banned_items)),
            "moves": sorted(set().union(*(lst["moves"] for lst in lists)) | set(self.banned_moves)),
            "species": list(self.banned_species),
            "combos": combos,
            "tiers": sorted(TIER_BANS.get(self.values["tier"], ())),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"preset": self.preset, "values": dict(self.values), "bannedSpecies": self.banned_species,
                "bannedMoves": self.banned_moves, "bannedItems": self.banned_items, "bannedAbilities": self.banned_abilities}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Rules":
        d = d or {}
        return cls(values=d.get("values"), preset=d.get("preset", "gen3_ou"), banned_species=d.get("bannedSpecies"),
                   banned_moves=d.get("bannedMoves"), banned_items=d.get("bannedItems"), banned_abilities=d.get("bannedAbilities"))

    def summary(self) -> str:
        label = PRESET_LABELS.get(self.preset, self.preset)
        changed = [k for k, v in self.values.items() if PRESETS[self.preset][k] != v and FIELD_MAP[k].group != G_BAG]
        extra = bool(self.banned_species or self.banned_moves or self.banned_items or self.banned_abilities)
        return label + (" (modified)" if changed or extra else "") + (" + bag items" if self.values.get("bag_items") else "")

    # -- model input
    def vector(self) -> list[float]:
        out: list[float] = []
        for f in FIELDS:
            if not f.in_vector:
                continue
            v = self.values[f.key]
            if f.type == "enum":
                out += [1.0 if o.value == v else 0.0 for o in f.options]
            elif f.type == "bool":
                out.append(1.0 if v else 0.0)
            elif f.type == "counts":
                out += [v.get(o.value, 0) / (f.maximum or 1) for o in f.options]
            elif f.type == "flags":
                s = set(v or [])
                out += [1.0 if o.value in s else 0.0 for o in f.options]
            else:
                out.append(v / (f.maximum or 1))
        return out

    @staticmethod
    def vector_size() -> int:
        return sum(len(f.options) if f.type in ("enum", "counts", "flags") else 1 for f in FIELDS if f.in_vector)

    def extras(self) -> list[str]:
        """Active settings with no Showdown counterpart (every other option reproduces some generation's Showdown
        rule).  They are kept as opt-in extras and never change a preset."""
        out = []
        v = self.values
        if v["bag_items"]:
            out.append("bag_items")
        if not v["switch_priority_clause"]:
            out.append("switch_priority_clause")
        if v["turn_limit"] != 1000:
            out.append("turn_limit")
        info = set(v.get("open_info") or [])
        sheets = {"moves"} | ({"abilities"} if v["abilities"] else set()) | ({"items"} if v["held_items"] else set())
        # Showdown: species are revealed only by Team Preview, the rest only by Open Team Sheets (needs Team Preview)
        if (not v["team_preview"] and info) or (v["team_preview"] and info not in ({"pokemon"}, {"pokemon"} | sheets)):
            out.append("open_info")
        return out

    def reveals(self, kind: str) -> bool:
        """Whether *kind* (pokemon / moves / abilities / items) is public from the start."""
        return kind in (self.values.get("open_info") or [])

    @classmethod
    def sample(cls, rng: random.Random | None = None, *, n_flips: int | None = None, v2: bool = False) -> "Rules":
        """A fully random valid configuration: every engine field is drawn on its own.

        Starts from the schema defaults, not from an official preset, then picks
        a uniformly random legal value for each implemented field. ``_normalize``
        then drops combinations that violate ``requires`` (e.g. Item Clause with
        held items off). Unavailable and ``engine=False`` options are never
        chosen. The nearest official preset is kept only as a label.

        ``n_flips`` is ignored (kept so older callers do not break).

        The v2 rule fields (``V2_FIELD_KEYS``) keep their Gen 3 defaults unless ``v2=True``; then each is drawn after
        all the v1 fields, so the v1 part of a draw is the same with or without it.
        """
        _ = n_flips
        rng = rng or random.Random()
        engine_fields = [f for f in FIELDS if f.engine and f.key not in V2_FIELD_KEYS and f.key not in PARITY_FIELD_KEYS]
        v2_fields = [FIELD_MAP[k] for k in V2_FIELD_KEYS] if v2 else []
        for _ in range(80):
            values = {f.key: _sample_field_value(f, rng) for f in engine_fields}
            values.update({f.key: _sample_field_value(f, rng) for f in v2_fields})
            values.update({k: FIELD_MAP[k].default for k in PARITY_FIELD_KEYS})
            preset = _closest_preset(values)
            try:
                r = cls(values=values, preset=preset)
            except ValueError:
                continue
            need = 1 if not r["species_clause"] else int(r["team_size"])
            if _legal_pool_size(r) < need:
                continue
            return r
        return cls(preset=rng.choice(list(PRESETS)))


def _closest_preset(values: dict[str, Any]) -> str:
    """Official preset whose values match *values* in the most fields (label only)."""
    best, best_n = "gen3_ou", -1
    for name, preset in PRESETS.items():
        n = sum(1 for k, v in preset.items() if k not in PARITY_FIELD_KEYS and values.get(k) == v)
        if n > best_n:
            best, best_n = name, n
    return best


_POOL_CACHE: dict[tuple[int, str], Any] = {}


def _legal_pool_size(rules: "Rules") -> int:
    """How many usage-listed species can actually fill a team under *rules*."""
    from .dex import Dex
    key = (rules.gen, rules.chart)
    dex = _POOL_CACHE.get(key)
    if dex is None:
        dex = Dex.load(*key)
        _POOL_CACHE[key] = dex
    bl = rules.banlist()
    banned_tiers, banned_species = set(bl["tiers"]), set(bl["species"])
    n = 0
    for sid, sp in dex.species.items():
        if sid not in dex.pools["speciesUsage"]:
            continue
        if sp.tier in banned_tiers or sid in banned_species:
            continue
        n += 1
    return n


def _sample_field_value(f: RuleField, rng: random.Random) -> Any:
    if f.type == "enum":
        opts = [o.value for o in f.options if o.available]
        return rng.choice(opts or [f.default])
    if f.type == "bool":
        return bool(rng.randint(0, 1))
    if f.type == "int":
        if f.key == "level":
            return rng.choice((50, 100))
        if f.key == "team_size":
            return rng.randint(f.minimum or 1, f.maximum or 6)
        if f.key == "turn_limit":
            return rng.choice((200, 500, 1000, 2000))
        return rng.randint(f.minimum if f.minimum is not None else 0,
                           f.maximum if f.maximum is not None else 1)
    if f.type == "flags":
        opts = [o.value for o in f.options if o.available]
        k = rng.randint(0, len(opts))
        return rng.sample(opts, k) if opts else []
    if f.type == "counts":
        if f.key == "bag_contents":
            opts = [o.value for o in f.options]
            k = rng.randint(0, min(6, len(opts)))
            picked = rng.sample(opts, k) if opts and k else []
            hi = f.maximum if f.maximum is not None else 5
            return {item: rng.randint(1, hi) for item in picked}
        return {}
    return f.default


def schema() -> dict[str, Any]:
    """JSON-friendly description of the schema for the interface."""
    return {
        "groups": list(GROUPS),
        "fields": [{
            "key": f.key, "group": f.group, "label": f.label, "desc": f.desc, "type": f.type, "default": f.default,
            "options": [{"value": o.value, "label": o.label, "desc": o.desc, "available": o.available, "group": o.group,
                         "requires": {k: list(v) for k, v in o.requires.items()}} for o in f.options],
            "requires": {k: list(v) for k, v in f.requires.items()}, "engine": f.engine,
            "min": f.minimum, "max": f.maximum, "inVector": f.in_vector,
        } for f in FIELDS],
        "presets": {k: {"label": PRESET_LABELS[k], "values": v, "note": PRESET_NOTES.get(k.split("_")[0], "")} for k, v in PRESETS.items()},
        "tierBans": {k: sorted(v) for k, v in TIER_BANS.items()},
        # effective entity bans of each generation's OU preset (the rules page shows these), plus the raw lists
        "banlists": {f"gen{g}": {k: v for k, v in Rules(preset=f"gen{g}_ou").banlist().items() if k in ("abilities", "items", "moves", "combos")}
                     for g in (1, 2, 3)},
        "tierBanlists": TIER_BANLISTS,
        # options with no Showdown counterpart (see Rules.extras)
        "extraRules": ["bag_items", "bag_contents", "switch_priority_clause", "turn_limit", "open_info"],
    }
