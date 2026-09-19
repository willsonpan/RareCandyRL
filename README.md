# pokemon_battle

Gen 3 (Ruby/Sapphire/Emerald) competitive Pokémon battle project: a rule-exact
simulator for training, RL battle agents, a team-completion model, an
opponent-inference model, and a game engine / interface for human play.

This directory contains the **data layer**, the **battle engine** (rules core /
simulator) and a **local web interface** for playing. No model code yet.

## Quick start: play in the browser

```
pip install flask          # only dependency of the web app
python -m web.server       # prints a local URL and a LAN URL
```

Open the local URL. Modes:

* **Play vs Random Bot** — the bot brings a random usage-based team and picks random legal actions.
* **Play vs Trained Bot** — placeholder, disabled until a trained policy is integrated (`web/bots.py`).
* **Multiplayer** — create a room (4-letter code); the other player opens the LAN URL on any
  device on the same network (or a second browser tab) and joins with the code. Each player only
  sees their own team in full; the opponent's Pokémon, moves and items are revealed as they appear.

The team builder offers all 73 pool species with their legal moves, abilities, items, natures
and EVs (with live stat calculation), "Common set" / "Random" fills from Smogon usage data,
JSON import/export, and server-side validation against the [Gen 3] OU rules. Teams are saved
in the browser.

## Layout

```
pokemon_battle/
  web/
    server.py              Flask API: rooms, team validation, bot / multiplayer battles
    bots.py                RandomBot; TrainedBot placeholder
    static/                index.html, app.js (vanilla JS, no build step), style.css
  engine/
    dex.py                 static data access (species, moves, abilities, items, type chart, natures)
    state.py               PokemonSet (team-builder input), Pokemon, Side, Field
    actions.py             Action / Request (the decision protocol)
    battle.py              turn order, move execution, gen 3 damage formula, statuses, switching
    effects/               handler registries: abilities.py, items.py, moves.py, conditions.py
    team.py                [Gen 3] OU legality checks + usage-based random teams
    rng.py, stats.py       seeded RNG, stat formulas
  tests/                   pytest suite (formula checks, mechanic scenarios, random-battle fuzz)
  data/
    pokemon/<id>.json      73 species in the gen3ou pool (one file each)
    move/<id>.json         113 moves in the pool (one file each)
    ability/<id>.json      44 abilities carried by pool species
    item/<id>.json         16 items in the pool
    typechart.json         gen 3 type chart, status/weather immunities, Hidden Power IVs
    natures.json           nature stat multipliers
    format_gen3ou.json     Smogon [Gen 3] OU ruleset and banlist
    pools.json             pool membership, selection parameters, coverage numbers
    raw/                   upstream downloads (git-ignored except MANIFEST.json and
                           Showdown's gen 3 mechanics mod, kept as engine reference)
  scripts/
    fetch_raw.py           download upstream sources into data/raw/
    build_data.py          build everything under data/ from data/raw/
    tsparse.py             tolerant parser for Showdown's TypeScript data files
```

Regenerate with (Python 3.10+, standard library only):

```
python scripts/fetch_raw.py --month 2026-08
python scripts/build_data.py --clean
```

`build_data.py --with-reference` additionally writes `data/reference/` (complete gen 3
tables: 392 species, 370 moves, 76 abilities, 106 items, all learnsets). Not
committed; only needed if the agent must recognise out-of-pool Pokémon (e.g. playing
on Showdown) or the team builder is opened to the full dex.

## Rules (`engine/rules.py`)

Every generation-dependent decision in the engine reads a `Rules` object. The schema covers
all selectable gen 1-3 rules in seven groups (core mechanics, damage and accuracy, statuses,
weather and hazards, move behaviour, format, clauses):

* **Mutually exclusive choices are enumerations** (crit rule gen 1 / 2 / 3, sleep rule, freeze
  rule, Struggle variant, weather sources, Spikes layers, stat formula, Special stat, tier...),
  so contradictory selections such as "Struggle typeless" and "Struggle Normal-type" cannot both
  be set.
* **Independent switches are booleans** (abilities, held items, 1/256 miss, stat glitch, every
  clause).
* **Dependencies** (`requires`) are declared per field. An option whose prerequisite is off is
  *derived*: it is reset automatically (e.g. turning held items off switches off Item Clause),
  reported in `Rules.derived`, and greyed out in the interface. Options that need data the
  project does not have yet (gen 1/2 species pools, gen 1 type chart, Team Preview) are marked
  `engine=False` and cannot be activated.
* **Presets** `gen{1,2,3}_{ou,uu,nu,ubers}` are complete assignments. Gen 1 and gen 2 presets
  apply those generations' *mechanics* (DVs and maxed stat experience, no natures, single Special
  stat and no items in gen 1, Speed-based or 17/256 crits, 1/256 miss, longer sleep with the
  waking turn lost, permanent or 10% freeze, Toxic becoming poison on switch, Leech Seed sharing
  the Toxic counter, the stat-recalculation glitch, no or move-only weather, 1/8 sandstorm,
  one Spikes layer, Normal-type Struggle, no Hyper Beam recharge after a KO) to the current gen 3
  pool until the gen 1/2 pools are built.
* `Rules.vector()` is the fixed-length rule vector for the models; `Rules.banlist()` and
  `validate_team(dex, team, rules)` enforce tiers (OU/UU/NU/Ubers ladders from Smogon tiers),
  the banned abilities/items/moves/combinations, Species/Item/Sleep-Moves clauses and the Baton
  Pass clauses (One Boost Passer, Speed Pass, One Baton Pass, Baton Pass Stat).

In the interface, choosing a mode opens a **rules page** (preset dropdown plus every field,
with unavailable options disabled) before the team builder; the builder shows the effective
rules and a **Change rules** button (room creator, until teams are ready; other players get a
read-only view). Changing rules re-validates teams and regenerates the bot's team.

## Engine

```python
from engine import Dex, Battle, PokemonSet, Rules, random_team, validate_team

dex = Dex.load()
rules = Rules(preset="gen3_ou")                                        # or Rules(values={...}, preset=...)
team_a, team_b = random_team(dex, seed=1, rules=rules), random_team(dex, seed=2, rules=rules)
validate_team(dex, team_a, rules)

battle = Battle(dex, team_a, team_b, seed=42, rules=rules)
battle.start()
while not battle.ended:
    choices = {}
    for side in (0, 1):
        req = battle.request(side)          # kind: "move" | "switch" | "wait" | "end"
        if req.kind not in ("wait", "end"):
            choices[side] = req.actions[0]  # any legal Action; RL policies pick from req.actions
    battle.step(choices)
print(battle.winner, battle.log_lines[-1])
```

* `Battle.request(side)` returns the legal `Action`s (move slots, switches, Struggle, recharge);
  `Battle.step({side: Action})` advances the state machine. Phases: a normal turn, forced
  replacements after faints, and a mid-turn Baton Pass switch. Illegal actions raise.
* Deterministic under a seed; `battle.clone()` deep-copies the whole state (for search).
* Pure Python, ~3,000 turns/s per process with logging on.
* `python -m pytest` runs the suite (formula values, ~40 mechanic scenarios, random-battle fuzz).

Implemented gen 3 mechanics: type-based physical/special split; gen 3 damage formula
(burn, screens, weather, crit ×2 at 1/16, STAB, type chart, 85–100% roll); stat stages
and accuracy/evasion tables; all 6 major statuses with gen 3 timers (sleep 1–4 turns, Rest 2,
Toxic escalation resetting on switch, 20% thaw, 25% full paralysis, Speed ×¼); Sleep and
Freeze Clause Mod; weather (5 turns from moves, indefinite from Sand Stream, chip damage
and immunities); Spikes (3 layers); switch order before moves with Pursuit interrupt;
speed ties; entry abilities firing after all switches land (Intimidate, Sand Stream,
Trace); Truant, Natural Cure, Pressure, absorb abilities, Flash Fire, Guts, Thick Fat,
Clear Body, Marvel Scale, Synchronize, contact abilities, trapping (Arena Trap, Magnet
Pull, Mean Look); all 16 pool items (gen 3 type items boost the stat, Choice Band lock,
Focus Band, pinch berries at end of turn, Lum/Chesto immediate); every pool move including
Substitute, Protect/Endure with the 1/2→1/4→1/8 chain, Baton Pass (boosts + passable
volatiles), Roar, Counter (Hidden Power counts as physical), Focus Punch, Encore, Taunt,
Torment, Imprison, Perish Song, Destiny Bond, Wish, Leech Seed, Rapid Spin, Knock Off,
Thief, Curse (both forms), Beat Up, Solar Beam, Hyper Beam recharge, Explosion (Def
halved, Damp), Struggle.

Known approximations (to revisit with differential tests against Showdown): residual
order follows Showdown's order numbers but is not verified tick-for-tick; stat-modifier
chains are applied as one rounded multiplier each rather than Showdown's 4096-based
`chainModify`; Beat Up hits never crit; Pursuit only interrupts start-of-turn switches
(not Baton Pass); confusion is not implemented because no pool move or ability causes it.

## Sources

| Data | Source |
|---|---|
| Species, moves, type chart, learnsets, natures | [poke-env](https://github.com/hsahovic/poke-env) static exports of Pokémon Showdown `Dex.forGen(3)` |
| Items, abilities, descriptions, format rules, gen 3 mod | [Pokémon Showdown](https://github.com/smogon/pokemon-showdown) `data/*.ts`, `data/text/*.ts`, `data/mods/gen{3..8}/*.ts`, `config/formats.ts` (MIT) |
| Usage statistics | [Smogon usage stats](https://www.smogon.com/stats/), `2026-08/chaos/gen3ou-1760.json` (high ladder, 217k battles) |

Showdown's `.ts` files are parsed as data, never executed. Function-valued
properties (event handlers) are recorded by name in a `handlers` list so the
engine author can see which entries need custom logic.

Licensing: Showdown and poke-env are MIT; Smogon's usage statistics are openly published
aggregate data used with attribution; Pokémon names and game data are Nintendo / Creatures /
GAME FREAK intellectual property used descriptively in a non-commercial research project.
See `THIRD_PARTY_NOTICES.md` for the full notices.

## Pool selection

All pools come from gen3ou usage at the 1760 rating cutoff (`pools.json` records the
exact parameters):

* **Species (73):** most-used species until cumulative usage ≥ 99.5% of team slots.
* **Moves (113):** usage-weighted over pool species until ≥ 99.5% of move slots
  (100 moves), plus any move with ≥ 10% share on some pool species, plus `struggle`
  and the base `hiddenpower`. Covers 99.7% of high-ladder move slots. Each Hidden
  Power type is a separate move id (Showdown convention); 10 types are in the pool.
* **Items (16):** ≥ 99.9% of item slots plus any item ≥ 2% on some pool species.
* **Abilities (44):** every ability a pool species can have. `sandveil` is included
  for completeness but flagged `bannedInGen3OU`.

Pool species files carry their complete gen 3 learnsets, so legality checks for
the pool need nothing else. Full-dex tables can be regenerated with
`--with-reference` if the vocabulary is widened later.

## Schema

Field names follow Showdown's dex schema (camelCase) so entries can be
cross-referenced with Showdown's implementation. Fields added by this project:

### `pokemon/<id>.json`

| Field | Meaning |
|---|---|
| `id`, `name`, `num`, `gen` | Showdown id, display name, dex number, generation introduced |
| `types`, `baseStats` | gen 3 values (e.g. Alakazam SpD 85) |
| `abilities` | gen 3 legal abilities only (later-gen slots removed) |
| `heightm`, `weightkg` | weight matters for Low Kick in gen 3 |
| `gender` / `genderRatio` | for Attract / Cute Charm |
| `prevo`, `evos`, `evoLevel` | evolution chain (gen 3 species only) |
| `tierGen3`, `bannedInGen3OU` | Smogon gen 3 tier; `true` if Uber |
| `canSketch` | Smeargle: any move is legal |
| `learnsetGen3` | `{move: {species_in_evo_chain: [source codes]}}` — gen 3 sources only (`3L` level, `3M` TM/HM, `3T` tutor, `3E` egg, `3S` event); moves inherited from pre-evolutions are included |
| `learnsetPool` | intersection of the gen 3 learnset with the move pool (Hidden Power expanded to pool types) |
| `usageGen3OU` | usage share, weighted count, per-set shares of moves / abilities / items, top 10 spreads (nature + EVs), top 15 teammates |

### `move/<id>.json`

| Field | Meaning |
|---|---|
| `category` | **gen 3 category, derived from type**: Normal/Fighting/Flying/Poison/Ground/Rock/Bug/Ghost/Steel are Physical, everything else Special. `categoryModern` keeps the gen 4+ value |
| `basePower`, `accuracy`, `pp`, `priority`, `target`, `flags` | gen 3 values from Showdown's gen 3 mod (`accuracy: true` = never misses) |
| `secondary`, `secondaries`, `boosts`, `status`, `volatileStatus`, `self`, `drain`, `recoil`, `multihit`, `critRatio`, `heal`, `weather`, `sideCondition`, `selfSwitch`, `forceSwitch`, `ohko`, `damage`, ... | Showdown declarative effect fields, present only when relevant |
| `condition` | data for the volatile / side condition the move creates, with its own `handlers` |
| `handlers` | Showdown event handlers implemented in code for this move (e.g. Counter: `damageCallback`, `onTry`). 42 of the 113 pool moves have any; the rest are fully declarative |
| `desc`, `shortDesc` | gen 3 wording where Showdown provides a gen-specific override (e.g. Crunch lowers Sp. Def in gen 3) |
| `bannedInGen3OU`, `inPool`, `usageGen3OU` | flags and usage share |

### `ability/<id>.json`, `item/<id>.json`

`name`, `num`, `gen`, `rating`/`flags`, Showdown declarative fields (`isBerry`,
`isChoice`, `boosts`, ...), `handlers` (after applying Showdown's gen 8→3 mod
chain, so e.g. Choice Band shows the gen 3 `onModifyAtk` handler),
`desc`/`shortDesc`, `bannedInGen3OU`, `inPool`, `species` (abilities) or
`usageGen3OU`.

### `typechart.json`

`damageTaken` codes: `0` neutral, `1` weak (×2), `2` resist (×½), `3` immune.
Includes gen 3 specifics (Steel resists Ghost and Dark; no Fairy type) and
status/weather immunities (`psn`, `tox`, `sandstorm`, ...).

## Gen 3 mechanics the engine must implement (data provided here)

* Type-based physical/special split (`category`).
* Abilities (76) and held items (106), including weather-setting abilities and
  pinch berries.
* Weather: Rain, Sun, Sandstorm, Hail (5 turns from a move, indefinite from an ability).
* Major statuses, volatile statuses and side conditions referenced by `status`,
  `volatileStatus`, `sideCondition`, `condition`.
* Priority brackets and `target` semantics (singles only).
* Smogon [Gen 3] OU clauses (`format_gen3ou.json`): Species, Sleep, Evasion, OHKO,
  Freeze, One Boost Passer, Speed Pass, Accuracy Trap; bans on Sand Veil, Soundproof,
  Quick Claw, Assist, Swagger and the Baton Pass trapping combos. No Team Preview.

Exact numeric mechanics (damage formula, crit rate 1/16 and ×2, paralysis Speed ×¼,
burn 1/8, sleep 1–4 turns, etc.) are documented in Showdown's gen 3 mod under
`data/raw/showdown/data/mods/gen3/` (`scripts.ts`, `conditions.ts`, `moves.ts`),
kept in the repository as the reference implementation.
