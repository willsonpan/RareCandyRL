# pokemon_battle

Gen 3 (Ruby/Sapphire/Emerald) competitive Pokémon battle project: a rule-exact
simulator for training, RL battle agents, a team-completion model, an
opponent-inference model, and a game engine / interface for human play.

This directory contains the **data layer**, the **battle engine** (rules core /
simulator), a **local web interface** for playing, and the **battle bot**
(`battle_bot/`, model slot A): the policy network of the original plan (behaviour
cloning + PPO, kept for comparison) and the current, strongest bot, a rollout search
whose positions are scored by a learned value network (see [Battle bot](#battle-bot)).
The other model slots (team completion, opponent inference, human prediction,
metagame) still run their heuristic baselines.

## Quick start: play in the browser

```
pip install flask          # only required dependency of the web app; PyTorch (optional) enables the learned bots
python -m web.server       # prints a local URL and a LAN URL
```

Open the local URL. Modes:

* **Play vs Random Bot** — the bot brings a random usage-based team and picks random legal actions.
* **Play vs Max Damage Bot** — picks the move with the highest expected damage from public
  information; only switches when forced (`heuristics/`).
* **Play vs Greedy Bot** — max damage plus KO / status bonuses and switching out of bad type
  matchups.
* **Play vs Trained Bot** — the policy network from the original training plan (behaviour cloning of
  Greedy, then PPO; `battle_bot/agent.py`). Listed when PyTorch is installed and `checkpoints/ppo/latest.pt`
  (or `$RARECANDY_CHECKPOINT`) exists. It never beat Greedy and stays for comparison.
* **Play vs Search Bot** — the strongest bot: looks a few turns ahead in many guesses of your hidden
  information and scores each line with a learned position value (`sharp` + `checkpoints/vq100k.pt`;
  73.7% / 86.8% against Greedy under random rules / [Gen 3] OU). Configured by search specs in
  `checkpoints/bot.json` or `$RARECANDY_BOT`; without PyTorch or the checkpoint it scores with the HP rule.
* **Play vs Search Bot (deep)** — the same bot with a larger look-ahead budget (`sharp_deep`); slower.

The opponent bot can also be changed in the team builder (**Opponent bot**) until you press Ready. The
**Models** page (top bar) explains every helper below and how to read its output.

Bots only see `observe(battle, side)`, never the raw battle. The search bots are the one exception: they
receive the battle to copy and simulate it, but re-draw everything their side has not seen before simulating,
so only public information decides their move. `python scripts/eval_bots.py`
plays every pair of bots and prints win rates (`--preset`, `--rules`, `-n`).
* **Multiplayer** — create a room (4-letter code); the other player opens the LAN URL on any
  device on the same network (or a second browser tab) and joins with the code. Each player only
  sees their own team in full; the opponent's Pokémon, moves, abilities and items stay hidden
  unless the **Visible to the opponent** rule marks them public, or they appear in battle.
  **Team Preview** (off in every preset) lets both players choose a lead after seeing that
  public information.

The team builder offers all 73 pool species with their legal moves, abilities, items, natures
and EVs (with live stat calculation), "Common set" / "Random" fills from Smogon usage data,
JSON import/export, and server-side validation against the [Gen 3] OU rules. Teams are saved
in the browser.

On the rules page, **Random rules** draws a uniformly random legal value for every implemented
field (then drops combinations that contradict each other) — the same sampler the evaluation
scripts use for their random-rules runs, so anything it offers is playable. It does **not**
start from an official preset and flip a few switches. In the team builder, **Validate** and **Ready** both
check the team against the room's own ruleset server-side and the result names it, e.g.
*"Team is valid for [Gen 1] Ubers (modified) (5 Pokemon)."*

### Helpers you can switch on

Each one is a slot the corresponding model will later plug into, and each has an algorithmic
baseline that only reads public information and adapts to the selected rules.

* **Fill team** (team builder) — a selection box whose options are also buttons: clicking
  *Random*, *Heuristic* or *Model* builds the team with that selector right away.
  *Random* samples species and sets from usage stats; *Heuristic* is a greedy builder that
  weighs type coverage, shared weaknesses, roles and usage inside the legal pool
  (`heuristics/select.py`); *Model* is the unbuilt set-completion model.
* **Predicted metagame** (team builder) — species usage under the selected rules
  (`heuristics/meta.py`). Starts from Smogon usage of the pool in force and reweights by
  bans, sleep/OHKO clauses, held items off, and type-chart drops. The learned
  counterfactual-ladder model (J) will occupy this slot later.
* **Opponent analysis** (battle screen) — a dropdown: *Off*, *Heuristic analyzer* or the
  unbuilt *Model analyzer*. The heuristic one predicts the opponent's moves, ability, item and
  spread from the usage statistics of the pool in force and narrows them with everything the
  battle has revealed, then reports their hardest hit on you, the speed comparison, which of
  your Pokémon matches up best, and who is probably still on their bench
  (`heuristics/analysis.py`). It runs server-side on `observe(battle, side)`, so it physically
  cannot read a hidden set.
* **Human predictor** (battle screen) — a *separate* dropdown plus a rating box. The heuristic
  stand-in (`heuristics/predict.py`) softmaxes greedy action scores at a temperature that
  depends on rating: ~1000 looks near-random, ~1800 collapses onto greedy. It is not trained
  to win. The learned rating-conditioned clone (G) needs human replays.
* **Verifier** (battle screen) — grades type-chart, speed, damage, KO and legality claims
  against public information as true / false / unknown (`heuristics/verify.py`). Unknown is
  the honest answer when hidden spreads/abilities can change the verdict, or a conditional
  mechanic is unsupported. Damage is potential damage divided by **maximum** HP, including
  overkill; KO estimates use remaining HP once and account for public conditions such as
  Substitute, charge turns, accuracy/evasion and status. These estimates assume the current
  target stays in and the public state does not change before your move. Type claims are
  explicitly about the type chart; damage/KO calculations also account for abilities.
  Confusion and trapping restrictions are observable without revealing their random timers;
  successful waking/thawing attacks use the cured status for damage calculation.
  Legality and turn-specific claims require a trusted `Request` passed separately to
  `check_claim(..., request=req)`; an action list inside the claim is not evidence.
  Eval scripts may peek at the real Battle for independent, seeded rollout labels; the
  helper never receives the real Battle. Evaluation reports all five claim types separately.

Registries for all five live in `web/models.py`.

Baseline numbers (both sides playing the greedy policy, so only the helper differs):

```
python scripts/eval_selectors.py -n 300              # heuristic vs random teams
python scripts/eval_analysis.py  -n 120              # move recall with nothing seen
python scripts/eval_verify.py    -n 150 --random-rules
python scripts/eval_predict.py   -n 150
python scripts/eval_meta.py      -n 200 --random-rules
python scripts/tune_heuristics.py                    # joint 2500-5000 game retune of A–J
```

The tuner patches the constants straight into the `heuristics/*.py` sources (`--json PATH` additionally writes
a report). Latest run (joint mode, seed 21, on the Showdown-parity engine; confirmed on fresh games):
Greedy beats Max Damage 65.6% (164-82-4) and Random 90.4% (226-21-3); predictor score 0.897 (agreement with
Greedy at 1800: 86.3%); verifier score 0.918 with 99.9% accuracy; analyzer score 0.787; heuristic team
selector 60.8% vs random teams; predicted-metagame teams 48.0% vs random teams. Kept changes: predictor
`T_AT_1000` 6.6 -> 7.92 and `P_BLUNDER_1000` 0.384 -> 0.4608, Greedy `W_TAKEN` 134.4 -> 161.3 and `W_SWITCH`
18.0 -> 14.4, metagame `W_ITEMS_OFF` 0.30 -> 0.36. The battle and metagame changes came from 160-game trials
(about +-3.6 points of noise), so a paired A/B run of old vs new Greedy weights is the way to confirm them.

### Verifier test plan

Install the test dependencies (`python3 -m pip install pytest flask`), then run:

```sh
python3 -m pytest tests/test_verify.py tests/test_verify_regressions.py tests/test_verify_execution.py tests/test_verify_eval.py tests/test_web.py tests/test_observe.py
python3 -m pytest
node --check web/static/app.js
python3 scripts/eval_verify.py -n 100 --seed 42 --label-samples 64 --json /tmp/verifier-eval.json
python3 scripts/tune_heuristics.py --target verify --mode descent --traces 40 --confirm 40 --no-patch
```

The regression suite checks injured-target KO arithmetic, full-bar damage percentages,
ordered overkill ranges, public defense boosts applied once, zero-damage immunity claims,
Substitute, accuracy/evasion boosts,
Thunder weather accuracy, Solar Beam's charging/charged/sun states, paralysis/sleep/freeze,
PP/recharge/Encore/Choice restrictions, Struggle, hidden-speed uncertainty, forged action
lists, hidden-set isolation, invalid numeric claims, gen 1's hidden stat-recalculation flag,
and gen 1–3 rules. Execution regressions also cover confusion with paralysis, Gen 1 trapping
and release, chip-mode trapping, the accuracy of continuing traps, hidden timer isolation,
and Guts damage after waking/thawing. Evaluation tests
also ensure real-engine labels do not mutate battles, use effective turn speed, cover all
five claim types, respond to changed damage/KO thresholds, and report ambiguous sampled
labels separately.

For a manual interface check, start `python3 -m web.server`, begin a bot battle, and enable
**Heuristic verifier**. Check that damage uses maximum HP, estimates show ordered ranges,
unknown verdicts explain missing evidence, and changing turn conditions refreshes the claims.
In controlled rooms, test a low-HP target with Substitute, a charging Solar Beam, and an
exhausted attack: none should receive a false guaranteed-KO assertion. Repeat under gen 1,
gen 2, and gen 3 presets and with abilities/items disabled. In Gen 1, use Confuse Ray and
Wrap to check that confusion makes KO uncertain and a trapped attacker deals no damage;
the restriction should clear when the trap ends. Check browser console errors
and that hidden opponent bench/set details never appear.

Acceptance: all verifier/API regressions pass, generated supported claims never contradict
their checker, and damage/KO evaluation has nonzero samples. Inspect each claim type's
accuracy **and coverage**; unknown is an intentional result. Damage/KO gold labels are
seeded Monte Carlo estimates, so increase `--label-samples` and repeat independent seeds
before treating benchmark percentages as stable. Labels whose approximate 95% intervals
cross the benchmark threshold/tolerance are reported separately and skipped in accuracy.
Conditional/multi-hit moves that are not yet modelled must show unknown with a reason.

## Layout

```
pokemon_battle/
  web/
    server.py              Flask API: rooms, team validation, bot / multiplayer battles
    bots.py                RandomBot, TrainedBot (BC + PPO network), SearchBot / DeepSearchBot (search with the
                           learned position value); registers the heuristic bots
    models.py              registries for the model slots: team selectors, opponent
                           analyzers, human predictors, verifiers, metagames
    static/                index.html, app.js (vanilla JS, no build step), style.css
  heuristics/
    score.py               observation-only scoring (expected damage, matchup, per-action scores)
    bots.py                MaxDamageBot / GreedyBot on the bot protocol
    select.py              team selection baseline: coverage / weaknesses / roles under the rules
    analysis.py            opponent set-inference baseline from public information only
    verify.py              process-verifier baseline: true / false / unknown on public claims
    verify_calc.py         public-position engine calculations with hidden-stat bounds
    predict.py             rating-conditioned action predictor (greedy scores + temperature)
    meta.py                counterfactual usage: Smogon prior reweighted by the rules
  scripts/eval_bots.py     bot vs bot win rates under any ruleset
  scripts/eval_selectors.py  team builder A vs B with the same battle policy on both sides
  scripts/eval_analysis.py   analyzer beliefs graded against the opponent's real sets
  scripts/eval_verify.py     verifier claims graded against engine labels
  scripts/verify_labels.py   independent seeded engine rollouts for damage/KO labels
  scripts/eval_predict.py    1800-rated predictor vs greedy; 1000-rated entropy check
  scripts/eval_meta.py       predicted-usage teams vs random teams
  scripts/tune_heuristics.py joint / coordinate-descent tuner for all six heuristics
  scripts/cc_rank_shift.py   noise-corrected reading of continuation_check output (does the continuation
                             policy change how actions compare)
  command.md               every command: tests, UI, Showdown check, heuristic tuning, RL training steps
  battle_bot/              learned battle bot (model slot A). Original plan, kept for comparison: features (with a
                           damage / KO / speed mechanics block), model, rollout, data / collect_bc, clone, ppo, pool,
                           agent, eval / compare; rationale in battle_bot/README.md, commands in command.md.
                           Current bot: rollout search with a learned position value (see "Battle bot")
    features.py            observation / rules / legal actions -> tensors; ActionIndexer
    mech.py                mechanics-block numbers from heuristics' tactical_view (bench switch-ins optional)
    model.py               BattleNet: rule + battle encoders, policy / value / belief heads
    rollout.py             play games with any policies, record Transitions
    clone.py, train_bc.py  behaviour cloning from GreedyBot
    pool.py                opponent pool (past checkpoints + heuristic bots)
    ppo.py, train_ppo.py   self-play PPO
    agent.py               LearnedBot (bot protocol for the lobby)
    eval.py, train_eval.py win rates vs Greedy / Max Damage / Random
    value.py, train_value.py  value models for rollout ends; the first learned judge (Monte Carlo value from
                           game results) is superseded by V (vq_net.py)
    search.py              rollout search: presets, search specs, learned value at rollout ends, cost counters
    determinize.py         guessed worlds: re-draw everything the searching side has not seen
    particles.py           opponent filter: weight guesses by the opponent's past choices (shelved)
    costs.py               deterministic cost counters (Greedy evaluations, engine steps, worlds, encodings)
    search_eval.py         search vs an opponent over many games (win rate, per-game JSON)
    paired.py              paired comparison of two runs on the same seeds (runs may be merged seed blocks)
    h2h.py                 mirrored head-to-head between two bots (each seed played twice, bots swapped)
    behavior.py            behaviour policies for data collection (Greedy variants, Max Damage, random, fast search)
    records.py             replayable game records
    collect_rl.py          game collection with oracle action labels on sampled positions
    oracle.py              per-action values: the action, then Greedy for both sides to the end
    rl_dataset.py          encode game records into training rows
    afterstates.py         ranking problems: positions a few steps after each candidate action, oracle-labelled
    state_features.py      position encoder for the value network (mechanics block: full / nobench / none)
    vq_net.py, train_vq.py position value V and action values Q; training, data curve, ablations
    qbench.py              fixed-position benchmark: regret and cost of any decision procedure
    continuation_check.py  step-6 kill switch: action values with our side continuing by the search vs Greedy
    profile_leaf.py        time per cost unit (Greedy evaluation, engine step, copy, guess, encoding)
  tests/showdown_differential/  engine-vs-Showdown harness (setup.sh builds the pinned Showdown; run.py)
  engine/
    dex.py                 static data access (species, moves, abilities, items, type chart, natures)
    state.py               PokemonSet (team-builder input), Pokemon, Side, Field
    actions.py             Action / Request (the decision protocol)
    battle.py              turn order, move execution, gen 3 damage formula, statuses, switching
    effects/               handler registries: abilities.py, items.py, moves.py, conditions.py
    observe.py             what a side is allowed to know (own team full; opponent = open_info + revealed)
    rules.py               selectable mechanics, format rules, Team Preview / open information
    team.py                [Gen 3] OU legality checks + usage-based random teams
    rng.py, stats.py       seeded RNG, stat formulas
  tests/                   pytest suite (formula checks, mechanic scenarios, random-battle fuzz)
  data/
    gen3/                  gen3ou pool: 73 species / 113 moves / 44 abilities / 16 items
    gen2/                  gen2ou pool: 56 species / 102 moves / 6 items (no abilities)
    gen1/                  gen1ou pool: 27 species / 47 moves (no items or abilities), 15-type chart
      pokemon/<id>.json    one file per species: base stats, types (+ typesByChart), learnset, usage
      move/<id>.json       one file per move (generation-specific data, e.g. gen 1 Explosion 170; + typeByChart)
      ability/, item/      one file each (empty for generations without them)
      format.json          Smogon [Gen N] OU ruleset and banlist
      pools.json           pool membership, selection parameters, coverage numbers
    typecharts/gen1.json   selectable type charts (15 types) ...
    typecharts/gen2_5.json ... and 17 types; each with status/weather immunities
    natures.json           nature stat multipliers (shared)
    raw/                   upstream downloads (git-ignored except MANIFEST.json and
                           Showdown's gen 1-3 mechanics mods, kept as engine reference)
    rl/                    generated: game records (v1, 100k games), encoded rows (v1_enc), afterstate
                           ranking problems (v1_aft23)
    qbench/                generated: the 3,000-position benchmark with oracle labels (v1)
  checkpoints/             trained models (vq100k.pt is the Search Bot's value network; bot.json, optional,
                           configures the lobby's search bots)
  runs/                    experiment results (phase0, phaseA, phaseB, phaseC; archive/ holds superseded sweeps)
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

`build_data.py --gen 1 2 3` selects generations; `--with-reference` additionally writes
`data/genN/reference/` (complete tables for that generation, e.g. 392 species / 370 moves /
76 abilities / 106 items for gen 3, all learnsets). Not committed; only needed if the agent
must recognise out-of-pool Pokémon (e.g. playing on Showdown) or the team builder is opened
to the full dex. Gen 1-2 learnsets come from Showdown's `mods/gen2/learnsets.ts` (gen 2 may
use gen 1 sources via Time Capsule; gen 1 OU has no tradebacks). Moves the engine does not
implement (`UNSUPPORTED_MOVES` in `build_data.py`, e.g. Rollout, Bide, Transform, Metronome)
are excluded from the pools and listed in `pools.json`.

`Dex.load(gen, chart)` loads one generation's pool under one type chart; a battle's
`Rules["species_pool"]` and `Rules["type_chart"]` decide which, and the interface fetches
`/api/dex?gen=N&chart=C` accordingly (saved teams are kept per generation).

**Type chart as an independent rule.** `type_chart` is `gen1` (15 types), `gen2_5` (17) or
`gen6_plus` (18, reserved until gen 6+ data exists). When the chart lacks a type the pool uses,
`Dex.load` derives a *modified pool*: species and moves are retyped to their historical typing
for that chart's era where one exists (`typesByChart` / `typeByChart`, from Showdown's
per-generation dexes: Magneton is pure Electric under the gen 1 chart), otherwise they lose the
missing type (Tyranitar becomes pure Rock), and anything left without a type is removed
(Umbreon, Registeel, Crunch, Hidden Power Steel...). Move categories are recomputed from the
new type. `Dex.modifications` records the changes; the team builder and Dictionary show them.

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
  project does not have yet (per-move physical/special split, Team Preview) are marked
  `engine=False` and cannot be activated.
* **Presets** `gen{1,2,3}_{ou,ubers}` are complete assignments. Gen 1 and gen 2 presets
  select that generation's pool and type chart and apply its *mechanics* (DVs and maxed stat
  experience, no natures, single Special stat and no items in gen 1, Speed-based or 17/256 crits,
  1/256 miss, longer sleep (gen 1 also losing the waking turn), 63/256 full paralysis, permanent or
  end-of-turn 25/256 freeze thaw with only burning moves thawing, gen 2 Pursuit as an ordinary move,
  Toxic becoming poison on switch, gen 1 Leech Seed sharing the Toxic counter and 1/16 poison / burn,
  the stat-recalculation glitch, no or move-only weather, 1/8 sandstorm, one Spikes layer,
  Normal-type Struggle, no Hyper Beam recharge after a KO, gen 1 partial trapping that skips the
  target's turns, no secondary status from a move of the target's own type, status damage right
  after the afflicted Pokémon's move, the gen 2 end-of-turn order, and fainting cancelling only the
  remaining moves). Pool and mechanics are independent fields, so e.g. gen 3 mechanics on the
  gen 1 pool is a legal custom configuration.
* `Rules.vector()` is the fixed-length rule vector for the models; `Rules.banlist()` and
  `validate_team(dex, team, rules)` enforce tiers (OU / Ubers ladders from Smogon tiers;
  UU / NU are not offered because the shipped pools leave too few legal species),
  the banned abilities/items/moves/combinations, Species/Item/Sleep-Moves clauses, the Baton
  Pass clauses (One Boost Passer, Speed Pass, One Baton Pass, Baton Pass Stat) and the Accuracy
  Trap Clause. Banlists follow Showdown's formats per tier: the generation's Standard banlist
  always applies (gen 1 Dig / Fly, gen 2 sleep + trapping), OU adds its format bans (gen 3: Sand
  Veil, Soundproof, Quick Claw, Assist, Swagger, Smeargle + Ingrain) and [Gen 3] Ubers instead bans
  Baton Pass and Wobbuffet + Leftovers, without Freeze Clause Mod. Custom uses only Standard.
* Every option reproduces a rule some generation actually has in Showdown, so a custom mix is a
  combination of real per-generation rules. The exceptions are opt-in **extra rules**, off in every
  preset and listed by `Rules.extras()` (and `schema()["extraRules"]`): **bag items**, Switch Priority
  Clause *off* (player 1 switches first, as in Emerald link battles; Showdown always uses Speed), a turn
  limit other than Showdown's 1000, and opponent-information settings Showdown cannot express (Showdown
  reveals species only through Team Preview, and moves / ability / item only through Open Team Sheets).
  Team legality is deliberately more lenient than Showdown's validator in one way that never affects a
  battle: egg-move / event move combinations are not checked.
* Gen 1 and gen 2 presets select those generations' calculation rules, copied from Showdown's gen 1 / gen 2
  mods: **Damage and stat calculation** (gen 3 fixed-point modifiers; gen 2 / gen 1 stage tables, 999 cap,
  stats of 256+ divided by 4, crit / weather / STAB / type steps on integers, 217-255 roll, gen 2 stat items,
  the gen 2 Present and Belly Drum quirks, gen 1-2 confusion damage and Substitute), **Accuracy and effect
  chances** (percent; gen 2 out of 256 where 100% never misses; gen 1 out of 256 where even 100% misses
  1/256), **No secondary status from the move's own type** (none / burn and freeze in gen 2 / paralysis,
  burn and freeze in gen 1), **Sleeping or frozen targets cannot flinch** and **Roar / Whirlwind only as the
  last action** (gen 2), **Substitute** (gen 3 / gen 2 / gen 1 blocking and damage rules), **Protect / Endure in a
  row** (gen 3-4 halving chance / gen 2 x/255 chain), **Counter** (gen 2-3 last physical hit / gen 1 last damage in
  the battle) and a gen 1 option for **Fainting before the end of the turn** (the rest of the turn, timers
  included, is skipped). Under the gen 1 calculation rules the engine keeps Showdown's gen 1 stored "modified
  stats" (paralysis / burn drops applied once, wiped by a stat change, re-applied by the foe's stat moves), and the
  gen 1 Wrap, Hyper Beam recharge, sleep / freeze move selection and Counter bookkeeping follow Showdown's gen 1
  mod. Gen 1-2 keep Toxic's counter in Showdown's retained residualdmg form. Saved rules using the old `miss_1_256` / `same_type_status_immunity` switches are
  translated automatically. Gen 1-2 stats use +63 for maxed stat experience (Tyranitar 403 HP / 366 Atk in
  gen 2) and 40-PP moves top out at 61 PP.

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
* `battle.action_log` lists what each side actually executed, as `("move", turn, side, move_id)` and
  `("switch", turn, side, team_slot)` entries (Pursuit on a switching target included); the opponent filter
  reads it.
* Pure Python, ~3,000 turns/s per process with logging on.
* `python -m pytest` runs the suite (formula values, ~40 mechanic scenarios, random-battle fuzz).

Implemented gen 3 mechanics: type-based physical/special split; gen 3 damage formula
(burn, screens, weather, crit ×2 at 1/16, STAB, type chart, 85–100% roll); stat stages
and accuracy/evasion tables; all 6 major statuses with gen 3 timers (sleep 1–4 turns, Rest 2,
Toxic escalation resetting on switch, 20% thaw, 25% full paralysis, Speed ×¼); Sleep and
Freeze Clause Mod; weather (5 turns from moves, indefinite from Sand Stream, chip damage
and immunities); Spikes (3 layers); switch order before moves with Pursuit interrupt;
speed ties; each switch resolving completely (Spikes, Intimidate, Sand Stream, Trace)
before the next action; Truant, Natural Cure, Pressure, absorb abilities, Flash Fire, Guts, Thick Fat,
Clear Body, Marvel Scale, Synchronize, contact abilities, trapping (Arena Trap, Magnet
Pull, Mean Look); all 16 pool items (gen 3 type items boost the stat, Choice Band lock,
Focus Band, pinch berries at end of turn, Lum/Chesto immediate); every pool move including
Substitute, Protect/Endure with the 1/2→1/4→1/8 chain, Baton Pass (boosts + passable
volatiles), Roar, Counter (Hidden Power counts as physical), Focus Punch, Encore, Taunt,
Torment, Imprison, Perish Song, Destiny Bond, Wish, Leech Seed, Rapid Spin, Knock Off,
Thief, Curse (both forms), Beat Up, Solar Beam, Hyper Beam recharge, Explosion (Def
halved, Damp), Struggle.

Turn structure and end-of-turn ordering follow Showdown's simulator (`sim/battle.ts`
`fieldEvent('Residual')`, `faintMessages`, `checkFainted` at the pinned commit) and were
checked against gen 3 OU replays: a Pokémon that faints during the move phase cancels the
rest of the turn and is replaced *before* the end-of-turn effects (the newcomer takes that
turn's sandstorm damage); end-of-turn handlers are sorted by Showdown's order / Speed /
sub-order (`engine/residual.py`), so the faster Pokémon's Leftovers, Leech Seed and poison
all resolve before the slower Pokémon's Leftovers; Wish lands before weather; screens
expire first; Perish Song and Truant come last. Gen 1–2 use Showdown's gen 2 order and
after-move status timing. All of this is rule-conditioned (`faint_handling`,
`end_of_turn_order`, `status_damage_timing`, `poison_damage`).

### Showdown parity

The gen 3 engine was compared with Showdown (`3661ce4`, the official simulator and `gen3ou`
validator) on 10,000 generated OU battles; every reviewed difference is fixed and has a minimal
regression test in `tests/test_showdown_parity.py` (audit case ids in the comments). In short:
modifiers use Showdown's truncated 4096-based constants and are chained per event (Guts + Choice
Band is one x2.25; type items are 4505/4096); drain and recoil round down (drain into a Substitute
rounds up); every hit of a multi-hit move checks the Substitute again, and self effects still apply
through one; Explosion keeps the user's stat stages for its hit; Beat Up is a typeless special
multi-hit move that respects Protect, crits, Light Screen and the slot order; Memento faints its
user even if its drops fail; Destiny Bond ends whenever the next move is prevented; two Perish Song
counts expiring together are resolved before the winner check; Sleep Clause Mod ignores Rest and
covers Effect Spore; gen 3 Sleep Talk turns are added back on switch-in; Pursuit hits a switching
Pokémon without pre-move checks (it never intercepts Baton Pass: Showdown's Baton Pass skips the
BeforeSwitchOut event, so Pursuit hits the incoming Pokémon later at normal power); a Baton Pass recipient fainting to Spikes is replaced
before the turn resumes; Mean Look ends for good when its user leaves; Trace reverts on switching
out and a traced ability does not activate; Wish heals half of the recipient's HP; Pressure follows
Showdown's pressure targets and charges Sleep Talk for the move it calls; a focusing Pokémon cannot
flinch; Thief fails after Knock Off; Encore can lock Sleep Talk; Imprison-sealed moves stay
selectable (so the request reveals nothing) and fail when used.

A second differential pass (`tests/showdown_differential/`, which downloads and builds the pinned Showdown,
plays the same generated battles in both simulators with every random draw pinned, and compares the full
state after every decision) found and fixed further differences, each with a regression test in
`tests/test_showdown_parity_followup.py`: exact speed ties, Roar's replacement and simultaneous switch-ins
resolved exactly like Showdown's `speedSort` / `runSwitch` (one Pokémon at a time; in gen 3 a faster
newcomer's Spikes KO cancels the slower one's entry effects); Encore lasts 3-6 turns with no extra turn;
Flash Fire boosts damage (chained with the screens), not the attacking stat; Toxic's counter resets on
entry; a Choice item obtained with Thief locks the user. With these, all 10,000 generated [Gen 3] OU battles
(seed 20261003, 100-turn cap) match Showdown at every decision, including those with equal-Speed turns.
The same harness runs Showdown's `gen2ou` and `gen1ou`: with the gen 1 / gen 2 presets the engine matches
all 1,500 gen2ou and all 2,000 gen1ou test battles (regressions in `tests/test_showdown_parity_gen12.py`).

Showdown itself rejects an Imprison-sealed choice and asks again; this engine has no re-request
step, so the choice is accepted and the move fails at execution with the Imprison message.
The in-repo copies of Showdown's gen 3 mod (`data/raw/`, pinned to `2ddfa04` with the data build)
predate two `3661ce4` changes the engine follows: Pressure against a called move is charged to the
calling move, and Pursuit's interception passes its source effect. No known mechanics differences remain in the tested gen 1-3 OU pools. Gen 1 behaviours that the shipped
pools cannot reach (Bide, Transform, Metronome, Mirror Move, Haze, Thrash / Petal Dance, Dig / Fly) are not
implemented, as those moves are excluded from the pools.

## Battle bot

### The original plan, and why the bot changed

The original plan for model slot A was a policy network trained in two stages: clone Greedy's choices
(behaviour cloning), then improve the clone with self-play PPO against a pool of past checkpoints and
heuristic bots (`features.py`, `model.py`, `clone.py`, `train_bc.py`, `ppo.py`, `train_ppo.py`, `pool.py`,
`agent.py`). It is fully implemented and kept, and the change log below records every repair made along the
way. It never beat Greedy: the network reached 44-49% against Greedy, and PPO against Greedy stayed flat in
three configurations (it gained ~4 points against Max Damage). A rollout search on copies of the battle beat
Greedy by about 20 points without any training. So the bot became a search, with learning applied where the
search is weakest: judging where a line of play ends up.

### How the Search Bot decides

At each decision `battle_bot/search.py`:

1. guesses the opponent's hidden information: everything the searching side has not seen (unrevealed
   Pokémon, moves, abilities, items, stat spreads, exact HP) is re-drawn for each guessed world
   (`determinize.py`), so the decision never depends on a hidden set;
2. takes Greedy's best few actions as candidates (6 in `sharp`);
3. plays each candidate a few steps ahead in every guessed world, with Greedy choosing for both sides
   afterwards and the same random numbers for every candidate;
4. scores where each line ends with the learned position value V (`vq_net.py`), or with the HP rule when
   no checkpoint is given;
5. keeps Greedy's move unless another candidate is clearly better (`min_gap`).

| Preset | Rollouts per candidate | Steps after the move | Candidates | Use |
|---|---|---|---|---|
| `fast` | 4 | 2 | 3 | data collection, tests |
| `sharp` | 8 | 2 | 6 | the lobby's Search Bot and every reported result |
| `sharp_d1`, `sharp_d3` | 8 | 1, 3 | 6 | depth controls |
| `sharp_deep`, `long` | — | — | — | larger budgets (`long`: 6 steps) |

Depth counts the steps **after** the searched move, so `sharp` makes 3 engine steps per rollout. Any search is
named by a spec, `<preset>[+priv][@field=value,...][:checkpoint]`: for example `sharp:checkpoints/vq100k.pt`,
`sharp_d1@min_gap=0.01:checkpoints/vq100k.pt`, or `sharp+priv`. The last one is a privileged search that sees
the real hidden sets; it is used only to measure the cost of hidden information, and the lobby refuses it.

### The learned position value V

V is trained by supervised learning on rollout values; it is not trained by RL yet.

1. **Games** (`collect_rl.py`): 100,000 games between a mix of behaviour policies (`behavior.py`: Greedy 25%,
   Greedy with randomised choices 30%, ε-Greedy 15%, fast search 15%, Max Damage 10%, random 5%), 22.6 steps
   per game, stored as replayable records (`records.py`). Two positions per game are labelled with **oracle
   action values** (`oracle.py`): each legal action followed by Greedy for both sides to the end, 32 rollouts
   per action. 200,000 labelled positions, 157 core-hours, 0 replay mismatches.
2. **Rows** (`rl_dataset.py`): about 2.1 million training positions from 90,000 training games (10,000 held
   out), encoded by `state_features.py`. The mechanics block skips the bench switch-in numbers
   (`--mech nobench`): as accurate as the full block and about 40% cheaper to encode.
3. **Ranking problems** (`afterstates.py`): for each labelled position, the positions 2 and 3 steps after
   every candidate action (2 seeds), labelled with the oracle values; 400,000 problems. These match where
   `sharp` evaluates (3 steps).
4. **Training** (`train_vq.py`): V fits game results, oracle values and the afterstate rankings; a Q head
   fits the oracle values.

On held-out data V100k ranks afterstates better than the HP rule (regret 0.1576 vs 0.1719) and predicts
oracle values much better (MSE 0.244 vs 0.434). Its Q head is the first learned policy to beat Greedy
offline (Q regret 0.1927 vs 0.2021). The data curve was still improving at 100k games, with diminishing
returns (afterstate V - HP: -0.0078 at 22.5k games, -0.0124 at 45k, -0.0143 at 90k).

### Results

Against Greedy, paired games (same seeds and teams for both bots; two blocks of 800 at seeds 7,600,000 and
7,600,400):

| Bot | Random rules | [Gen 3] OU | Note |
|---|---|---|---|
| BC + PPO network | 44-49% | — | original plan |
| `sharp`, HP rule | 70.4% | 80.3% | 1,600 games each |
| `sharp` + V trained on 18k games | 70.8% (+0.4 ± 2.4) | — | no gain |
| **`sharp` + V100k** | **73.7% (+3.3 ± 2.3)** | **86.8% (+6.5 ± 2.4)** | adopted |

Head-to-head (`h2h.py`, mirrored pairs): `sharp` + V100k scores **55.2% ± 2.9%** against `sharp` under random
rules (400 pairs) and **54.9% ± 4.4%** in [Gen 3] OU (200 pairs), so the gain is general strength, not
exploitation of Greedy. Two identical bots score exactly 50.0% ± 0.0% in this tool, which confirms that the
engine and the search are deterministic given the seeds. V adds about 10-15% to the time per decision
(~0.33 s for `sharp` + V100k on one core).

QBench regret on 3,000 fixed positions (`qbench.py`; lower is better; oracle values as above):

| Procedure | Regret | Procedure | Regret |
|---|---|---|---|
| Greedy | 0.1574 | `sharp_d3` | 0.1194 |
| `fast` | 0.1392 | `sharp` + V100k | 0.1081 |
| `sharp_d1` | 0.1350 | `sharp+priv` (sees hidden sets) | 0.1095 |
| `sharp` | 0.1231 | `sharp` + opponent filter (32 particles) | 0.1247 |

What the measurements showed:

* **Data and depth decided whether V helped.** V trained on 18k games with afterstates at depths 1-2 gave no
  game gain; V100k (5x the data, afterstates at depths 2-3 matching `sharp`'s leaves) gave +3.3 / +6.5 points.
  The runs do not separate the two causes.
* **QBench overstates gains from the leaf scorer about 3x.** Its oracle, like V's training labels, assumes
  Greedy plays after the move, while in a game the search keeps playing. The step-6 kill switch
  (`continuation_check.py`, `scripts/cc_rank_shift.py`) measured this: when our side continues with the fast
  search instead of Greedy, the noise-corrected correlation of how actions compare drops to 0.83 [0.75, 0.89]
  (Greedy noise floor 1.04; paired difference -0.21 [-0.30, -0.14]). About a third of the variation in action
  values depends on who plays after the move. For search settings with a fixed leaf, QBench and games agree.
* **Hidden information is the largest remaining gap** (`sharp+priv` beats `sharp` by 0.0135 regret). The
  opponent filter (`particles.py`, which weights guesses by how well they explain the opponent's past
  choices) barely moves it: hidden-move recall rises from 83.0% to 84.0% (random rules) and 44.4% to 47.1%
  (OU), and QBench shows no gain (+0.0016 ± 0.0051). Greedy picks the same move under most guessed sets, so
  its choices carry little information. Shelved.
* **Extra depth helps little** (`sharp_d3` - `sharp`: -0.0037 ± 0.0050), and `min_gap` between 0 and 0.03
  makes no measurable difference.
* **Copying a battle costs more than a Greedy evaluation** (2.7 ms vs 1.5 ms; `profile_leaf.py`), about a
  quarter of `sharp`'s time per decision: the cheapest speedup still available.

### Measuring changes

* Games decide every change to the leaf scorer; QBench is for search settings with a fixed leaf.
* Compare bots on the same seed blocks with `paired.py` (blocks can be merged:
  `paired a_b1.json,a_b2.json b_b1.json,b_b2.json`), and with a mirrored head-to-head (`h2h.py`).
* Seed spans never overlap: training data 20,000,000+, QBench 30,000,000+, evaluation blocks 7,600,000 and
  7,600,400, additional evaluations 7,690,000+, earlier evaluations 500,000-7,599,999; Phase D's games will
  use 40,000,000+.

### Reproduce

```
# data: 100k games with oracle labels (see -h for collection options), then rows and afterstates
python -m battle_bot.collect_rl --summary data/rl/v1
python -m battle_bot.rl_dataset --records data/rl/v1 --out data/rl/v1_enc --workers 10
python -m battle_bot.afterstates --records data/rl/v1 --out data/rl/v1_aft23 --depths 2,3 --workers 10

# V (GPU, ~70 min with the data curve)
python -m battle_bot.train_vq --data data/rl/v1_enc --afterstates data/rl/v1_aft23 --select as_regret --label-batch 32 --lr 3e-4 --dropout 0.3 --weight-decay 0.01 --id-dropout 0.3 --w-z 0.3 --mech nobench --curve 0.25,0.5,1 --out checkpoints/vq100k.pt --json runs/vq_sweep/v100k.json

# games against Greedy, paired with the baseline on the same seeds (repeat with --seed 7600400 for block 2;
# leave out --random-rules-share for [Gen 3] OU)
python -m battle_bot.search_eval --search-preset sharp --vq checkpoints/vq100k.pt --random-rules-share 1.0 --games 800 --workers 10 --seed 7600000 --json runs/phaseC/rr_v100_b1.json
python -m battle_bot.paired runs/phaseC/rr_v100_b1.json,runs/phaseC/rr_v100_b2.json runs/phase0/rr_sharp.json,runs/phaseA/rr_sharp_b2.json --a-name sharp+V100k --b-name sharp

# mirrored head-to-head
python -m battle_bot.h2h --a "search:sharp:checkpoints/vq100k.pt" --b "search:sharp" --pairs 400 --random-rules-share 1.0 --workers 10 --seed 7691000 --json runs/phaseC/h2h_rr.json

# QBench and the kill switch
python -m battle_bot.qbench --bench data/qbench/v1 --workers 10 --json runs/phaseB/qb_v100k.json --procedures greedy sharp "sharp:checkpoints/vq100k.pt" --compare "sharp:checkpoints/vq100k.pt=sharp"
python -m battle_bot.continuation_check --bench data/qbench/v1 --shards 15 --rollouts 8 --policy greedy --workers 8 --json runs/phaseB/cc_greedy.json
python -m battle_bot.continuation_check --bench data/qbench/v1 --shards 15 --rollouts 8 --policy fast --workers 8 --json runs/phaseB/cc_fast.json
python scripts/cc_rank_shift.py runs/phaseB/cc_greedy.json runs/phaseB/cc_fast.json
```

### Plan

* **Phase D: the RL loop.** The bot plays games with its own search, and V learns from whether those games
  were won (outcome targets on its own positions), mostly against Greedy plus a share against the old
  `sharp`. The improved V then plays the next round. Each round is adopted only if it beats the current bot
  over 1,600 paired random-rules and 1,600 paired OU games against Greedy, and head-to-head. The kill switch
  above is the reason: the current V learned values for a Greedy continuation, and labelling with search
  continuations directly costs ~31x more (137 s vs 4.4 s per position), so outcomes of real games are the
  affordable target.
* **Phase E: the product.** A preset for the adopted bot, the team selector, lobby integration (the Search Bot
  already uses V100k), and documentation.
* **Later:** hidden information from observed damage rolls (narrowing stats and items) and usage-based OU set
  priors; a faster battle copy; confirming that `sharp_deep` + V beats `sharp` + V before the lobby
  advertises the deep bot as stronger.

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

Each generation's pool comes from that generation's OU usage (gen1ou / gen2ou / gen3ou)
at the 1760 rating cutoff, with the same scheme (`pools.json` records the exact parameters):

* **Species:** most-used species until cumulative usage ≥ 99.5% of team slots
  (gen 1: 27, gen 2: 56, gen 3: 73).
* **Moves:** usage-weighted over pool species until ≥ 99.5% of move slots, plus any move
  with ≥ 10% share on some pool species, plus `struggle` and the base `hiddenpower`
  (gen 1: 47, gen 2: 102, gen 3: 113; each ≥ 99.7% of high-ladder move slots). Each Hidden
  Power type is a separate move id (Showdown convention).
* **Items:** ≥ 99.9% of item slots plus any item ≥ 2% on some pool species
  (gen 2: 6, gen 3: 16; none in gen 1).
* **Abilities:** every ability a pool species can have (gen 3: 44; none before gen 3).
  `sandveil` is included for completeness but flagged `bannedInOU`.

Pool species files carry their complete learnsets for that generation, so legality checks
for the pool need nothing else. Full-dex tables can be regenerated with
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
| `tier`, `bannedInOU` | Smogon tier in that generation; `true` if Uber |
| `canSketch` | Smeargle: any move is legal |
| `learnset` | `{move: {species_in_evo_chain: [source codes]}}` — that generation's sources only (`3L` level, `3M` TM/HM, `3T` tutor, `3E` egg, `3S` event; `1`/`2` prefixes for gens 1-2); moves inherited from pre-evolutions are included |
| `learnsetPool` | intersection of the learnset with the move pool (Hidden Power expanded to pool types) |
| `usage` | usage share, weighted count, per-set shares of moves / abilities / items, top 10 spreads (nature + EVs), top 15 teammates |

### `move/<id>.json`

| Field | Meaning |
|---|---|
| `category` | **gen 3 category, derived from type**: Normal/Fighting/Flying/Poison/Ground/Rock/Bug/Ghost/Steel are Physical, everything else Special. `categoryModern` keeps the gen 4+ value |
| `basePower`, `accuracy`, `pp`, `priority`, `target`, `flags` | gen 3 values from Showdown's gen 3 mod (`accuracy: true` = never misses) |
| `secondary`, `secondaries`, `boosts`, `status`, `volatileStatus`, `self`, `drain`, `recoil`, `multihit`, `critRatio`, `heal`, `weather`, `sideCondition`, `selfSwitch`, `forceSwitch`, `ohko`, `damage`, ... | Showdown declarative effect fields, present only when relevant |
| `condition` | data for the volatile / side condition the move creates, with its own `handlers` |
| `handlers` | Showdown event handlers implemented in code for this move (e.g. Counter: `damageCallback`, `onTry`). 42 of the 113 pool moves have any; the rest are fully declarative |
| `desc`, `shortDesc` | gen 3 wording where Showdown provides a gen-specific override (e.g. Crunch lowers Sp. Def in gen 3) |
| `bannedInOU`, `inPool`, `usage` | flags and usage share |

### `ability/<id>.json`, `item/<id>.json`

`name`, `num`, `gen`, `rating`/`flags`, Showdown declarative fields (`isBerry`,
`isChoice`, `boosts`, ...), `handlers` (after applying Showdown's gen 8→N mod
chain, so e.g. Choice Band shows the gen 3 `onModifyAtk` handler),
`desc`/`shortDesc`, `bannedInOU`, `inPool`, `species` (abilities) or `usage`.

### `typecharts/<chart>.json`

`damageTaken` codes: `0` neutral, `1` weak (×2), `2` resist (×½), `3` immune.
`gen2_5` includes gen 2-5 specifics (Steel resists Ghost and Dark; no Fairy type); `gen1`
has 15 types with Psychic immune to Ghost, Bug/Poison mutually super effective and Ice
neutral against Fire. Both carry status/weather immunities (`psn`, `tox`, `sandstorm`, ...).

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

## Change log (Showdown parity and interface work)

Audit findings (26 mechanics groups + Imprison interface item): all were already fixed in the uploaded
repository, each with a regression test in `tests/test_showdown_parity.py`; re-verified here.

New engine-vs-Showdown harness: `tests/showdown_differential/` (pinned Showdown `3661ce4`; gen3ou, gen2ou,
gen1ou). Final result: 10,000 / 10,000 [Gen 3] OU, 1,500 / 1,500 [Gen 2] OU and 2,000 / 2,000 [Gen 1] OU
generated battles match Showdown at every decision.

Gen 3 fixes found by the harness (tests in `tests/test_showdown_parity_followup.py`):
- Pursuit never intercepts Baton Pass (README previously claimed it did).
- Exact speed ties and simultaneous switch-ins use Showdown's speedSort shuffle.
- Roar / Whirlwind pick the replacement in Showdown's slot order.
- Double replacements resolve one Pokemon at a time; a faster newcomer's Spikes KO cancels the slower
  one's entry effects (gen 3), and nothing happens after the battle has ended.
- Encore lasts 3-6 turns (the extra turn is a gen 5+ rule).
- Flash Fire is a damage modifier chained with the screens, not an attacking-stat boost.
- Toxic's counter resets on entry (skipped when the entry is cancelled).
- A Choice item stolen with Thief locks the user (gen 3-4 AfterMove lock).

Gen 1 / gen 2 rules (new rule fields set by the gen 1 / gen 2 presets, all copied from Showdown's mods):
`damage_formula`, `accuracy_rule` (replaces `miss_1_256`), `same_type_status` (replaces
`same_type_status_immunity`, now also only par/brn/frz), `no_flinch_sleeping_frozen`, `phazing_last_only`;
plus: +63 maxed stat experience, 61 max PP for 40-PP moves, gen 1 crit chance (was half), gen 1 Recover /
Soft-Boiled (always failed), gen 1 Substitute, gen 1 Wrap user may switch, gen 1 sleep cancels recharge,
gen 1 recovery glitch, gen 2 Rest while asleep, gen 2 Pursuit with a sleeping user, gen 2 Present, gen 2
Belly Drum, gen 2 stat items, gen 2 Toxic -> poison on entry, gen 1-2 confusion damage, Roar entry order in
gen 1-2, partial traps ending for good when their user leaves.

Rules list: options with no Showdown counterpart are kept as opt-in extras and reported by
`Rules.extras()` / `schema()["extraRules"]` (bag items, Switch Priority Clause off, turn limit != 1000,
reveal settings Showdown cannot express). Egg-move / event combinations remain unchecked on purpose
(they never affect a battle). Old saved rules with the replaced fields are translated automatically.

Gen 1 / gen 2 full-parity pass (tests in `tests/test_showdown_parity_gen12.py`):
- New rule fields: `substitute_rule` (gen3 / gen2 / gen1), `protect_rule` (gen3 / gen2), `counter_rule`
  (gen2_3 / gen1), and `faint_handling = "gen1"`.
- Gen 1-2 Toxic counter kept in Showdown's residualdmg volatile (retained through Rest / Heal Bell, passed by
  Baton Pass, powering later poison / burn); gen 1 Leech Seed advances it and heals the full amount.
- Gen 2: type items x1.1 at ModifyDamage; Substitute blocks only some status moves, Swagger's boost passes,
  drain moves miss, recoil 1, stalling moves fail; Protect 127/255 chain; Swagger misses at +6 / 999;
  Miracle Berry cures confusion at once; Nightmare ends on waking; Rain Dance / Sunny Day restart their
  weather; Pursuit ends a faster switcher's Destiny Bond; Perish Song faints resolve before later residuals.
- Gen 3: a weather ability makes a same-kind move weather permanent.
- Gen 1: stored modified stats with the paralysis / burn glitch; Wrap model (2-turn trap that outlasts the
  trapper, locked repeat damage, 0 to Ghosts, miss / paralysis / confusion end the lock); faint skips the rest
  of the turn; Counter from the battle's last damage; Explosion spares a Substitute breaker; recharge order
  (freeze / sleep / trap / flinch first), flinch and Wrap cancel a recharge, sleep moves always hit and
  override the status of a recharging Pokemon, no recharge after breaking a Substitute; asleep / frozen
  Pokemon queue the side's last selected move (priority, use on waking / thawing, 'cannotmove' after a trap).

Interface fixes:
- Dictionary (Pokemon tab): the list and detail panes now fill the dialog and scroll independently (the list
  was capped at 70% of the window, leaving an empty band and a second scrollbar); the list keeps its scroll
  position when you pick an entry.
- Battle log: overlapping refreshes could append the same lines twice (e.g. "sent out ..." after Team Preview).
- Opponent analysis: the move list is labelled as the moveset it probably carries (not its next move), moves
  your active Pokemon is immune to are marked "no effect on you", and an exact Speed match reads "speed tie".

Heuristics and interface (follow-up):
- The bots' damage estimate (`heuristics/score.py`) follows the rules' damage formula: Showdown's gen 1 / gen 2
  getDamage and stat arithmetic under the gen 1 / gen 2 calculation rules (it matches the engine's non-random
  damage exactly when the stats are known), and accuracy is rolled out of 256 under the gen 1 / gen 2 accuracy rules.
- New "Models" page (top bar, lobby and team builder): what each helper does and how to read it.
- Team builder: "Random team" button (whole legal team for the room's rules, team size included); "Opponent bot"
  picker for bot rooms (Random / Max Damage / Greedy / Trained-soon, changeable until Ready; API
  `POST /api/room/<code>/bot`); the team-selector box is labelled "Fill my team".
- Random / common sets never exceed the 510 EV cap (gen 1-2 usage spreads are replaced by a legal spread under
  the IV/EV formula, as the server already did); the stat preview uses +63 for maxed stat experience.
- Human predictor panel shows the temperature and blunder rate it used.

Team builder / battle screen (follow-up 2):
- Saved teams are compacted when loaded (no empty slot before a filled one) and the builder shows only the rules'
  team size (a filled slot beyond it stays visible so it can be removed).
- Opponent analyzer: moves known from an open team sheet are labelled "public", moves actually used "seen"
  (observations carry a new `usedMoves` list); visibility badges for abilities / items only appear when those
  mechanics exist.
- Opponent analyzer, human predictor and verifier start switched off in every new battle room.

Tuned constants (from the joint `tune_heuristics.py` run on the parity-fixed engine; results under "Helpers you can switch on"):
predictor `T_AT_1000` 6.6 -> 7.92 and `P_BLUNDER_1000` 0.384 -> 0.4608; Greedy `W_TAKEN` 134.4 -> 161.3 and
`W_SWITCH` 18.0 -> 14.4; metagame `W_ITEMS_OFF` 0.30 -> 0.36. Verifier, analyzer and selector constants unchanged.

Team builder (follow-up 3):
- The top bar's selector is now the opponent bot (Random / Max Damage / Greedy / Trained-soon) for bot rooms; the
  separate opponent row is gone. Your own team is filled with "Random team" or "Suggested team" (heuristic).
- Teams carried over from other rules are brought within the EV caps when the builder opens (a gen 1-2 spread
  of 252 everywhere becomes a legal 252/252/4 spread under the IV/EV formula); EV entry is capped at 255 per stat
  and at 510 in total.
- The opponent analyzer's "likely spread" and the bots' stat estimates use a legal spread when the pool's usage
  spread exceeds the 510 cap.
- Dictionary / Rule book / Models buttons appear only in the top-right header (removed the duplicates in the lobby
  and team builder rows); recoil is logged once ("lost N HP from recoil").

Battle fixes (Hidden Power and happiness):
- Hidden Power takes its type and power from the IVs (DVs under the gen 1-2 stat formula), as Showdown's
  `getHiddenPower` does, for the plain move and the typed variants; its category follows the type (gen 1-3).
  `engine/hidden_power.py` holds the formula and Showdown's standard IV / DV tables.
- Sets are normalised the way Showdown's validator does before a battle (on a copy, the caller's set is left
  unchanged): IVs clamped to 0-31, EVs to 0-255, happiness to 0-255 (missing or invalid = 255), and a typed
  Hidden Power with all-31 IVs gets that type's standard IVs (Timid HP Fire Jolteon: 30 Speed IV, 393 Speed). A
  typed Hidden Power whose custom IVs give another type fails validation. The team builder's stat preview uses
  the same IVs, and your own observation shows Hidden Power's real type and power.
- battle_bot: an action layout without bag-item slots now masks bag items out (instead of raising) when a
  game's rules allow them, and such actions are played but not recorded.

battle_bot completion:
- Every battle_bot step is implemented and tested; the lobby's "Trained Bot" plays `checkpoints/ppo/latest.pt`
  (or `$RARECANDY_CHECKPOINT`) when PyTorch is installed and the file exists.
- Observation encoding (features.py) reworked after the first cloning runs agreed with Greedy only ~30% of the
  time: the active Pokemon on both sides comes first (move slots line up with the policy outputs), moves carry their
  effects (status, boosts, healing, hazards, switching, secondaries) and special-move identity, every Pokemon has
  base stats / ability / item, and type matchups against the opposing active Pokemon are given directly. Same games:
  held-out agreement 28% -> 47%. obs_dim 1837 -> 4263, so teacher data has to be collected again.
- train_ppo exposes --lr, --ppo-epochs, --minibatch-size, --entropy-coef and --clip-eps.

PPO stability fix (first real run degraded the clone to 4% vs Greedy):
- Cause: the cloned net's value head was never trained, so advantages were noise, and the PPO defaults
  (lr 3e-4, entropy 0.01) moved the policy ~0.25 nats per pass, pushing it towards random play.
- Behaviour cloning now also fits the value head on each decision's discounted game outcome (`--value-weight`,
  default 0.5); shards carry the target as `return_`.
- PPO: lr 3e-5, entropy 0.001, a 3-update value-only warm-up, and early stopping of an update's passes when the
  approximate KL exceeds 1.5 x 0.02. On the sandbox clone the policy now moves ~0.005 nats per update with stable
  entropy instead of drifting.

Self-play speed and options:
- Parallel game collection (`--workers`, default CPU cores - 1): each update sends the current weights to worker
  processes that play the games; single-process collection is also ~2x faster (features built once per decision and
  reused for recording, rules vector cached, sampling without torch.distributions overhead).
- Value warm-up now updates only the value head (the shared layers no longer move the policy during warm-up).
- `--heuristic-bots` chooses the heuristic opponents; `--faint-reward` adds optional knockout shaping.
- Behaviour cloning prints the validation value loss next to the validation accuracy.

Self-play monitoring and anchoring:
- `train_ppo` evaluates the net against Greedy and Max Damage at the start and every `--eval-every` updates (fixed
  games, most likely action, run on the game workers) and logs every update to `train_log.csv`.
- `--anchor-kl` (default 0.05) adds a KL penalty towards the starting (cloned) policy: a first unanchored self-play
  run fell from ~30% / ~57% to ~22% / ~40% against Greedy / Max Damage after 100 updates.

Training-pipeline repair (the PPO runs after the first fixes still did not improve on the clone):
- Diagnosis (see battle_bot/README.md): the clone agreed with Greedy on 64.7% of decisions because the observation had
  no damage / KO / speed numbers; the default opponent mix had ~8 Greedy games per update; 64-128 game batches and
  100-game evaluations were too noisy to learn from or to measure with.
- `heuristics/score.py`: new public `tactical_view` (the mechanics numbers Greedy's scores are built from); Greedy's
  own behaviour is unchanged.
- `features.py`: a 67-number mechanics block is appended to the observation (obs_dim 4263 -> 4330), so old teacher
  data and checkpoints must be deleted and regenerated.
- `ppo.py` / `train_ppo.py`: 256 games per update in side-swapped pairs, defaults of 10% self-play / 70% heuristic
  bots / 20% past checkpoints, optional potential-based HP shaping (`--hp-reward`), advantages standardised over the
  whole batch, k3 KL estimate for early stopping, anchor 0.02, 5-update value warm-up, 200-game evaluations with
  confidence intervals every 10 updates, `best.pt` saved on the best evaluation, probability and pairing checks.
- `clone.py`: cosine learning-rate decay during behaviour cloning. `collect_bc --maxdamage-share` is used by default
  in `command.md`.
- Removed: the old checkpoints and teacher data (incompatible), `__pycache__` folders, and the PPOConfig-has-no-device
  compatibility branch in `train_ppo`.

Search-based RL (first search, still the basis of the current bot):
- PPO against Greedy stayed flat in three configurations (cautious, aggressive, longer); against Max Damage it gained
  ~4 points. Diagnosis: too little signal per game for a strong opponent.
- New `battle_bot/search.py` (no PyTorch): rollout search on copies of the battle; Q-values from rollouts scored by
  the result or the HP potential, common random numbers across candidates. `search_eval.py`: search vs Greedy
  go / no-go test.
- Observation: Greedy's per-action scores added (obs_dim 4330 -> 4354), so data and checkpoints must be rebuilt.
- `Battle.clone` shares the read-only Dex / Rules (~4x faster copies, same continuation).
- PPO: curriculum opponents greedy_eps10 / 25 / 50 (Greedy with random moves).
- `battle_bot/__init__.py` loads its PyTorch parts lazily, so the search tools run without PyTorch.
- Fair search: the first search copied the real battle (knew the opponent's hidden team and next move). New
  `battle_bot/determinize.py` re-draws the opponent's unseen information before each rollout, including the stat
  spread and exact HP of seen Pokemon; the search leaves the default move only for a clearly better one
  (`min_gap`). `--privileged` keeps the old behaviour for comparison. Speedups: early-stopped rollouts, clear-cut
  skips, turn cap.
- Learned judge: the search could score rollout ends with a value model trained from game results
  (`battle_bot/value.py`, `train_value.py`: Monte Carlo evaluation + policy iteration on the search's own games).
  No learned judge beat the HP rule; it is superseded by the value network V (`vq_net.py`, see "Battle bot").
- Removed (October 2026): the search-distillation pipeline built on these pieces (`collect_search.py`,
  `pipeline.py`, `judge_influence.py`, `label_noise.py`, `data_curve.py`, their scripts and tests), which
  distilled search labels into the network, ran the network inside the search, and swept learned judges. No
  variant beat the cloned network against Greedy. The code remains in commit `a587d41`.

Search with a learned position value (Phases 0-C, October 2026; design and results under "Battle bot"):
- `search.py` rewritten: search specs (`config_from_spec`, `<preset>[+priv][@field=value,...][:checkpoint]`),
  presets `sharp_d1` / `sharp_d3` (depth counts the steps after the searched move, so `sharp` makes 3 engine
  steps), V evaluated in batches at rollout ends (`vq_path`), an opponent-filter hook, cost counters, and
  `play_out` separated from `rollout`.
- `determinize.py` split into `draw_hidden` / `apply_hidden` (`Guess`); `determinize` makes the same random draws
  as before, and the regression run reproduces the earlier results game for game.
- Data and training: `behavior.py`, `records.py`, `collect_rl.py` (100,000 games), `oracle.py`, `rl_dataset.py`,
  `afterstates.py`, `state_features.py`, `vq_net.py`, `train_vq.py` (`--mech full / nobench / none`, `--curve`,
  `--select as_regret`).
- Measurement: `qbench.py` (3,000 positions; hp / v procedures with explicit depth, search specs, cost columns,
  stored choices, `--from-json` comparisons), `continuation_check.py` + `scripts/cc_rank_shift.py` (kill switch),
  `profile_leaf.py`, `h2h.py` (mirrored head-to-head), `paired.py` (merged seed blocks), `search_eval.py`
  (`--vq`, `--pf`, `--opponent maxdamage / greedy_r1500 / eps25 / search:<spec>`), `costs.py`.
- Opponent filter `particles.py` (likelihood weighting of guesses by the opponent's Greedy choices): shelved after
  measurement.
- Engine: `Battle.action_log` records executed moves and switches. heuristics: `tactical_view(..., with_bench=False)`
  skips the bench switch-in numbers (`mech.py` `bench=` flag).
- Lobby: the Search Bot plays `sharp` + `checkpoints/vq100k.pt` by default, configured by search specs
  (`checkpoints/bot.json`: `spec`, `deep_spec`); it no longer uses the removed pipeline's network, refuses
  privileged specs, and counts searches that fell back to Greedy (`SearchBot.search_failures`, checked by the tests).
- Result: `sharp` + V100k beats `sharp` by +3.3 ± 2.3 points (random rules) and +6.5 ± 2.4 (OU) against Greedy over
  1,600 paired games each, and scores 55% head-to-head.
- Cleanup: superseded checkpoints, the depth 1-2 afterstates and smoke-test runs removed; earlier QBench and sweep
  results moved to `runs/archive/pre_phaseA`.