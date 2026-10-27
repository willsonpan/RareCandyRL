# pokemon_battle

Gen 3 (Ruby/Sapphire/Emerald) competitive Pokémon battle project: a rule-exact
simulator for training, RL battle agents, a team-completion model, an
opponent-inference model, and a game engine / interface for human play.

This directory contains the **data layer**, the **battle engine** (rules core /
simulator), a **local web interface** for playing, the **battle bot**
(`battle_bot/`, model slot A) and two trained **helper models**: the team selector
(slot B, which also picks the Trained Search Bot's team) and the opponent-set
analyzer (slot C). The bot that plays in the lobby is a rollout search whose positions
are scored by a learned value network. The policy network of the original plan
(behaviour cloning + PPO) and the later reinforcement-learning experiments are kept in
the code and documented under [Battle bot](#battle-bot). The other model slots (human
prediction, verification, metagame) still run their heuristic baselines.

| Slot | Job | State |
|---|---|---|
| A | Battle bot | Learned: rollout search scored by a trained position value (the original BC + PPO policy network never beat Greedy) |
| B | Team builder | Learned: team matchup network choosing whole teams (not yet completing a partly built team) |
| C | Opponent-set analyzer | Learned: item and unseen-move predictions (trained on simulated teams) |
| G | Human action predictor | Heuristic baseline (needs human replays) |
| J | Metagame predictor | Heuristic baseline |
| V | Claim verifier | Heuristic baseline (rule-based) |

## Quick start: play in the browser

```
pip install flask          # only required dependency of the web app; PyTorch (optional) enables the learned parts
python -m web.server       # prints a local URL and a LAN URL
```

Open the local URL. Modes:

* **Play vs Random Bot** — the bot brings a random usage-based team and picks random legal actions.
* **Play vs Max Damage Bot** — picks the move with the highest expected damage from public
  information; only switches when forced (`heuristics/`).
* **Play vs Greedy Bot** — max damage plus KO / status bonuses and switching out of bad type
  matchups.
* **Play vs Search Bot** — plans by simulation with nothing learned: tries Greedy's best moves a few turns
  ahead in many guesses of your hidden information and judges each outcome by remaining HP (`sharp`;
  70.4% / 80.3% against Greedy under random rules / [Gen 3] OU). It brings a random team.
* **Play vs Trained Search Bot** — the same search, with each outcome judged by a value network trained on
  100,000 games (`sharp` + `checkpoints/vq100k.pt`), bringing a team chosen by a second network trained on 200,000
  games (`checkpoints/team_v1.pt`). With random teams it wins 73.7% / 86.8% against Greedy (random rules / OU) and about 55% against the Search Bot; with the model's teams it wins 92.1% against Greedy, against 82.5% with random
  teams (half OU, half random rules), and 74.1% against the Search Bot as it appears in the lobby. Listed when PyTorch is installed and the value network exists; without the team model it
  brings a random team. Both search bots take their search spec from `checkpoints/bot.json` or `$RARECANDY_BOT`
  (keyed by bot id: `search`, `search_trained`).

The policy network of the original plan (behaviour cloning + PPO) is no longer in the lobby: it never beat Greedy,
and its code stays in `battle_bot/` (see [Battle bot](#battle-bot)).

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
in the browser. Removing a Pokémon (the × button or "- empty -") shifts the later ones up, so a
team never has a gap.

On the rules page, **Random rules** draws a uniformly random legal value for every implemented
field (then drops combinations that contradict each other) — the same sampler the evaluation
scripts use for their random-rules runs, so anything it offers is playable. It does **not**
start from an official preset and flip a few switches. In the team builder, **Validate** and **Ready** both
check the team against the room's own ruleset server-side and the result names it, e.g.
*"Team is valid for [Gen 1] Ubers (modified) (5 Pokemon)."*

### Helpers you can switch on

Each one is a slot the corresponding model plugs into, and each has an algorithmic
baseline that only reads public information and adapts to the selected rules. The
team selector's and the opponent analyzer's models are built; the other slots still run
their baselines.

* **Fill team** (team builder) — a selection box whose options are also buttons: clicking
  *Random*, *Heuristic* or *Model* builds the team with that selector right away.
  *Random* samples species and sets from usage stats; *Heuristic* is a greedy builder that
  weighs type coverage, shared weaknesses, roles and usage inside the legal pool
  (`heuristics/select.py`); *Model* is the learned team model (`battle_bot/team_select.py`, see
  [Team selection](#team-selection-the-model-selector)), available when PyTorch and
  `checkpoints/team_v1.pt` (or `$RARECANDY_TEAM`) exist. With Greedy piloting both sides, Model
  teams won 78.9% against random teams and Heuristic teams 67.8%.
* **Predicted metagame** (team builder) — species usage under the selected rules
  (`heuristics/meta.py`). Starts from Smogon usage of the pool in force and reweights by
  bans, sleep/OHKO clauses, held items off, and type-chart drops. The learned
  counterfactual-ladder model (J) will occupy this slot later.
* **Opponent analysis** (battle screen) — a dropdown: *Off*, *Heuristic analyzer* or *Model
  analyzer*. The heuristic one predicts the opponent's moves, ability, item and
  spread from the usage statistics of the pool in force and narrows them with everything the
  battle has revealed, then reports their hardest hit on you, the speed comparison, which of
  your Pokémon matches up best, and who is probably still on their bench
  (`heuristics/analysis.py`). The Model analyzer (`battle_bot/infer_analyzer.py`) replaces the
  usage-based item and unseen-move candidates with a neural network's predictions (on fresh
  simulated games it names the hidden item 85.9% of the time vs 77.1% for the heuristic
  analyzer, and finds 62.7% of hidden moves vs 59.6%); everything else is as the heuristic one.
  It is listed when PyTorch is installed and `checkpoints/infer_v1.pt` (or `$RARECANDY_INFER`)
  exists, and falls back to the heuristic beliefs with a note if it cannot read the rules. Both
  run server-side on `observe(battle, side)`, so they physically cannot read a hidden set.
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
python scripts/eval_selectors.py -n 300              # heuristic vs random teams (--a model for the team model)
python scripts/eval_analysis.py  -n 120              # move recall with nothing seen
python scripts/eval_analyzers.py --games 300         # heuristic vs Model analyzer on the same positions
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
    bots.py                RandomBot, SearchBot (search, nothing learned, random team), TrainedSearchBot (search with
                           the trained value network, team from the team model); registers the heuristic bots
    models.py              registries for the model slots: team selectors, opponent
                           analyzers, human predictors, verifiers, metagames
    static/                index.html, app.js (vanilla JS, no build step), style.css
  heuristics/
    score.py               observation-only scoring (expected damage, matchup, per-action scores)
    bots.py                MaxDamageBot / GreedyBot on the bot protocol
    select.py              team selection: the heuristic builder, and the Model selector around
                           battle_bot/team_select.py
    analysis.py            opponent set inference: the heuristic analyzer, and the Model analyzer around
                           battle_bot/infer_analyzer.py
    verify.py              process-verifier baseline: true / false / unknown on public claims
    verify_calc.py         public-position engine calculations with hidden-stat bounds
    predict.py             rating-conditioned action predictor (greedy scores + temperature)
    meta.py                counterfactual usage: Smogon prior reweighted by the rules
  scripts/eval_bots.py     bot vs bot win rates under any ruleset
  scripts/eval_selectors.py  team builder A vs B with the same battle policy on both sides
  scripts/eval_analysis.py   analyzer beliefs graded against the opponent's real sets
  scripts/eval_analyzers.py  heuristic vs Model analyzer at the same positions, graded against the true sets
  scripts/eval_verify.py     verifier claims graded against engine labels
  scripts/verify_labels.py   independent seeded engine rollouts for damage/KO labels
  scripts/eval_predict.py    1800-rated predictor vs greedy; 1000-rated entropy check
  scripts/eval_meta.py       predicted-usage teams vs random teams
  scripts/tune_heuristics.py joint / coordinate-descent tuner for all six heuristics
  scripts/cc_rank_shift.py   kill switch analysis: does the continuation policy change how actions compare
  scripts/onp_calibration.py ranking-only (cross-fitted recalibrated) log loss of V on on-policy games, with
                             paired intervals: the filter before any gate
  command.md               every command: tests, UI, Showdown check, heuristic tuning, RL training steps
  battle_bot/              learned battle bot (model slot A) and the learned helpers (B, C). Original plan, kept for
                           comparison: features (with a damage / KO / speed mechanics block), model, rollout,
                           data / collect_bc, clone, ppo, pool, agent, eval / compare; rationale in
                           battle_bot/README.md, commands in command.md.
                           Current bot: rollout search with a learned position value (see "Battle bot")
    features.py            observation / rules / legal actions -> tensors; ActionIndexer
    mech.py                mechanics-block numbers from heuristics' tactical_view (bench switch-ins optional)
    model.py               BattleNet: rule + battle encoders, policy / value / belief heads
    rollout.py             play games with any policies, record Transitions
    clone.py, train_bc.py  behaviour cloning from GreedyBot
    pool.py                opponent pool (past checkpoints + heuristic bots)
    ppo.py, train_ppo.py   self-play PPO
    agent.py               LearnedBot (bot protocol)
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
    gate.py                adoption gate: paired games against the current network + head-to-head
    behavior.py            behaviour policies (Greedy variants, Max Damage, random, any search spec)
    records.py             replayable game records (with the player's seat and search results in on-policy games)
    collect_rl.py          game collection: behaviour mix with oracle labels, or on-policy games of one player
    oracle.py              per-action values: the action, then Greedy for both sides to the end
    rl_dataset.py          encode game records into training rows (one side, both, or the on-policy player)
    afterstates.py         ranking problems: positions a few steps after each candidate action, oracle-labelled
    search_afterstates.py  ranking problems labelled with the bot's own search values (Phase D change 1)
    state_features.py      position encoder for the value network (mechanics block: full / nobench / none)
    vq_net.py, train_vq.py position value V and action values Q; training, data curve, ablations, fine-tuning
                           with on-policy targets (result, TD, lambda-return) and search afterstates
    qbench.py              fixed-position benchmark: regret, cost and stored choices of any decision procedure
    continuation_check.py  kill switch: action values with our side continuing by the search vs Greedy
    profile_leaf.py        time per cost unit (Greedy evaluation, engine step, copy, guess, encoding)
    infer_data.py          opponent-set inference examples: public features and true-set labels from records
    infer_net.py           opponent-set inference network (moves, item, ability, nature, EV heads)
    train_infer.py         trains it and compares it with usage frequencies on held-out games
    infer_analyzer.py      the Model analyzer: model inputs from an observation, per-Pokemon beliefs
    team_data.py           team-matchup games: two random teams under the same rules, Greedy on both sides
    team_net.py            team matchup network: P(team A beats team B | rules), antisymmetric by construction
    train_team.py          trains it (binary cross-entropy on results) and reports held-out skill
    team_select.py         the Model selector: score legal candidate teams, refine by swaps, choose the lead
    team_eval.py           team sources compared in games (model / heuristic / random; any pilot policies)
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
    rl/                    generated: v1 (100,000 labelled games), v1_enc (encoded rows), v1_aft23 (afterstate
                           problems), onp_r1 / onp_r1_enc (20,150 on-policy games), ou_inf (50,000 OU games for
                           inference)
    qbench/                generated: the 3,000-position benchmark with oracle labels (v1)
    inf/                   generated: inference examples (v1: random rules, ou)
    team/                  generated: team-matchup games (v1: 200,000)
  checkpoints/             vq100k.pt (the Trained Search Bot's value network), team_v1.pt (Model selector and the
                           Trained Search Bot's team), infer_v1.pt (Model analyzer), bot.json (optional search-bot
                           config), archive/ (evidence checkpoints)
  runs/                    experiment results (phase0, phaseA-D, infer, team, speed; archive/ holds superseded sweeps)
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
* Deterministic under a seed; `battle.clone()` makes an independent copy of the whole state (for search). It
  shares the read-only Dex and Rules and copies the battle, its field, sides and Pokemon attribute by attribute
  (the same result as `copy.deepcopy`, kept as `_deep_clone()` for the tests; search runs about 1.5x faster).
* `battle.action_log` lists what each side actually executed, as `("move", turn, side, move_id)` and
  `("switch", turn, side, team_slot)` entries (Pursuit on a switching target included); the opponent filter
  reads it. `battle.speed_log` keeps the public turn-order evidence of each turn.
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
`tests/test_showdown_parity_regressions.py`: exact speed ties, Roar's replacement and simultaneous switch-ins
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

### At a glance

| Bot | vs Greedy, random rules | vs Greedy, [Gen 3] OU | Status |
|---|---|---|---|
| Policy network (behaviour cloning + PPO, the original plan) | 44-49% | — | Never beat Greedy; code kept |
| `sharp` search, HP rule, random team (lobby: Search Bot) | 70.4% | 80.3% | Kept |
| `sharp` search + V100k, random team | 73.7% | 86.8% | Adopted; about 55% head-to-head vs `sharp` |
| **`sharp` + V100k with the team model's team (lobby: Trained Search Bot)** | **92.1%** on a half-OU, half-random-rules mix (82.5% with random teams on the same seeds) | — | **Adopted** (+9.6 ± 3.5 points) |
| `sharp` + V fine-tuned on its own games (Phase D) | +0.9 ± 1.3 points vs V100k (pooled, not significant) | -0.9 ± 2.0 | Not adopted |
| Trained Search Bot vs Search Bot, both as in the lobby | 74.1% (half OU, half random rules) | — | +17.0 ± 4.8 points from the team model |

Paired games, 1,600 per rule set for the first rows (two blocks of 800 at seeds 7,600,000 and 7,600,400), 400 paired
seeds played from both seats for the team model. Larger fresh samples from the on-policy collections: `sharp` + V100k
with random teams scored 74.3% ± 0.7% against Greedy (15,035 games) and 53.5% ± 1.4% against `sharp` (5,115 games).

### The original plan, and why the bot changed

The original plan for model slot A was a policy network trained in two stages: clone Greedy's choices
(behaviour cloning), then improve the clone with self-play PPO against a pool of past checkpoints and
heuristic bots (`features.py`, `model.py`, `clone.py`, `train_bc.py`, `ppo.py`, `train_ppo.py`, `pool.py`,
`agent.py`). It is fully implemented and kept, and the change log records every repair (feature reworks that
raised agreement with Greedy from 28% to 64.7%, a value head, cautious PPO settings, KL anchoring, larger
batches). It never beat Greedy: the network reached 44-49% against Greedy, and PPO against Greedy stayed flat in
three configurations (it gained ~4 points against Max Damage). The reason is the signal: one noisy win or loss
per game, shared by about 25 decisions, is too little to learn to beat a strong opponent. A rollout search on
copies of the battle beat Greedy by about 20 points without any training, so the bot became a search, and
learning was applied where the search is weakest: judging where a line of play ends up.

A first attempt to combine the two, distilling the search's choices back into the network and running the
network inside the search (with a Monte Carlo "learned judge", `value.py`), never beat the cloned network; that
pipeline was removed and remains in commit `a587d41`.

### How the search decides

At each decision `battle_bot/search.py`:

1. guesses the opponent's hidden information: everything the searching side has not seen (unrevealed
   Pokémon, moves, abilities, items, stat spreads, exact HP) is re-drawn for each guessed world from the same
   usage-based generator that builds random teams (`determinize.py`), so the decision never depends on a
   hidden set;
2. takes Greedy's best few actions as candidates (6 in `sharp`);
3. plays each candidate a few steps ahead in every guessed world, with Greedy choosing for both sides
   afterwards and the same random numbers for every candidate;
4. scores where each line ends with the learned position value V (`vq_net.py`), or with the HP rule when
   no checkpoint is given;
5. keeps Greedy's move unless another candidate is clearly better (`min_gap`).

| Preset | Rollouts per candidate | Steps after the move | Candidates | Use |
|---|---|---|---|---|
| `fast` | 4 | 2 | 3 | data collection, tests |
| `sharp` | 8 | 2 | 6 | both lobby search bots and every reported result |
| `sharp_d1`, `sharp_d3` | 8 | 1, 3 | 6 | depth controls |
| `sharp_deep` | 16 | 2 | 6 | twice the rollouts: no measurable gain (+1.4 ± 3.0 points against Greedy; 51.5% ± 3.5% head-to-head with V) |
| `long` | 16 | 6 | 3 | a longer look-ahead |

Depth counts the steps **after** the searched move, so `sharp` makes 3 engine steps per rollout. Any search is
named by a spec, `<preset>[+priv][@field=value,...][:checkpoint]`: for example `sharp:checkpoints/vq100k.pt`,
`sharp_d1@min_gap=0.01:checkpoints/vq100k.pt`, or `sharp+priv`. The last one is a privileged search that sees
the real hidden sets; it is used only to measure the cost of hidden information, and the lobby refuses it.
`@reveal=seen_moves / seen_item / seen_stats / seen / bench` are diagnostics that keep one part of the truth.
The bots' guesses use the usage generator, not the Model analyzer (see below for why).

### The learned position value V

V is trained by supervised learning on rollout values.

1. **Games** (`collect_rl.py`): 100,000 games between a mix of behaviour policies (`behavior.py`: Greedy 25%,
   Greedy with randomised choices 30%, ε-Greedy 15%, fast search 15%, Max Damage 10%, random 5%), 22.6 steps
   per game, stored as replayable records (`records.py`). Two positions per game are labelled with **oracle
   action values** (`oracle.py`): each legal action followed by Greedy for both sides to the end. 200,000
   labelled positions, 157 core-hours, 0 replay mismatches.
2. **Rows** (`rl_dataset.py`): about 2.1 million training positions from 90,000 training games (10,000 held
   out), encoded by `state_features.py`. The mechanics block skips the bench switch-in numbers
   (`--mech nobench`): as accurate as the full block and about 40% cheaper to encode.
3. **Ranking problems** (`afterstates.py`): for each labelled position, the positions 2 and 3 steps after
   every candidate action (2 seeds), labelled with the oracle values; 400,000 problems. Ranking siblings is
   what the search asks of V, and this was the step that made V useful.
4. **Training** (`train_vq.py`): V fits game results, oracle values and the afterstate rankings; a Q head
   fits the oracle values (only V is used in play).

On held-out data V100k ranks afterstates better than the HP rule (regret 0.1576 vs 0.1719), predicts oracle
values much better (MSE 0.244 vs 0.434), and its Q head beats Greedy offline (Q regret 0.1927 vs 0.2021). The
data curve was still improving at 100k games, with diminishing returns. The same network trained on 18,000 games
with afterstates at depths 1-2 (V18k) improved QBench but not games (+0.4 ± 2.4).

QBench regret on 3,000 fixed positions (`qbench.py`; lower is better):

| Procedure | Regret | Procedure | Regret |
|---|---|---|---|
| Greedy | 0.1574 | `sharp_d3` | 0.1194 |
| `fast` | 0.1392 | `sharp` + V100k | 0.1081 |
| `sharp_d1` | 0.1350 | `sharp+priv` (sees hidden sets) | 0.1095 |
| `sharp` | 0.1231 | `sharp` + opponent filter (32 particles) | 0.1247 |

### What the measurements showed

* **QBench overstates gains from the leaf scorer about 3x.** Its oracle, like V's labels, assumes Greedy plays
  after the move, while in a game the search keeps playing. The kill switch (`continuation_check.py`,
  `scripts/cc_rank_shift.py`) measured it: with a search continuation the noise-corrected correlation of how
  actions compare is 0.83 [0.75, 0.89] (Greedy noise floor 1.04). For search settings with a fixed leaf (and for
  changes to the guessed worlds), QBench and games agree.
* **Hidden information is the largest gap** (`sharp+priv` with V100k: -0.0154 regret), and it splits into the
  seen Pokémon's moves (-0.0063), the unseen bench (-0.0071), stat spreads (-0.0016, not significant) and items
  (~0). In OU games with `sharp`, perfect information was worth +10.5 ± 4.3 points.
* **Neither part is learnable for generator teams.** The usage-based generator picks bench species and moves
  independently, so the current guesses already follow the true distribution for benchmark teams. The opponent
  filter (`particles.py`, weighting guesses by how well they explain the opponent's Greedy choices) moved
  hidden-move recall only 1-3 points and QBench not at all: shelved.
* **Extra depth or rollouts help little** (`sharp_d3` - `sharp`: -0.0037 ± 0.0050; `sharp_deep` above), and
  `min_gap` between 0 and 0.03 makes no measurable difference.
* **The team matters more than any search change:** the team model added +9.6 points for the Trained Search Bot,
  against +3.3 / +6.5 for V100k over the HP rule.

### Phase D: reinforcement learning on the bot's own games

The kill switch says V should learn values for the search's own continuation. Labelling positions with search
continuations costs ~31x more than Greedy labels, so Phase D learned from games the bot itself plays
(`collect_rl.py --player`, `rl_dataset.py --sides player`, `train_vq.py --init --onpolicy`), judged by a
ranking-only filter (`scripts/onp_calibration.py`: held-out log loss after a 2-parameter rescaling cross-fitted
on held-out games, so calibration cannot count) and by games (`gate.py`, then a confirmation on fresh seeds).

| Round | Signal | Offline ranking change vs V100k | Games | Verdict |
|---|---|---|---|---|
| 1: game results (Monte Carlo), 20,150 games | One result per game | -0.0109 [-0.0235, +0.0016] (mostly a level shift: V100k underrated its own chances by ~10 points) | +1.5 ± 1.9, -1.0 ± 2.1, 51.3% ± 2.6% head-to-head | Rejected |
| TD-4 / TD(λ = 0.8) | V four moves later in the same game | **-0.0102 [-0.0181, -0.0026]** | Gate: +2.0 ± 1.9, -0.9 ± 2.0, 50.8% ± 2.5% (passed barely); **fresh seeds -0.2 ± 1.8**, pooled +0.9 ± 1.3 | Not confirmed |
| Change 1: the search's own candidate values, 6,000 games | Sibling comparisons from real decisions | No gain over TD-4 (+0.0022 [-0.0032, +0.0078]) | — | Not gated |

The conclusion: RL on the bot's own games improves V offline (TD's gain is real), but at this scale not enough to
change play; a ranking gain about a tenth of V100k's is worth roughly half a point. The bottleneck is information
per game: results are noisy, and the search's own comparisons repeat what V already knows. The same reason
explains why PPO stalled, and why outcome learning works for the team (one decision per game, below). Phase D's
tooling stays (on-policy collection, TD targets, the filter, the gate).

### Opponent-set inference (the Model analyzer)

`infer_data.py` turns game records into examples (one opponent Pokémon, from what one side has seen: species,
used moves, revealed item / ability, HP, status, boosts, other seen Pokémon, turn, rules) with the true set as
labels. `infer_net.py` is an MLP with embeddings and five heads; the loss is binary cross-entropy on the moves
and cross-entropy on item, ability, nature and EV bins. Trained on 1.6 million examples from the 100,000
random-rules games and 50,000 cheap Greedy-family OU games (`train_infer.py`):

| Held-out games | Hidden moves found | Item | Nature | EV bins |
|---|---|---|---|---|
| Random rules: usage frequency / model | 66.2% / 68.0% | 70.0% / **85.0%** | 87.6% / 87.5% | 90.4% / 90.3% |
| OU: usage frequency / model | 55.7% / 57.4% | 74.3% / **84.4%** | 64.0% / 64.0% | 72.6% / 72.7% |

Graded on 300 fresh games against the heuristic analyzer's actual output (`scripts/eval_analyzers.py`), the Model
analyzer names the hidden item 85.9% of the time vs 77.1%, and finds 62.7% of hidden moves vs 59.6%.

Items are where the model learns (Item Clause makes teammates informative), but items are worth almost nothing to
the search, and the parts that matter (moves, bench) are drawn independently by the generator. So the model does
not go into the search; it powers the lobby's **Model analyzer** (`infer_analyzer.py`), where human teams are
far more structured than generator teams.

### Team selection (the Model selector)

Choosing a team is one decision per game with one result, which makes it a contextual bandit (context: the rules;
action: a team; reward: winning) and the cleanest fit for learning from outcomes. Random generator teams act as the
exploration policy, a supervised model learns the reward, and the selector acts greedily on it.

* **Data** (`team_data.py`): 200,000 games of two random usage-based teams under the same rules (half OU, half
  random rules), Greedy on both sides, so only the teams differ. 6.6 core-hours.
* **Model** (`team_net.py`, 0.18M parameters): each member set (species, moves, item, ability, nature, EVs, lead flag,
  rules) is embedded by a shared MLP; a team is the masked mean and max of its members mixed with the rules. The win
  logit is antisymmetric by construction: logit(A, B) = [s(A) - s(B)] + [g(A, B) - g(B, A)] + mean(A)ᵀ(K - Kᵀ)mean(B),
  so P(A beats B) + P(B beats A) = 1.
* **Training** (`train_team.py`): binary cross-entropy on the result (ties 0.5), AdamW, early stopping on 10% held-out
  games. Held-out log loss 0.6161 against a coin flip's 0.6931 (11.1% skill, 65.4% accuracy); a strength-only
  ablation (one number per team) reaches 0.6426, so matchups matter.
* **Selection** (`team_select.py`): 128 legal candidates from the generator are scored by mean predicted win
  probability against 48 random opponent teams; the best is refined over 10 rounds of 16 swaps, then the best lead is
  chosen. 0.6 s per team.

| Pilot, 400 paired seeds | Model's team | Heuristic team | Random team |
|---|---|---|---|
| Greedy, vs Greedy with a random team | **78.9%** | 67.8% | 50.9% |
| Trained Search Bot, vs Greedy with a random team | **92.1%** | — | 82.5% |

Model teams also beat heuristic teams directly 60.2% of the time (400 games, Greedy on both sides). The selected teams
vary (209 different teams in 270 gen 3 selections) around a core of ADV OU staples (Aerodactyl, Swampert, Jirachi,
Starmie, Suicune). Gen 1 is the weakest case (8% skill; -4.4 ± 9.9 points with search piloting, not significant).
The model optimises against random opponent teams under Greedy play; its value against human-built teams is not
measured yet.

### Measuring changes

* Games decide every change to the leaf scorer or the team; QBench is valid for search settings and for changes to
  the guessed worlds.
* Compare bots on the same seed blocks with `paired.py` (`paired a_b1.json,a_b2.json b_b1.json,b_b2.json`) and
  with a mirrored head-to-head (`h2h.py`; two identical bots score exactly 50.0% ± 0.0%, which also confirms the
  engine and search are deterministic). `team_eval.py` compares team sources on the same seeds with any pilots.
* `gate.py` adopts a candidate if one of random rules, OU or head-to-head is clearly better and none is clearly
  worse. With three chances, a borderline pass must be confirmed on fresh seeds (blocks 7,602,000 and 7,602,800)
  before adoption.
* Seed spans never overlap: training games 20,000,000+ (OU inference games 21,000,000+, team games 22,000,000+),
  QBench 30,000,000+, on-policy games 40,000,000+ (round 1), 40,100,000+ (change 1), 40,900,000+ (smoke);
  evaluation blocks 7,600,000 / 7,600,400 / 7,602,000 / 7,602,800; head-to-heads, profiles, team and analyzer
  evaluations 7,690,000-7,699,999 (team evaluations 7,698,000+, analyzer evaluation 7,699,000+, lobby
  head-to-head 7,699,500+); earlier evaluations 500,000-7,599,999.

### Reproduce

```
# V100k: data (see data/rl/v1/meta.json for the collection settings), rows, afterstates, training (GPU ~70 min)
python -m battle_bot.collect_rl --summary data/rl/v1
python -m battle_bot.rl_dataset --records data/rl/v1 --out data/rl/v1_enc --workers 10
python -m battle_bot.afterstates --records data/rl/v1 --out data/rl/v1_aft23 --depths 2,3 --workers 10
python -m battle_bot.train_vq --data data/rl/v1_enc --afterstates data/rl/v1_aft23 --select as_regret --label-batch 32 --lr 3e-4 --dropout 0.3 --weight-decay 0.01 --id-dropout 0.3 --w-z 0.3 --mech nobench --curve 0.25,0.5,1 --out checkpoints/vq100k.pt --json runs/3_value/data_100k/train_v100k.json

# games against Greedy, paired with the baseline (repeat with --seed 7600400; leave out --random-rules-share for OU)
python -m battle_bot.search_eval --search-preset sharp --vq checkpoints/vq100k.pt --random-rules-share 1.0 --games 800 --workers 10 --seed 7600000 --json runs/3_value/games/rr_v100_b1.json
python -m battle_bot.paired runs/3_value/games/rr_v100_b1.json,runs/3_value/games/rr_v100_b2.json runs/2_search/rr_sharp.json,runs/2_search/rr_sharp_b2.json --a-name sharp+V100k --b-name sharp
python -m battle_bot.h2h --a "search:sharp:checkpoints/vq100k.pt" --b "search:sharp" --pairs 400 --random-rules-share 1.0 --workers 10 --seed 7691000 --json runs/3_value/games/h2h_rr.json

# Phase D: on-policy games, TD fine-tuning, the filter, the gate
python -m battle_bot.collect_rl --player "search:sharp:checkpoints/vq100k.pt" --opponents "greedy=75,search:sharp=25" --games 20000 --workers 10 --out data/rl/onp_r1
python -m battle_bot.rl_dataset --records data/rl/onp_r1 --out data/rl/onp_r1_enc --sides player --workers 10
python -m battle_bot.train_vq --data data/rl/v1_enc --afterstates data/rl/v1_aft23 --init checkpoints/vq100k.pt --onpolicy data/rl/onp_r1_enc --onp-target td --td-n 4 --onp-batch 256 --label-batch 32 --w-z 0.3 --weight-decay 0.01 --lr 1e-4 --epochs 6 --patience 2 --select onp_recal --out checkpoints/vq_td_n4.pt
python scripts/onp_calibration.py --onpolicy data/rl/onp_r1_enc checkpoints/vq100k.pt checkpoints/vq_td_n4.pt
python -m battle_bot.gate --candidate checkpoints/vq_td_n4.pt --current checkpoints/vq100k.pt --out runs/4_rl/td_n4 --workers 10

# opponent-set inference and the analyzer comparison
python -m battle_bot.collect_rl --games 50000 --workers 10 --seed 21000000 --random-rules-share 0 --mix "greedy=40,greedy_r=40,eps=10,maxdamage=10" --labels-per-game 0 --out data/rl/ou_inf
python -m battle_bot.infer_data --records data/rl/v1 --out data/inf/v1 --workers 10
python -m battle_bot.infer_data --records data/rl/ou_inf --out data/inf/ou --workers 10
python -m battle_bot.train_infer --data data/inf/v1 data/inf/ou --out checkpoints/infer_v1.pt --json runs/5_inference/infer_v1.json
python scripts/eval_analyzers.py --games 300 --json runs/5_inference/analyzers.json

# team model: games, training, games with the selected teams, the two lobby bots as they appear in the lobby
python -m battle_bot.team_data --games 200000 --workers 10 --out data/team/v1
python -m battle_bot.train_team --data data/team/v1 --out checkpoints/team_v1.pt --json runs/team/train_v1.json
python -m battle_bot.team_eval --model checkpoints/team_v1.pt --arms model,heuristic,random --games 400 --workers 10 --json runs/team/eval_heur.json
python -m battle_bot.team_eval --model checkpoints/team_v1.pt --our-policy search:sharp:checkpoints/vq100k.pt --arms model,random --games 400 --workers 10 --json runs/team/eval_search.json
python -m battle_bot.team_eval --model checkpoints/team_v1.pt --our-policy search:sharp:checkpoints/vq100k.pt --opp-policy search:sharp --arms model,random --games 400 --workers 10 --seed 7699500 --json runs/team/lobby_h2h.json
```

### Gap to Kakuna (Metamon)

Metamon's pretrained Kakuna beats Greedy about 83% of the time. The current bot (the adaptive bot with the learned
opponent model, `checkpoints/opp_v2.pt`) beats Kakuna about 32% of mirrored games under fixed Gen 3 OU rules (k0) and
45.8% under the random-rules block. The bridge that runs Kakuna in our engine, and the full Kakuna results, are in
[`bridge/README.md`](bridge/README.md). Current targets, the frozen bot's spec and the next steps are in
the [Research history](#research-history) section below.

| Target | Best measured | Status |
|---|---|---|
| ≥ 40% vs Kakuna, fixed rules (k0) | about 32% (31.5-32.1) | not reached |
| ≥ 50% vs Kakuna, random rules (v1 block) | 45.8% | not reached |
| ≥ 75% vs Greedy | 81.8-85.4% | reached |
| ≥ 75% vs MaxDamage | 84.5-91.8% | reached |

Tested and not adopted: wider candidate sets (`candidates=10`), an ε-Greedy opponent model (`opp_eps=0.25`), and the
student-network opponent model (C1), which gains against Kakuna and MaxDamage but loses 25.5 points against Greedy.

### Phase 1 search levers (off by default)

`battle_bot/search.py` has five opt-in levers (L1 to L5); with all of them off the search is exactly the one described above
(tests: `tests/test_phase1_search.py`, and the golden tests `tests/test_rules_v1_golden.py`, `tests/test_battle_golden.py`).
They are set in the search spec, e.g. `sharp@rollout_switches=forced,own_top=2,reply_k=2,endgame=2`:

| Option | Lever | Effect |
|---|---|---|
| `own_top=K` (`own_model=PATH`) | L2 | the learned model's K most likely moves for our own side join Greedy's candidates (the adaptive bot uses its `model=` as `own_model`) |
| `reply_k=K` | L3 | a learned-model world plays the model's top K replies, weighted by probability, instead of one sampled reply |
| `endgame=N` (`endgame_cap=60`) | L4 | rollouts continue past `depth` while both sides have at most N Pokémon left |
| `min_gap=G` (default 0.03) | L5 | Greedy's move is kept unless another candidate beats it by at least G |
| `infer_path=PATH` | L1 | set inference (`infer_net.py`): the revealed opposing Pokémon's unknown moves and item are guessed in each world (fair search only) |

**Decision log (L7).** Set `RARECANDY_DECISION_LOG=DIR` (or `--decision-log DIR` on `scripts/kakuna_shards.py`) and the
adaptive bot appends one record per decision to `DIR/decisions.<pid>.rec` (encoded state, legal-move mask, chosen and
Greedy's move, search value, belief weights, game id and `(k, pair, swap)`); it never changes a decision.
`python scripts/l7_join.py --decisions DIR --results RESULTS.jsonl --out joined.npz` labels every decision with the
game's outcome, the training data for the value network of Phase 2. The Kakuna runs of Phase 1 are driven by
`scripts/phase1_kakuna.sh`. `RARECANDY_RULE_SET=v1|v2` (or `--rule-set`) selects the random-rules list: v1 (default) is the
original block, v2 also draws the later-generation rules R1-R8 (see [Research history](#research-history), section 4).
### Plan

* **Phase E: the product.** The team selector is done. Remaining: rewriting `battle_bot/README.md` and
  `command.md` (they still describe the removed distillation pipeline) and confirming the lobby bots against human
  play.
* **Team model follow-ups.** More games (held-out loss bottomed at 200,000), games piloted by the search bot, stronger
  opponents than random teams (a second bandit round with selected teams on both sides), a gen 1 check, and set
  completion (keep the user's chosen members, search over the rest).
* **Open options.** A search-imitation policy for our side inside rollouts (the continuation mismatch); a second
  speed step (Greedy's evaluation is now the largest search cost); opponent-set inference trained on human team
  data; the metagame slot (J) from the team model (usage among selected teams under each ruleset).

## Research history

This section is the project's record of every experiment: what was tried, what it showed, and whether it was kept.
It replaces the working plan `RESEARCH_PLAN.md`, which is temporary and will be deleted. Last updated Oct 25, 2026.

**How to read the numbers.** Scores are RareCandy (our bot) against Kakuna, Metamon's strongest public agent, on
mirrored pairs (the same two teams, with sides swapped). A game scores 1 for a win, 0.5 for a tie and 0 for a loss.
Differences are in points with a 95% interval, and "screen" and "confirm" follow the rules below. Result files are
`runs/bench/kakuna_vs_b_<name>_k<k>.jsonl`; compare two of them with `scripts/paired_compare.py`.

### Status (Oct 25, 2026)

| Target | Goal | Current (recomputed) | Status |
|---|---|---|---|
| T-C: Kakuna, fixed Gen 3 OU, mirrored | ≥ 40% | 29.8% (400 pairs, k0). Recorded earlier as 31.5–32.1% | not met, about 10 points short |
| T-D: Kakuna, random rules (v1 block), mirrored | ≥ 50% | 46.1% (400 pairs, kall) | not met, about 4 points short |
| T-A / T-B: Greedy and MaxDamage | ≥ 75% | 81.8–91.8% | met |

The frozen bot (kept) is `adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt`.
Its own-team variant (`RARECANDY_MODEL_TEAM=1`, team model `checkpoints/team_v1.pt`) scores 71.8%. On the v2 random-rules
block, pairs 0–199, it scores 44.0%.

**Bottom line.** No change has beaten the frozen bot against Kakuna by a significant margin. Every tested change to
search, the leaf scorer, rules, root aggregation or hidden information is within noise, and most are negative. The two
results that looked best did not hold up: the split leaf scorer (+7.1 ± 6.4 against whole V2 on pairs 200–399, but about
+1 across the fresh blocks) and the hidden-information ceiling (+3.0 ± 3.5 on 585 pairs). No planned confirmation is pending.

### Methodology (kept)

- **Pairs.** Compare variants on identical pairs and seeds. Noise is large: two identical 200-pair runs differed by
  6.5 points. A 200-pair run detects only effects of about 6 points or more, so baselines use 400 pairs.
- **Screen and confirm.** A screen uses pairs 0–199. An estimate of −3 or lower is dropped, and +3 or higher goes to a
  confirmation on pairs 200–399. Anything in between is dropped. A change is adopted only if its confirmation is
  positive and the pooled 400-pair interval is above zero. A change that costs more than 1.5× the thinking time needs a
  pooled estimate of +3 or more. A screen never adopts anything by itself, and the best of several screens is partly luck.
- **Pair blocks used.** 0–199 screens; 200–399 confirmations; 400–1399 V2 training data; 1400–2399 reserved for expert
  iteration round 2 (now closed); 2400–2799 and 2800–3199 fresh blocks for the split and hidden-information tests.
- **Seeds.** Kakuna runs use rules seed 7,770,000 and battle and house seed bases 7,800,000 and 7,850,000 (the defaults of
  `scripts/kakuna_shards.py`). The final-evaluation seeds (rules 9,100,000, battles 9,200,000, house 9,250,000) are
  reserved and unused.
- **Ports.** Each concurrent shard run needs its own `RC_PORT_BASE` (or `--port-base`). Ports used so far: 8100
  (default), 8200 to 8900 (one block per experiment), 9000 (forced-rule screen on PACE).
- **Machine.** About 3.5 GB per façade shard. `--shards auto` picks the count (3 on the Mac, 4 on an 8-core PACE node).
- **Divergence from earlier plans.** The code default for `v_at` is 0.8; an earlier plan said 0.6. The code is
  authoritative.

### 1. Original plan (steps 1–8)

| Step | Result | Decision |
|---|---|---|
| 1. Opponent modelling | An exact opponent model is worth +22.6 against MaxDamage (69.2% to 91.9%) | Kept (principle of the bot) |
| 2. Adaptive type-tracker bot | Recognises the opponent's type in about 2–5 moves; 92.6% vs MaxDamage | Kept (in the frozen bot) |
| 3. Opponent data | 230,863 decisions from heuristics, 200 styles and 6 Metamon agents | Kept (training data) |
| 4. Learned opponent model v2 | 52% top-move accuracy on Kakuna (Greedy's move matches 38%) | Kept (`opp_v2.pt`, in the frozen bot) |
| 5. Learned model in the bot | Kakuna, mirrored: fixed 23.8% to 32.1%, random 32.2% to 45.8% (recorded values) | Kept |
| 6. Opponent-aware value network V2 | Not better than V100k (section 5) | Not adopted; code kept |
| 7. Retune the search (width, depth, more worlds) | No gain against the stand-in | Dropped |
| 8. Final evaluation | Not run | Pending (Phase 4) |

### 2. Earlier rounds (before Oct 23)

Details are in the sections above and in `bridge/README.md`.

| Experiment | Result | Decision |
|---|---|---|
| Policy network (behaviour cloning and PPO) | 44–49% vs Greedy; PPO stalled in three configurations | Code kept, not used |
| Distilling search into the network; learned judge (`value.py`) | Never beat the cloned network | Removed (commit `a587d41`) |
| Opponent-model temperature (T ≈ 1.2) | Worse against Kakuna | Dropped |
| Opponent model v5 with agreement flags (C1 in the plan) | About 0 against Kakuna | Dropped |
| Student-network opponent model (`C1` in the README) | Gains against Kakuna and MaxDamage but loses 25.5 points to Greedy | Not adopted |
| B1 set inference against Kakuna's own teams | About −5 | Dropped (retested as L1) |
| C4a team chosen against a metagame sample | About −1 | Dropped |
| S1 `rollout_switches=forced` (cheaper rollouts) | About 0, and 33% faster | Kept (in the frozen bot) |
| Team model (own-team mode) | +15 to +18 against Kakuna's teams. Full system: fixed about 32.5%, random 51.9% (as-is teams 45.9%) | Kept (lobby Trained Search Bot) |
| Rule-blind repair of Kakuna's teams | Implemented; 0 fallbacks | Kept |
| Deeper search (`sharp_deep`, `sharp_d3`), more rollouts | No measurable gain | Presets kept; not default |
| Opponent filter (`particles.py`) | Hidden-move recall +1–3 points, QBench none | Shelved |
| Phase D: RL on the bot's own games | TD gain is real offline but too small to change play | Not adopted; tooling kept |
| Parallel façade shards (`kakuna_shards.py`) | 8–13 games per minute (was 3) | Kept (infrastructure) |

### 3. Phase 1 search levers (L1–L5, Oct 23–24)

Screens on Kakuna, fixed rules, pairs 0–199. The base is 30.8% on these pairs (29.8% over 400 pairs).

| Lever | Setting | Result (lever vs base) | Decision |
|---|---|---|---|
| L2: learned candidates for our side | `own_top=2` | −1.0 ± 5.2 | Dropped (no screen reached +3) |
| L3: weighted opponent replies | `reply_k=2` | +1.2 ± 5.4 | Dropped |
| L4: endgame deepening | `endgame=2` | −1.5 ± 5.1 | Dropped |
| L5: lower `min_gap` | `min_gap=0.01` | +0.1 ± 5.5 | Dropped |
| L1: set inference on mirrored teams | `infer_path=checkpoints/infer_v1.pt` | −2.2 ± 5.3 | Dropped |

The code stays in `battle_bot/search.py` as opt-in levers, off by default (see "Phase 1 search levers" above).

### 4. Rules: forced-rule tests and the v2 rule block

The v2 block adds later-generation rules R1–R8 as Gen 3 rules. All of them default to Gen 3 behaviour, and the v1 block
is unchanged. The rules stay in the code; the v2 random-rules block is the benchmark that uses them.

**Fixed rules (Kakuna, 400 pairs; control 31.4%):**

| Forced rule | Score | Difference ± 95% | Decision |
|---|---|---|---|
| R1 `category_rule=by_move` (Gen 4 split) | 35.1% | +3.7 ± 4.2 | Not adopted. No confirmation run is recorded (see open items) |
| R3 `status_immunities=modern` | 30.4% | −0.9 ± 4.0 | Not adopted |
| `protect_rule=gen2` (v1 rule) | 30.8% | −0.6 ± 3.8 | Not adopted |

**Random rules, v2 block (Kakuna, forced one at a time, pairs 0–199; frozen bot 44.0%, Oct 25):**

| Forced rule | Score | Difference ± 95% | Decision |
|---|---|---|---|
| R2 `move_numbers=modern` (Gen 6+ move table) | 46.0% | +2.0 ± 5.8 | Dropped |
| R4 `sand_spdef_boost=true` | 44.8% | +0.8 ± 5.6 | Dropped |
| R5 `hidden_power_power=fixed60` | 45.8% | +1.8 ± 5.6 | Dropped |
| R6 `knock_off_rule=modern` | 45.5% | +1.5 ± 5.4 | Dropped |
| R7 `ability_weather_turns=five` | 45.9% | +1.9 ± 5.7 | Dropped |
| R8 `spikes_damage=type_scaled` | 41.8% | −2.2 ± 5.6 | Dropped |

No forced rule clears the +3 screen threshold on the random-rules block. The first attempt at this screen (job
14406693) was invalid because of the search-file bug described in section 8, and was rerun.

**Other rule results.** R6 (Knock Off) was tested only in a targeted set: 36 of 120 games changed, and the win rate
changed by −3.3 ± 8.0 against Greedy (not significant). Knock Off is on a team in only about 2.5% of pairs.

### 5. Phase 2: value network V2 and the split leaf scorer (Oct 24–25)

**V2 as the leaf scorer (whole V2 vs V100k, Kakuna):** pairs 0–199: 43.0% vs 44.0% (−1.0 ± 5.8). Confirmation, pairs
200–399: 43.4% vs 46.6% (−3.2 ± 5.5). Own-team: 70.8% vs 71.8% (−1.0 ± 5.1). Independent test log-loss improved (0.512 vs
0.539), but this did not turn into more games won. **Decision: not adopted.** Code kept (`battle_bot/value2.py`,
`battle_bot/v2_train.py`, `runs/phase2/v2_best.pt`).

**Split leaf scorer (`adaptive@v2_path=…`: V100k for Greedy-heavy beliefs, V2 for the others):**

| Test | Pairs | Result | Note |
|---|---|---|---|
| Screen vs whole V2 | 0–199 | 48.0% vs 43.0%: +5.0 ± 6.7 | Not significant alone |
| Confirmation vs whole V2 | 200–399 | 50.5% vs 43.4%: +7.1 ± 6.4 | Positive, but the interval is wide |
| Block 2 vs frozen bot | 2400–2799 | 47.1% vs 43.8%: +3.4 ± 4.5 | Fresh pairs |
| Block 3 vs frozen bot (fresh) | 2800–3199 | 46.8% vs 46.4%: +0.4 ± 4.3 | Fresh pairs |
| Unselected pairs vs frozen bot | 200–399, 2400–2799, 2800–3199 (1000 pairs) | +2.3 ± 2.8 (lower bound −0.5) | No clear difference |

The split's advantage shrank as fresh blocks were added, and the unselected estimate's lower bound is below zero.
**Decision: not adopted.** The split is still available as opt-in code. Expert iteration round 2 (P2.2) depended on the
split, so it was closed without running.

### 6. New levers (N1–N7)

| ID | Lever | Result | Decision |
|---|---|---|---|
| N1 | Root combination rule: `vote`, `median` or `lcb` instead of the mean (`SearchConfig.root_agg`) | Against the mean (pairs 0–199, base 45.0%): vote +0.6 ± 5.5, median −0.1 ± 5.7, lcb +0.6 ± 5.9. Rerunning an identical spec moved the estimate by about 1 point | Dropped. Code kept, default `mean` |
| N2 | Differential test of the search model against Showdown (Gen 3 OU and Gen 2 OU battles) | 2,000 Gen 3 OU battles (1,428 to the end, 572 to the cutoff) and 500 Gen 2 battles: 0 mismatches over about 205,000 transitions. Showdown has no R1–R8, so these rules are not covered | Kept as a check (runs on the Mac: `tests/showdown_differential/`) |
| N3 | Loss mining of 2,000 Phase 2 games (`scripts/loss_mining.py`) | Win rate 44.2% ± 2.2%. Win rate falls with how far the bot departs from Greedy (54.3%, 48.1%, 40.4%, 33.8% by quartile). Correlational: longer games have more decisions, and lost games are longer | Kept as analysis. No controlled test run |
| N4 | Damage-based inference of the opponent's spread (`battle_bot/damage_infer.py`) | Slice 1 built: Gen 3 damage ranges and spread fitting, 6 tests. Slice 2 (use the spreads in determinization) not built | Stopped after the hidden-information test (section 7). Slice 1 kept as code |
| N5 | Learned rollout policy (distilled opponent model) | Not started | Open |
| N6 | Outcome-trained team selection (deferred C4b) | Not started | Deferred |
| N7 | Information gathering in the search objective | Not started | Open |

### 7. Ceiling diagnostics (Oct 25)

Each diagnostic asks what the bot could gain from one change, using an oracle or a control.

| Diagnostic | Setting | Result | Decision |
|---|---|---|---|
| Perfect hidden information (`sharp+priv`, true hidden sets) | Pairs 0–199 | +6.2 ± 6.0 (50.2% vs 44.0%) | Early signal only |
| Same, fresh block | Pairs 2800–3199 (385 complete pairs) | +1.4 ± 4.3 | Did not replicate |
| Same, combined | 585 pairs (0–199 and 2800–3199) | +3.0 ± 3.5 (lower bound −0.5) | Stop N4. The pre-set rule says a lower bound near zero means stop |
| Rule-blind opponent model (`#blind`: opponent model without the rule vector) | Pairs 0–199 | −0.1 ± 5.8 | Closed |
| Learned model at every rollout step (`model_all=1`) | Pairs 0–99 | −4.5 ± 8.3, about 2.2× slower | Not pursued |
| Control variate (pre-game team-strength gap, `paired_compare.py --cv`) | All pair blocks | Explained 0.0–1.5% of pair variance | Null. Kept as an analysis option. The design mirrors teams, so team strength cancels within each pair |

The hidden-information ceiling is modest. Even perfect information is worth about +3 on fresh pairs, which is not enough
to justify N4 slice 2.

### 8. Engineering incidents that affected results (Oct 25)

- **Broken search file.** A half-applied edit to `battle_bot/search.py` (for N1) caused an `IndentationError` at
  `root_top`, and removed the `bar` line and the `return model` line in `learned_model`. Every battle on PACE failed while
  the bot loaded. The first forced-rule screen (job 14406693) and the first priv run (job 14405747, which also hit its
  1-hour limit) were invalid. The file was restored and checked (tests passed; checksum `7d20506536ee3567ff2d95fa91d18e84`),
  and the forced screen was rerun cleanly (job 14411124).
- **Priv block 3 stall.** The rerun (job 14409562, four tasks) stalled at about 101 of 200 games per task after about 50
  minutes. Its shard logs show no `IndentationError`, and the processes were using almost no CPU. Four tasks gave up
  on some games, so 385 of 400 fresh pairs are complete. The decision used those 385 pairs. The cause is unknown. A
  local reproduction could not run to completion.
- **Timeouts.** A 1-hour time limit killed the first priv run before it wrote any output. A timed-out job writes no
  results, because results are merged only at the end. Use time limits of at least 2 to 4 hours.
- **Port collisions.** Two runs on the same port base cannot share a node. The shard script checks for busy ports before it
  writes anything, so a second run on the same ports should exit without overwriting the first (read from the code;
  this was not observed in a run).

### 9. Open items

- **Priv stall.** Find the cause before running more PACE batches. Options: reproduce it with the same seeds, or add a
  watchdog that restarts a stalled server, not only a client.
- **Equilibrium root (idea I5, RESEARCH_PLAN section 7.1).** `root_game=nash` was screened on pairs 0–199 v2 kall
  (`pace/n5_nash_screen.slurm`). Results: `nash2` (reply_k=2 with the game) 47.8% vs the frozen base 45.0% (+2.8 ± 5.7)
  and vs its control `ctl` 44.2% (+3.5 ± 5.8); `nash1` 46.4% (+1.4 ± 5.9); `ctl` 44.2% (−0.8 ± 5.7). No clear
  difference from any reference. Confirmed on pairs 200–399 (`pace/n5_confirm.slurm`): `nash2` vs `ctl` −1.4 ± 6.0.
  Pooled 400 pairs: `nash2` vs `ctl` +1.1 ± 4.2; `nash2` vs frozen base +0.8 ± 4.1. **Not adopted.** Code kept behind
  `root_game` (default `none`).
- **Kakuna critic probe (idea I2, RESEARCH_PLAN section 7.1).** PACE run done (`pace/critic_probe_v`, 400 games, 19,126
  decisions, joined to the V network on the same decisions). AUC: critic 0.824 [0.792, 0.855], HP rule 0.791 [0.753, 0.827],
  V network (vq100k, full engine state) 0.842 [0.814, 0.872]. Critic minus HP +0.034 [+0.008, +0.058] (excludes 0); V
  network minus critic +0.018 [−0.008, +0.046] (includes 0). Out-of-fold gains: critic over HP +0.042, V network over HP
  +0.061, V network over critic +0.036, critic over V network +0.016 (all excluding 0). The V network sees hidden
  information, so this is an upper bound for its leaf use; the critic sees only Kakuna's view. The critic's state value
  and the chosen action's Q coincide (correlation 0.9999) because Kakuna's policy is near-deterministic (median chosen
  probability 0.97). The earlier 200-game run without the V network (AUC difference +0.042 [−0.003, +0.086]) is superseded.
  **Decided Oct 26: no critic leaf oracle.** The critic is not clearly better than the V network already in use, and the
  oracle would need a state conversion and recurrent state on every rollout path. Next idea: I1 (move prior). Implemented Oct 26 (`SearchConfig.prior`, `prior_top`, `prior_rollout`; default off); screened Oct 26 on pairs 0–199 against the frozen base: candidates only −2.6 ± 5.5 points, rollouts −6.5 ± 5.9, both −5.5 ± 5.5. The learnability gate passed narrowly (top-move gain +2.5 points, CI +0.6 to +4.6), but the prior gave no search gain, so it is not adopted (see `RESEARCH_PLAN.md` section 7.1).
- **R1 confirmation.** R1 `category_rule=by_move` scored +3.7 ± 4.2 on fixed rules, and no confirmation run is recorded.
  It is the only fixed-rule result above +3 that was not followed up.
- **Hidden information.** Stopped (section 7).
- **Phase 4 fidelity** (`calib_compare`, `scripts/fidelity_4_0c.sh`): not smoke-tested. The façade lacks several species that
  Metamon's paper teams use, so `paper_replays` teams fail. Step 4.0c (about 1,000 head-to-head games per format on the real
  server and the façade) has not been run.
- **Final evaluation and paper.** Phase 4 has not run. The workshop deadline is about Nov 20, 2026. The results so far
  support a negative-results paper on methodology and on the gap to Kakuna.
- **Gap to Kakuna.** The gap is 10 points on fixed rules and 4 points on random rules. Not a single tested lever closed
  it, and the remaining untested ideas (N5, N7) are speculative.

### 10. Known inconsistencies

| Item | Detail |
|---|---|
| T-C and T-D | Recorded values (31.5–32.1%, 45.8%) come from earlier runs. Recomputed values are 29.8% (400 pairs, k0) and 46.1% (400 pairs, kall). Use the recomputed values |
| `bridge/README.md` | Its mirrored result (21.7%, own teams 23.9%) and its Elo table come from an earlier configuration. Do not compare them with the current bot |
| `v_at` | Earlier plan: 0.6. Code default and frozen bot: 0.8 |
| Shared test pairs | Pairs 0–199 were used for the V2 log-loss test and for the screens. V2 was not selected on them, but the evaluation is not fully independent |
| `p2v1_*` comparators | Their rule block was not verified against the v2 block. Do not pair them with the v2 bot |
| Seeds in old plans | Earlier plans listed development seeds (rules 7,770,000, battles 7,790,000) that differ from the code defaults. Trust the code |
| `team_bt.pt`, `team_v1.prev.pt`, `runs/archive/` | Purpose not recorded. Check before use |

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

Gen 3 fixes found by the harness (tests in `tests/test_showdown_parity_regressions.py`):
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
- Lobby: two search bots side by side, the Search Bot (`sharp`, HP rule, nothing learned) and the Trained Search
  Bot (`sharp` + `checkpoints/vq100k.pt`), configured per bot id in `checkpoints/bot.json`. The deep search bot is
  gone (`sharp_deep` is `sharp` with 16 rollouts instead of 8: +1.4 ± 3.0 points against Greedy, 51.5% ± 3.5%
  head-to-head with V), and so is the BC + PPO Trained Bot, which never beat Greedy (its code stays in
  `battle_bot/`). The search bots refuse privileged specs and count searches that fell back to Greedy
  (`SearchBot.search_failures`, checked by the tests).
- Result: `sharp` + V100k beats `sharp` by +3.3 ± 2.3 points (random rules) and +6.5 ± 2.4 (OU) against Greedy over
  1,600 paired games each, and scores 55% head-to-head.
- Cleanup: superseded checkpoints, the depth 1-2 afterstates, smoke-test runs and the earlier QBench and sweep
  results removed from the repo.

Phase D: reinforcement learning on the bot's own games (October 2026; no adoption):
- `collect_rl --player SPEC --opponents spec=weight,...`: on-policy games of one player (seat by game key), no oracle
  labels, seeds from 40,000,000, the player's score per opponent in the summary; `behavior.py` runs any
  `search:<spec>`; records store the player's seat and its search results.
- `rl_dataset --sides player`; `train_vq --init --onpolicy --onp-target result / td / lambda --td-refresh
  --search-afterstates --select onp / onp_recal / sas_regret` (`--out` is now required); `search_afterstates.py`
  builds ranking problems from recorded searches; `scripts/onp_calibration.py` is the ranking-only filter with
  paired intervals; `gate.py` runs the adoption test.
- Results: Monte Carlo targets learned mostly calibration (gate rejected); TD targets gave a real offline ranking gain
  but the gate's borderline pass was not confirmed on fresh seeds (pooled +0.9 ± 1.3); the search's own values added
  nothing over TD. V100k stays adopted.

Engine speed (October 2026):
- `Battle.clone` copies the battle, field, sides and Pokemon attribute by attribute (with the Dex and Rules shared and
  any other object through `copy.deepcopy`); the previous copy stays as `_deep_clone()` for the tests. The 20
  reference games replay identically; on-policy collection went from 14.2 to 9.7 core-seconds per game.

Opponent-set inference and the Model analyzer (October 2026):
- `infer_data.py`, `infer_net.py`, `train_infer.py`: examples from public information with true-set labels, a
  multi-task network, comparison with usage frequencies. Items 70% -> 85% (random rules) and 74% -> 84% (OU) on
  held-out games; moves +1.7 points; natures and EVs unchanged.
- QBench with truthful reveals put the value of hidden information at -0.0154 regret, almost all in the seen
  Pokemon's moves and the unseen bench, which the usage-based generator draws independently: the search's current
  guesses are already right for generator teams, so the model is not used in the search.
- The lobby's Model analyzer (`battle_bot/infer_analyzer.py`, `heuristics/analysis.py`) shows the model's item and
  unseen-move predictions when PyTorch and `checkpoints/infer_v1.pt` are present, and falls back to the heuristic
  beliefs otherwise; tests cover both. `scripts/eval_analyzers.py` grades both analyzers at the same positions:
  items 85.9% vs 77.1%, hidden moves 62.7% vs 59.6%.

Team selection model (October 2026):
- `team_data.py`, `team_net.py`, `train_team.py`, `team_select.py`, `team_eval.py`: Greedy-vs-Greedy team games, an
  antisymmetric team matchup network (binary cross-entropy on results), generate-and-refine selection, and paired
  evaluation with any pilot policies.
- The team builder's *Model* selector is live (`heuristics/select.py`, `$RARECANDY_TEAM`), and the Trained Search Bot
  brings its teams (`TEAM_FROM_MODEL`); the Search Bot keeps random teams so it stays learning-free.
- Results: model teams 78.9% vs heuristic 67.8% vs random 50.9% with Greedy piloting; 92.1% vs 82.5% with the Trained
  Search Bot piloting (+9.6 ± 3.5 points); 60.2% against heuristic teams directly.
- Tests: `test_team_model.py`, `test_team_selector.py`; the placeholder assertions in `test_select.py` and `test_web.py`
  now check both the unavailable and the available Model selector.

Interface (October 2026):
- Team builder: removing a Pokemon (× or "- empty -") shifts the later ones up; `saveTeam` compacts the team before
  saving, so the saved team never has a gap either.