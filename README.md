# pokemon_battle

> Battle bot research (what we adapted and dropped, results, how to reproduce): see [Battle bot: research history and results](#battle-bot-research-history-and-results).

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
* **Play vs Frozen Bot (final)** — the final research bot (`adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt`):
  the Trained Search Bot's search plus an adaptive belief over the opponent's type and the learned opponent model, with
  the team model's team. Measured on a real Showdown server: 81.5% against Greedy and 25.0% against Kakuna (200 battles
  each); 31.9% against Kakuna on fixed rules on the bench (see section 16). Listed when PyTorch and `opp_v2.pt` and
  `vq100k.pt` exist; its spec can be overridden by the `frozen` key of the bot config.
* **Play vs Kakuna (imitation)** — a stand-in for Kakuna, Metamon's strongest public agent: it plays by sampling from
  `checkpoints/opp_v2.pt`, the network trained on Kakuna's decisions (it matches Kakuna's own move about half the time),
  and brings a team from Kakuna's evaluation team set (`competitive_rc`) when one is legal. It is not Kakuna itself, which
  plays only through a Showdown server (`bridge/`, `scripts/realserver_matchups.sh`).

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
  battle_bot/              learned battle bot (model slot A) and the learned helpers (B, C). Original plan, kept for
                           comparison: features (with a damage / KO / speed mechanics block), model, rollout,
                           data / collect_bc, clone, ppo, pool, agent, eval / compare; rationale in
                           battle_bot/README.md, commands in the Reproduce section below.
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
    search.py              rollout search: presets, search specs, learned value at rollout ends, cost counters
    determinize.py         guessed worlds: re-draw everything the searching side has not seen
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
python scripts/build_learnset_combos.py      # Showdown-illegal move combinations (needs the Showdown checkout and Node)
python scripts/check_team_legality.py       # every team builder's output, checked by Showdown's validator (needs Node)
python -m battle_bot.replays index --format gen3ou --pages 300 --min-rating 1400 --out data/replays/gen3ou/index.json
python -m battle_bot.replays fetch --index data/replays/gen3ou/index.json --out data/replays/gen3ou/logs   # needs network; resumable
python -m battle_bot.replays parse --logs data/replays/gen3ou/logs --out data/replays/gen3ou/decisions.jsonl.gz
python -m battle_bot.replays stats --decisions data/replays/gen3ou/decisions.jsonl.gz --gen 3
python -m battle_bot.replays states --logs data/replays/gen3ou/logs --out data/replays/gen3ou/states.jsonl.gz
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

A third pass (November 2026, everything run in Docker with `scripts/parity_docker.sh`) added: a strict comparison
of every timer and counter (`--strict`); independent per-purpose random draws (`--rng labeled`); smarter and mixed
policies, Ubers formats, coverage-guided teams and games past turn 1000; a check of what each player knows about the
opponent against Showdown's protocol (`--observe`); a static data diff against Showdown's dex; native-RNG distribution
tests; and Node-free recorded traces that plain pytest replays (`tests/test_showdown_traces.py`). It found and fixed
about twenty more differences, mostly gen 1-2 corner cases and gen 3 ability reveals (for example Pressure was shown
to the opponent although Showdown's gen 3 tells only its owner). The pin then moved to Showdown master `567c1ce`
(5 Nov 2026), whose SwitchIn overhaul and Knock Off fix changed gen 1-3 switching (entry hazards during the switch,
one combined SwitchIn event, gen 1-2 Toxic turning into poison at switch-out); the engine follows them. Details, the
full list and the results: `tests/showdown_differential/README.md`.

Showdown itself rejects an Imprison-sealed choice and asks again; this engine has no re-request
step, so the choice is accepted and the move fails at execution with the Imprison message. When the
sealed moves are all a Pokémon has left, the choice becomes Struggle in both.
The in-repo copies of Showdown's gen 3 mod (`data/raw/`, pinned to `2ddfa04` with the data build)
predate two `3661ce4` changes the engine follows: Pressure against a called move is charged to the
calling move, and Pursuit's interception passes its source effect. No known mechanics differences remain in the tested gen 1-3 OU pools. Gen 1 behaviours that the shipped
pools cannot reach (Bide, Transform, Metronome, Mirror Move, Haze, Thrash / Petal Dance, Dig / Fly) are not
implemented, as those moves are excluded from the pools.

## Battle bot: research history and results

This section is the full record of the battle bot research, from the original proposal to the final frozen bot: what was
tried, what the measurements showed, what was kept and what was dropped, and the results. It replaces the working plan
`RESEARCH_PLAN.md` (archived in `archive/docs/`). Status as of **Nov 29, 2026**; section 16 covers the November round
(the freeze, the real-server check, and what was closed).

### Summary

**Goal.** A bot that plays well under any rules (Gen 1–3, with later-generation mechanics added as Gen 3 rules), and that
beats Kakuna, Metamon's strongest public agent (a learned policy trained on human replays). Greedy and MaxDamage are
sanity checks.

**Frozen bot (frozen by decision on Nov 23, 2026; the freeze gates are not met, see section 16):**

```
adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt
```

A rollout search over guessed hidden information, with an adaptive belief over the opponent's type, the learned
value network V100k at the leaves, and forced rollout switches. In own-team mode, a team model builds our team.

**What worked, in order of effect:**

1. Modelling the opponent: the type belief and the learned opponent model (Kakuna, mirrored: fixed 23.8% to 32.1%,
   random 32.2% to 45.8%).
2. Search over guessed worlds, instead of a learned policy (the original policy network never beat Greedy).
3. The team model for own-team mode (+15 to +18 points against a random-team control).
4. The learned value network V100k at the leaves (+3.3 and +6.5 points over the HP rule in the early team-variant comparisons).
5. Engine and protocol fixes that changed what the bot sees, and an engine check against Showdown (0 mismatches).

**What did not work.** The policy network (behaviour cloning, PPO, self-play), search distillation, RL on the bot's own
games, deeper search and more rollouts, set inference, metagame team selection, the V2 value network, the split leaf
scorer (adopted, then dropped), later-generation rules R1–R8, damage-based spread inference, a learned rollout policy,
a Nash root, a Kakuna-taught move prior, and distilled critic and policy priors. Details and numbers are in the sections below.

**Results against Kakuna (Phase 4, post-fix, 400 pairs; the split spec was used, see caveats):**

| Condition | Final bot | Baseline | Difference |
|---|---|---|---|
| Mirrored, fixed Gen 3 OU (T-C) | 35.7% | 25.3% | +10.4 ± 4.0 |
| Mirrored, v1 random rules (T-D) | 46.6% | 35.9% | +10.8 ± 4.5 |
| Mirrored, v2 random rules | 46.4% | 36.9% | +9.5 ± 4.0 |
| Own teams, fixed rules | 30.4% | 17.8% (random-team control) | +12.6 ± 4.1 |
| Own teams, v1 random rules | 49.4% | 31.5% (random-team control) | +17.9 ± 4.6 |

**Targets and freeze gate.** The freeze goal (T-C ≥ 40% and T-D ≥ 50%) is **not met**: 35.7% and 46.6%. Whether to
freeze the bot is a decision for the user. Greedy and MaxDamage targets (≥ 75%) are met on fixed rules, but not on the
random-rules blocks after the observe fix (68–73%).

### How to read the numbers

- **Score.** Our bot's win rate against the opponent, with a tie counted as half a win.
- **Pairs.** Each pair is the same two teams played twice with sides swapped. Comparisons are paired: both arms use the same pairs.
- **Noise.** A 200-pair comparison has a 95% interval of about ±5.7 points; 400 pairs about ±4. Two identical 200-pair runs
  differed by up to 6.5 points. Effects of 2–3 points are not detectable at these sizes.
- **Screen and confirmation.** A screen uses pairs 0–199. An estimate of −3 or lower is dropped; +3 or higher goes to a
  confirmation on pairs 200–399; anything in between is dropped. A change is adopted only if its own confirmation is positive
  and the pooled 400 pairs have an interval above zero. "Not adopted" means "not detected", not "no effect".
- **Pre-fix and post-fix.** The `observe()` fix (Oct 30) changed what the policies see. Results measured before it are labelled
  "pre-fix". Phase 4 and the Oct 31 decision tests are post-fix.
- **Seeds.** Development seeds (rules 7,770,000; battles 7,790,000 and the defaults of `scripts/kakuna_shards.py`).
  Final-evaluation seeds: rules 9,100,000; battles 9,200,000; house 9,250,000. Nothing was tuned on the final seeds.

### 1. The original proposal: a policy network (behaviour cloning, then PPO and self-play)

The first plan for the bot was a policy network trained in two stages: clone Greedy's choices by behaviour cloning, then
improve the clone with self-play PPO against a pool of past checkpoints and heuristic bots. The code is in
`battle_bot/` (`features.py`, `model.py`, `clone.py`, `train_bc.py`, `ppo.py`, `train_ppo.py`, `pool.py`, `agent.py`, and
the collection and evaluation scripts). It is fully implemented and kept.

What was done to make it work: feature reworks (agreement with Greedy's choices rose from 28% to 64.7%), a value head,
cautious PPO settings, KL anchoring to the clone, larger batches, and a mechanics block of 67 numbers (observation
dimension 4,263 to 4,330, which required regenerating all teacher data and checkpoints).

**Result: it never beat Greedy.** The network reached 44–49% against Greedy. PPO stayed flat against Greedy in three
configurations (it gained about 4 points against MaxDamage). The reason we identified is the signal: one noisy win or loss
per game, shared by about 25 decisions, is too little to learn to beat a strong opponent.

**A second attempt also failed.** Distilling the search's choices back into the network, and running the network inside the
search with a Monte Carlo "learned judge" (`value.py`), never beat the cloned network. That pipeline was removed; it remains
in commit `a587d41`.

**Decision.** The policy network stays in the code and is not used. The bot became a search, and learning was applied where
the search is weakest: judging where a line of play ends up (sections 2 and 3). A rollout search on copies of the battle
beat Greedy by about 20 points without any training.

### 2. The search: a rollout search over guessed worlds

At each decision, `battle_bot/search.py`:

1. guesses the opponent's hidden information (unrevealed Pokémon, moves, abilities, items, stat spreads, exact HP), by
   re-drawing it for each guessed world from the same usage-based generator that builds random teams (`determinize.py`);
2. takes Greedy's best few actions as candidates (6 in `sharp`);
3. plays each candidate a few steps ahead in every guessed world, with Greedy choosing for both sides afterwards, using the
   same random numbers for every candidate;
4. scores where each line ends with the learned position value V (`vq_net.py`), or with the HP rule when no checkpoint is given;
5. keeps Greedy's move unless another candidate is clearly better (`min_gap`).

| Preset | Rollouts per candidate | Steps after the move | Candidates | Use |
|---|---|---|---|---|
| `fast` | 4 | 2 | 3 | data collection, tests |
| `sharp` | 8 | 2 | 6 | every reported result |
| `sharp_d1`, `sharp_d3` | 8 | 1, 3 | 6 | depth controls |
| `sharp_deep` | 16 | 2 | 6 | no measurable gain (+1.4 ± 3.0 against Greedy; 51.5% ± 3.5% head-to-head with V) |
| `long` | 16 | 6 | 3 | a longer look-ahead |

A search is named by a spec, `<preset>[+priv][@field=value,...][:checkpoint]`. `sharp+priv` sees the real hidden sets; it is
used only to measure the cost of hidden information, and the web lobby refuses it.

**Early results (pre-fix, before Oct 23).** The HP-rule search beat Greedy with random teams by 70.4% (80.3% in Gen 3 OU). With V100k
at the leaves: 73.7% (86.8%), about 55% head-to-head against the HP-rule search. Deeper search and more rollouts gave no
measurable gain (`sharp_deep`, and the search budget tests in section 10).

### 3. The learned position value V (V100k)

V is trained by supervised learning on rollout values (`battle_bot/collect_rl.py`, `afterstates.py`, `train_vq.py`):

1. **Games.** 100,000 games between a mix of behaviour policies (Greedy 25%, Greedy with randomised choices 30%, ε-Greedy 15%,
   fast search 15%, MaxDamage 10%, random 5%), 22.6 steps per game, stored as replayable records. Two positions per game are
   labelled with oracle action values (each legal action, then Greedy for both sides to the end): 200,000 labelled positions,
   157 core-hours, 0 replay mismatches.
2. **Rows.** About 2.1 million training positions from 90,000 games (10,000 held out). The mechanics block skips the bench
   switch-in numbers (`--mech nobench`): as accurate as the full block and about 40% cheaper to encode.
3. **Ranking problems.** For each labelled position, the positions 2 and 3 steps after every candidate action, labelled with
   oracle values: 400,000 problems. This was the step that made V useful to the search.
4. **Training.** V fits game results, oracle values and the afterstate rankings; a Q head fits the oracle values (only V is used in play).

On held-out data, V100k ranks afterstates better than the HP rule (regret 0.1576 vs 0.1719), predicts oracle values much better
(MSE 0.244 vs 0.434), and its Q head beats Greedy offline (regret 0.1927 vs 0.2021). The data curve was still improving at
100k games. An 18,000-game version (V18k) improved the offline benchmark but not games (+0.4 ± 2.4).

QBench regret on 3,000 fixed positions (`battle_bot/qbench.py`; lower is better):

| Procedure | Regret | Procedure | Regret |
|---|---|---|---|
| Greedy | 0.1574 | `sharp_d3` | 0.1194 |
| `fast` | 0.1392 | `sharp` + V100k | 0.1081 |
| `sharp_d1` | 0.1350 | `sharp+priv` (sees hidden sets) | 0.1095 |
| `sharp` | 0.1231 | `sharp` + opponent filter (32 particles) | 0.1247 |

**What the measurements showed.**

- **QBench overstates the gain from the leaf scorer about 3x.** Its oracle assumes Greedy plays after the move, while the search
  keeps playing. The kill switch (`continuation_check.py`, `scripts/cc_rank_shift.py`) measured a noise-corrected correlation of
  0.83 [0.75, 0.89] between the two rankings. QBench is valid for search settings with a fixed leaf and for changes to the guessed
  worlds; games decide every change to the leaf scorer.
- **Hidden information is the largest gap** (`sharp+priv` with V100k: −0.0154 regret), split into seen moves (−0.0063), the unseen
  bench (−0.0071), stat spreads (−0.0016, not significant) and items (about 0). In OU games, perfect information was worth +10.5 ± 4.3 points.
- **Neither part is learnable for generator teams.** The generator picks bench species and moves independently, so the guesses
  already follow the true distribution for benchmark teams. The opponent filter (`particles.py`) moved hidden-move recall only 1–3
  points and QBench not at all: shelved.
- **Extra depth or rollouts help little** (`sharp_d3` − `sharp`: −0.0037 ± 0.0050), and `min_gap` between 0 and 0.03 makes no difference.

### 4. Phase D: reinforcement learning on the bot's own games

The kill switch suggested V should learn values for the search's own continuation. Labelling positions with search
continuations costs about 31 times more than Greedy labels, so Phase D learned from games the bot played itself
(`collect_rl.py --player`, `rl_dataset.py --sides player`, `train_vq.py --init --onpolicy`). Each candidate was judged by
an offline ranking filter (`scripts/onp_calibration.py`, cross-fitted, so calibration cannot count) and then by games (`gate.py`).

| Round | Offline ranking change vs V100k | Games | Verdict |
|---|---|---|---|
| 1: game results (Monte Carlo), 20,150 games | −0.0109 [−0.0235, +0.0016], mostly a level shift | +1.5 ± 1.9, −1.0 ± 2.1 | Rejected |
| TD-4 / TD(λ = 0.8) | **−0.0102 [−0.0181, −0.0026]** | gate +2.0 ± 1.9, but fresh seeds −0.2 ± 1.8; pooled +0.9 ± 1.3 | Not confirmed |
| Change 1: the search's own candidate values, 6,000 games | no gain over TD-4 (+0.0022 [−0.0032, +0.0078]) | not gated | Not gated |

**Conclusion.** RL on the bot's own games improves V offline, but not enough to change play: a ranking gain about a tenth of
V100k's is worth about half a point. The bottleneck is information per game (noisy results, and the search's comparisons repeat
what V already knows). The same reason explains why PPO stalled. Phase D's tooling stays in the code.

### 5. Opponent modelling and set inference

**The original steps.**

| Step | Result | Decision |
|---|---|---|
| 1. An exact opponent model | +22.6 against MaxDamage (69.2% to 91.9%) | Principle of the bot |
| 2. Adaptive type tracker | Recognises the opponent's type in about 2–5 moves; 92.6% vs MaxDamage | In the frozen bot |
| 3. Opponent data | 230,863 decisions from heuristics, 200 styles and 6 Metamon agents | Training data |
| 4. Learned opponent model v2 | 52% top-move accuracy on Kakuna (Greedy's move matches 38%) | `opp_v2.pt`, in the frozen bot. v4 generalised best; v3 and v5 gave no gain |
| 5. Learned model in the bot | Kakuna, mirrored: fixed 23.8% to 32.1%, random 32.2% to 45.8% | Kept |

**Variants tested and not adopted:** a temperature of about 1.2 on the opponent model (worse against Kakuna); opponent model v5
with agreement flags (about 0); a student-network opponent model (gains against Kakuna and MaxDamage, but loses 25.5 points to
Greedy); an ε-Greedy opponent model (`opp_eps=0.25`); and wider candidate sets (`candidates=10`).

**Set inference and the Model analyzer.** `infer_data.py` turns game records into examples (one opponent Pokémon, from what one
side has seen, with the true set as labels); `infer_net.py` is an MLP with five heads, trained on 1.6 million examples. Held-out:

| Held-out games | Hidden moves found | Item | Nature | EV bins |
|---|---|---|---|---|
| Random rules: usage frequency / model | 66.2% / 68.0% | 70.0% / **85.0%** | 87.6% / 87.5% | 90.4% / 90.3% |
| OU: usage frequency / model | 55.7% / 57.4% | 74.3% / **84.4%** | 64.0% / 64.0% | 72.6% / 72.7% |

Items are where the model learns, but items are worth almost nothing to the search, and the parts that matter (moves, bench)
are drawn independently by the generator. So the model does not go into the search. It powers the **Model analyzer** in the
product (`infer_analyzer.py`), where human teams are far more structured than generator teams.

**Phase 1 set inference (L1) and B1.** Set inference on mirrored teams (L1) was −2.2 ± 5.3 against Kakuna (pre-fix), and B1
(against Kakuna's own teams) about −5. Both dropped.

### 6. Team selection (the team model)

Choosing a team is one decision per game with one result, so it is a contextual bandit (context: the rules; action: a team;
reward: winning). Random generator teams are the exploration policy, a supervised model learns the reward, and the selector
acts greedily on it.

- **Data** (`team_data.py`): 200,000 games of two random usage-based teams under the same rules, with Greedy on both sides.
- **Model** (`team_net.py`, 0.18 million parameters): each member is embedded by a shared MLP; the team is the masked mean and max
  of its members, mixed with the rules. The win logit is antisymmetric by construction, so P(A beats B) + P(B beats A) = 1.
- **Training** (`train_team.py`): binary cross-entropy on results. Held-out log loss 0.6161 against a coin flip's 0.6931 (65.4%
  accuracy). A strength-only ablation (one number per team) reaches 0.6426, so matchups matter.
- **Selection** (`team_select.py`): 128 legal candidates are scored by mean predicted win probability against 48 random opponent
  teams, then refined by swaps and the best lead is chosen. 0.6 s per team.

| Pilot, 400 paired seeds | Model's team | Heuristic team | Random team |
|---|---|---|---|
| Greedy, vs Greedy with a random team | **78.9%** | 67.8% | 50.9% |
| Trained Search Bot, vs Greedy with a random team | **92.1%** | — | 82.5% |

Model teams beat heuristic teams directly 60.2% of the time. Gen 1 is the weakest case. The model optimises against random
opponent teams under Greedy play; its value against human-built teams is not measured. The team model is the largest single
gain in the bot (+9.6 points on the Trained Search Bot when it was added; +17.0 ± 4.8 in the later lobby comparison).

**Own-team mode in Phase 4 (post-fix).** Against Kakuna's own teams: fixed rules 30.4% vs 17.8% for the random-team control
(+12.6 ± 4.1), v1 random rules 49.4% vs 31.5% (+17.9 ± 4.6). Held-out Metamon agents (200 pairs): MediumIL 54.1% fixed and
77.4% v1; Alakazam 40.4% fixed and 56.2% v1.

**Strong-pilot team data (idea 4, closed Nov 2).** The next step was team games piloted by strong, varied players instead of
Greedy. `team_data.py --pilots mix` drew each side's pilot from the search bot (25%), `search_fast` (15%), Greedy at ratings
1800 and 1600 (35%), Max Damage (15%) and Greedy (10%); 60,000 such games (`team_v2`). A third model, `team_v3`, trained on those
plus the 200,000 Greedy-pilot games. The loader and the training report keep the two sources apart (`archive/cleanup_2026-11-29/pace/team_v2_*.slurm`,
`archive/cleanup_2026-11-29/pace/team_v3_*.slurm`, `scripts/compare_team_evals.py`).

| Held-out skill (log loss vs coin flip) | v1 (Greedy games) | v2 (strong pilots only) | v3 (both) |
|---|---|---|---|
| All held-out games | 11.0% | 3.7% | 10.1% |
| Greedy-pilot games | 11.0% | — | 11.2% |
| Strong-pilot games | — | 3.7% | 6.3% |

Own-team evaluation on the same 400 seeds (screen seeds 0–199, confirmation 200–399), each model against v1 with the same
seeds and pilots. Positive means the new model's team won more often:

| Pilots (ours vs theirs) | v2 minus v1 (pooled) | v3 minus v1 (pooled) |
|---|---|---|
| Trained search bot vs Greedy | −0.3 ± 2.6 | +0.5 ± 2.4 |
| search_fast vs Max Damage | −1.8 ± 3.1 | +0.6 ± 2.6 |
| Greedy 1800 vs trained search bot | +0.4 ± 5.0 | −0.4 ± 4.5 |

No configuration passes the decision rule (screen at +3 points, confirmation positive, pooled interval above zero). The
main configuration's upper bound is about +3 points, so a larger gain from strong-pilot data is unlikely at this data size.
**Decision: idea 4 closed; `team_v1` stays the team model.** Strong-pilot games are harder to predict (6.3% skill), and adding
them leaves the Greedy-pilot games unchanged. Further team gains would need a different signal, not more of the same games.

**Team-model follow-ups not built.** Training against stronger teams than random ones and team training on game outcomes (N6)
remain open; more games and search-piloted games are now tested (above).

### 7. Rules: the later-generation mechanics (R1–R8) and the v2 block

The v2 block adds later-generation mechanics as Gen 3 rules (R1–R8). Every new rule defaults to Gen 3 behaviour, the v1 block
is unchanged, and the rule vector keeps its length, so existing checkpoints keep working. The v2 random-rules block is the
benchmark that uses them.

**Forced-rule tests, fixed rules (Kakuna, 400 pairs; control 31.4%, pre-fix):**

| Forced rule | Score | Difference ± 95% | Decision |
|---|---|---|---|
| R1 `category_rule=by_move` (Gen 4 physical/special split) | 35.1% | +3.7 ± 4.2 | Not adopted (no confirmation run) |
| R3 `status_immunities=modern` | 30.4% | −0.9 ± 4.0 | Not adopted |
| `protect_rule=gen2` (v1 rule) | 30.8% | −0.6 ± 3.8 | Not adopted |

**Screens on the v2 random-rules block (pairs 0–199, pre-fix; frozen bot 44.0%):**

| Rule | Difference | Decision |
|---|---|---|
| R2 `move_numbers=modern` (Gen 6+ move table) | +2.0 ± 5.8 | Not adopted |
| R4 `sand_spdef_boost` | +0.8 ± 5.6 | Not adopted |
| R5 `hidden_power_power=fixed60` | +1.8 ± 5.6 | Not adopted |
| R6 `knock_off_rule=modern` | +1.5 ± 5.4 | Not adopted |
| R7 `ability_weather_turns=five` | +1.9 ± 5.7 | Not adopted |
| R8 `spikes_damage=type_scaled` | −2.2 ± 5.6 | Not adopted |

No rule cleared the +3 screen threshold. R6 was also tested in a targeted set (36 of 120 games changed; −3.3 ± 8.0 against
Greedy, not significant). Per-rule effects on the v2 block compared with the v1 block were not clear of zero (`scripts/rule_gain.py`;
every interval about ±13 points), so these are null results at this size.

### 8. Phase 1 search levers (L1–L5, Oct 23–24, pre-fix)

`battle_bot/search.py` has five opt-in levers, all off by default. They are set in the search spec, for example
`sharp@rollout_switches=forced,own_top=2,reply_k=2,endgame=2`.

| Lever | Setting | Result (lever vs base, Kakuna, pairs 0–199) | Decision |
|---|---|---|---|
| L2: learned candidates for our side | `own_top=2` | −1.0 ± 5.2 | Dropped |
| L3: weighted opponent replies | `reply_k=2` | +1.2 ± 5.4 | Dropped |
| L4: endgame deepening | `endgame=2` | −1.5 ± 5.1 | Dropped |
| L5: lower `min_gap` | `min_gap=0.01` | +0.1 ± 5.5 | Dropped |
| L1: set inference on mirrored teams | `infer_path=checkpoints/infer_v1.pt` | −2.2 ± 5.3 | Dropped |

The base was 30.8% on these pairs (29.8% over 400 pairs). No lever reached +3, so none went to confirmation. The code stays
behind the opt-in switches. The decision log (`RARECANDY_DECISION_LOG`, `scripts/l7_join.py`) recorded every decision and its
game's outcome for these runs.

Other early results from the same period: S1, forced rollout switches, was about 0 in strength and 33% faster, and was kept in
the frozen bot. Temperature calibration, C4a (team choice against a metagame sample, about −1) and C1 were dropped.

### 9. Phase 2: the value network V2 and the split leaf scorer (Oct 24–26, pre-fix)

**V2 as the leaf scorer (whole V2 vs V100k).** Pairs 0–199: 43.0% vs 44.0% (−1.0 ± 5.8). Confirmation, pairs 200–399: 43.4% vs
46.6% (−3.2 ± 5.5). Own teams: 70.8% vs 71.8% (−1.0 ± 5.1). Its test log loss improved (0.512 vs 0.539), but that did not turn
into more games won. **Not adopted.** Code kept (`battle_bot/value2.py`, `battle_bot/v2_train.py`).

**The split leaf scorer** (`adaptive@v2_path=…`): V100k for Greedy-heavy beliefs, V2 for the others.

| Test | Pairs | Result |
|---|---|---|
| Screen vs whole V2 | 0–199 | 48.0% vs 43.0%: +5.0 ± 6.7 |
| Confirmation vs whole V2 | 200–399 | +7.1 ± 6.4 |
| Fresh block vs frozen bot | 2400–2799 | +3.4 ± 4.5 |
| Fresh block vs frozen bot | 2800–3199 | +0.4 ± 4.3 |
| Unselected pairs vs frozen bot (1000 pairs) | 200–399, 2400–2799, 2800–3199 | +2.3 ± 2.8 (lower bound −0.5) |
| Pooled 400 pairs vs whole V2 (P2.1, Oct 24) | 0–399 | +6.1 ± 4.6 |

**The decision history is inconsistent.** The Oct 25 README recorded the split as "not adopted" (the fresh blocks shrank its
advantage). The Oct 26 plan recorded it as **adopted** on the pooled 400-pair rule and made it the frozen bot (checkpoint
`checkpoints/v2_p2.pt`). It was dropped on Oct 31, after the observe fix, when its post-fix pooled estimate was +0.4 ± 4.1 against
whole V2 and 0.0 ± 4.1 against V100k alone. The Phase 4 numbers in this README were measured with the split spec, which is why they
need a rerun for the current frozen bot.

**Expert iteration, round 2 (P2.2, Oct 26–27).** Data from the split bot, retrained on rounds 1 and 2, rescreened on pairs 0–199:
49.5% vs 48.0% for round 1 (+1.5 ± 6.3). Below the screen bar, so no confirmation. Round 1 stayed frozen.

### 10. New levers (N1–N7) and the ideas list (I1–I7)

| ID | Lever | Result | Decision |
|---|---|---|---|
| N1 | Root combination rule: `vote`, `median`, `lcb` instead of the mean | Screen (pre-fix): vote +0.6 ± 5.5, median −0.1 ± 5.7, lcb +0.6 ± 5.9. Post-fix decision test, median: pooled +1.6 ± 4.2, confirmation −0.5 ± 5.9 | Not adopted (Oct 31) |
| N2 | Differential test of the search model against Showdown (Gen 3 and Gen 2 OU) | 2,000 Gen 3 battles and 500 Gen 2 battles: 0 mismatches over about 205,000 transitions. Showdown has no R1–R8 | Kept as a check |
| N3 | Loss mining of 2,000 Phase 2 games | Win rate falls with departures from Greedy (54.3%, 48.1%, 40.4%, 33.8% by quartile). Correlational. A controlled test (search off in turns 20–39) scored −6.1 ± 5.5 | Midgame search helps; not a lever |
| N4 | Damage-based inference of the opponent's spread and item (`damage_infer.py`, `hit_log.py`) | Screen (pairs 0–199, vs split): −4.1 ± 5.9 | Not adopted; code kept, off |
| N5 | Learned rollout policy (distilled opponent model; `rollout_student.py`) | −3.6 ± 6.6; slower (0.57 s vs 0.35 s per decision) | Not adopted; code kept, off |
| N6 | Outcome-trained team selection (the deferred C4b) | Not built | Deferred |
| N7 | Information gathering in the search objective | Not built. The ceiling (below) puts the whole hidden-information gain near +3 | Not built |
| I1 | Kakuna-taught move prior (`student_policy.py`) | Candidates −2.6 ± 5.5, rollouts −6.5 ± 5.9, both −5.5 ± 5.5 | Dropped |
| I2 | Kakuna's critic as a leaf oracle (AUC: critic 0.824, V network 0.842, HP rule 0.791) | Not better than the V network already in use | Dropped (Oct 26) |
| I3 | AlphaZero-style loop (search visit counts as training targets) | Not started | Needs a stable teacher first |
| I4 | Faster search | Rollouts 4: −8.2 ± 6.0; rollouts 16: +0.0 ± 6.2 (vs 8). More search adds nothing | Not worth building for strength |
| I5 | Equilibrium root (Nash over replies; `root_game=nash`) | Screen nash2 +2.8 ± 5.7 vs base; confirmation (pairs 200–399) −1.4 ± 6.0; pooled +0.8 ± 4.1 vs base | Not adopted; code kept, off |
| I6 | Exploiter agents | Not started | Open |
| I7 | Team builder on search-piloted games | Not started; depends on N6 | Open |
| L9 | Kakuna's critic distilled into V2 (`l9_distill.py`) | −2.2 ± 6.3 vs split | Not adopted |
| L10 | Policy prior distilled from the search (`l10_prior.py`) | −1.1 ± 5.6 vs split | Not adopted |

**Ceiling diagnostics (Oct 25).** Each asks what one change could gain, using an oracle or a control.

| Diagnostic | Result | Reading |
|---|---|---|
| Perfect hidden information, pairs 0–199 | +6.2 ± 6.0 | Early signal |
| Same, fresh pairs 2800–3199 (385 complete pairs) | +1.4 ± 4.3 | Did not replicate |
| Same, combined (585 pairs) | +3.0 ± 3.5 (lower bound −0.5) | The ceiling is modest |
| Rule-blind opponent model (no rule vector) | −0.1 ± 5.8 | Closed |
| Learned model at every rollout step | −4.5 ± 8.3, about 2.2 times slower | Not pursued |
| Control variate (pre-game team-strength gap) | Explained 0.0–1.5% of pair variance | Null; kept as an analysis option |

Because even perfect information is worth about +3 on fresh pairs, the hidden-information ideas (N4, N7) were stopped.

### 11. Phase 3: the freeze gate and the Oct 31 decision tests

The Phase 3 rule: freeze the bot only if T-C ≥ 40% and T-D ≥ 50% on 400-pair confirmations. Phase 4 measured T-C 35.7% and
T-D 46.6% (split spec), so the gate is not met, and the freeze is a decision for the user.

On Oct 31, two candidate changes to the frozen bot were tested on the v2 random-rules block, pairs 0–399, against the V100k-only
frozen spec (baseline 43.0% ± 3.4 over 798 games):

| Candidate | Screen (0–199) | Confirmation (200–399) | Pooled 400 pairs | Decision |
|---|---|---|---|---|
| Drop forced rollout switches (`rollout_switches=all`) | +4.0 ± 5.9 | −3.5 ± 6.2 | +0.2 ± 4.3 | Not adopted; forced kept |
| Median root aggregation (`root_agg=median`) | +3.6 ± 5.9 | −0.5 ± 5.9 | +1.6 ± 4.2 | Not adopted |

The seeded Kakuna sampler gave 20 of 20 identical games on a repeat run, so these tests are reproducible.

### 12. Phase 4: the final evaluation (post-fix)

Phase 4 ran on PACE after the fixes (report Oct 31). It used the split spec, because `FINAL_SPEC` in
`scripts/phase4_final.sh` was still set to it. Paired differences, 400 pairs unless noted, with pre-fix values in brackets:

| Condition | Final bot | Baseline | Difference | Pre-fix |
|---|---|---|---|---|
| Kakuna, mirrored, fixed | 35.7% | 25.3% | +10.4 ± 4.0 | +10.1 |
| Kakuna, mirrored, v1 | 46.6% | 35.9% | +10.8 ± 4.5 | +13.8 |
| Kakuna, mirrored, v2 | 46.4% | 36.9% | +9.5 ± 4.0 | +15.8 |
| Own teams, fixed (random-team control) | 30.4% | 17.8% | +12.6 ± 4.1 | +13.6 |
| Own teams, v1 (random-team control) | 49.4% | 31.5% | +17.9 ± 4.6 | +16.1 |
| Held-out MediumIL, own teams, fixed / v1 (200 pairs) | 54.1% / 77.4% | — | — | 57.6% / 81.5% |
| Held-out Alakazam, own teams, fixed / v1 (200 pairs) | 40.4% / 56.2% | — | — | 38.6% / 56.4% |

**Engine, against heuristics (200 pairs; original bot → final bot):**

| Opponent | Fixed | v1 random | v2 random |
|---|---|---|---|
| Greedy | 88.6% → 82.1% (−6.5) | 71.4% → 67.9% (−3.5) | 73.2% → 68.4% (−4.9) |
| MaxDamage | 68.9% → 90.6% (+21.7) | 60.6% → 73.4% (+12.8) | 60.0% → 73.4% (+13.4) |

The v2 Greedy difference is −4.9 from the unrounded values (68.38% vs 73.25%); the rounded table gives −4.8.

**Caveats.**

- **Greedy regression.** Against Greedy, the final bot is 3.5 to 6.5 points below the original. The intermediate steps of the
  ablation ladder (forced, belief, human; `pace/greedy_ablation.slurm`) are not in the repository, so the ladder cannot be
  completed locally. Which change causes the drop is not established.
- **Façade fidelity.** Step 4.0c, GymLeader vs Grunt, 200 battles (1,000 games per side), after the fixes: real Showdown
  46.0 / 51.3 / 2.7% vs the façade 45.0 / 51.9 / 3.1%; chi-square p = 0.81. So the façade does not handicap Metamon's agents
  detectably in this comparison.
- **Phase 4 used the split spec.** The V100k-only frozen spec has not been through Phase 4. The Oct 31 test shows they are the same
  within noise (0.0 ± 4.1), but the numbers should be rerun before they are quoted for the frozen bot.

### 13. Engineering incidents, and the fixes that changed results

- **Broken search file (Oct 25).** A half-applied edit to `battle_bot/search.py` caused an `IndentationError` and removed two
  lines in `learned_model`. Every battle on PACE failed while the bot loaded. The first forced-rule screen and the first priv run
  were invalid. The file was restored and tested, and the screens were rerun.
- **Priv stall (Oct 25).** A rerun of the hidden-information test stalled at about half its games for about 50 minutes, with almost no
  CPU in use. Four tasks gave up on some games, so 385 of 400 fresh pairs are complete. The cause is unknown.
- **Time limits.** A 1-hour limit killed the first priv run before it wrote output, because results are merged only at the end.
  Use time limits of 2 to 4 hours.
- **Non-reproducible Kakuna runs (Oct 31).** Identical settings gave 12 of 20 identical games on the Mac. The fix was a seeded
  sampler (`client_seed` in `scripts/kakuna_shards.py`, and seeding in `scripts/metamon_client.py`): 20 of 20 identical, on the Mac
  and in a PACE repeat. Phase 1–4 Kakuna runs predate the fix: their noise estimates are valid, but the runs cannot be repeated exactly.
- **`observe()` leak (Oct 30).** The engine's public view showed a foe's typed Hidden Power and the status of a fainted Pokémon.
  Fixed (decided by the user, "fix both"); the golden fixture was regenerated (10 of 80 seeded games changed). Greedy's type estimates
  had used the leak, so every result built on the old observe changed. All PACE and fidelity numbers were rerun.
- **Protocol and bot-client fixes (Oct 30).** The façade's protocol lacked boosts from Intimidate on switch-in and volatiles gained
  after a switch (Leech Seed right after a switch was never announced). The real-Showdown bot client had a Choice-lock bug, a forced
  switch bug, a fainted-active slot bug and a PP bug. After the fixes, 10 battles (283 decisions) match the façade exactly.
- **PACE reruns reproduced old numbers.** The Phase 4 driver skips any run whose output exists, so the first rerun after the fixes
  reproduced pre-fix numbers. The old outputs were moved aside before the real rerun.
- **Array dependency.** A dependency on a whole job array waits for every task, so training would have waited for the slowest baseline
  task. Training now depends on the first task only.
- **Rounding.** The v2 Greedy ablation difference was recorded as −4.8 from rounded values; the unrounded value is −4.9.
- **Engine check against Showdown (Oct 31).** A fresh differential run (3,000 Gen 3, 1,000 Gen 2 and 1,000 Gen 1 battles,
  seed 31,102,026; about 416,000 transitions) found one engine difference: in Gen 1–2, a move's secondary effect, including
  Ancient Power's self boost, must not apply once the target has fainted. Fixed in `engine/battle.py` (the roll is still made,
  so seeded benchmark games are unchanged); regression test in `tests/test_showdown_parity_gen12.py`. After the fix, the only
  differences left are speed ties, which the two simulators shuffle differently.
- **Illegal random sets (Oct 31).** Showdown's validator rejected 16% of our Gen 3 team pairs and 30% of Gen 2 pairs (rejected
  draws over all draws): the generator could draw move combinations no real Pokémon can have (egg-move chains, event-only moves,
  incompatible pairs, Sketch bans; for example Tyranitar with Dragon Dance and Pursuit). The engine plays them without error, but a
  real server refuses them. Fix: `data/gen<N>/illegal_move_combos.json`, built from Showdown's own validator by
  `scripts/build_learnset_combos.py`, now covers every pair of each species' whole learnset pool plus sets with two or more egg or
  event moves. Random sets, the Heuristic builder, the metagame sampler and the team model's candidates all respect it, and the
  check is on by default (`RARECANDY_SHOWDOWN_LEARNSETS=0` restores the legacy draw; only the engine golden test uses that).
  Verification (`scripts/check_team_legality.py`, Oct 31): 300 teams from each builder in gens 1–3 (plus 30 from the team model)
  were all accepted by Showdown; 60,000 random move sets drawn straight from the learnset pools found no gap between our table
  and Showdown; the Showdown differential shows 0 rejected team pairs in 2,000 Gen 3, 1,000 Gen 2 and 1,000 Gen 1 battles.

### 14. Inventory: adopted, dropped, and not built

**Kept in the frozen bot:** opponent-type belief with the learned model `opp_v2.pt`; the `sharp` search over guessed worlds with
Greedy's top 6 candidates; forced rollout switches (S1); the V100k leaf scorer above `v_at = 0.8`, with the HP rule below it;
the team model and rule-blind repair for own-team mode; rule-aware features and the rule vector; the engine and protocol fixes;
parallel façade shards and the seeded Kakuna sampler.

**Adopted, then dropped:** the split leaf scorer (V2 for non-Greedy beliefs; Oct 26 to Oct 31).

**Tried, not adopted (see sections 1–10 for numbers):** the policy network and PPO; search distillation and the learned judge;
Phase D RL on the bot's own games; the V2 value network as a leaf; round-2 expert iteration; the L1–L5 search levers; set inference
(L1, B1); metagame team selection (C4a); opponent-model variants (temperature, v5, student, ε-Greedy); wider candidate sets; R1–R8
later-generation rules; `protect_rule`; root aggregation (N1, including the Oct 31 median test); dropping forced switches (Oct 31);
damage-based spread inference (N4); a learned rollout policy (N5); the Nash root (I5); the Kakuna-taught move prior (I1); the Kakuna
critic as a leaf (I2); the distilled critic (L9); the policy prior (L10); the search budget (I4, more rollouts or fewer).

**Not built:** N6 (outcome-trained team selection), N7 (information gathering), I3 (AlphaZero-style loop), I6 (exploiter agents),
I7 (team builder on search-piloted games; tested as idea 4 and closed, see section 6), more later-generation rules (2C.5), Gen 4 support, R9 (Terastallization-like types) and
R10 (new moves or items), set inference retrained on real teams, the team model retrained on outcomes (idea 4 closed without a gain), and real-Showdown matchups
for our bot against Kakuna or Greedy (the bot client has been checked only against RandomPlayer, 19 of 20 wins).

**Human replay data for a learned prior (idea 1, Nov 2).** Stage 1 (`battle_bot/replays.py`) indexes gen 3 OU replays on
Pokémon Showdown by rating, downloads their logs, and extracts every decision: each side's move, voluntary switch, or forced
switch (after a faint), with the active Pokémon on both sides. A drag (Roar or Whirlwind) changes the field but is not a
choice, so it is not a decision. Games rated 1400 or higher (about one in five gen 3 OU games on the site; the median rated
game is 1252) give 1,001 games downloaded, 994 parsed (seven logs have no turns), 991 with a winner, and about 70 decisions a
game. Move and species names were checked against the engine's gen 3 data.

Stage 2 (`battle_bot/replay_state.py`) rebuilds the public state before each decision, for both sides, using the public-only
choice (option A): HP percent, status, boosts, volatile statuses, revealed moves, ability and item, the side conditions, the
weather and the team size. Anything the log does not show stays unknown, for the human's side as for the other. The shape
follows the foe view in `engine/observe.py`. A single walker produces both the decisions and the states, and a test confirms
the two passes agree on all 994 games. Replays have no team list (no `|poke|` lines in any of the 1,001 logs), so the
human's own team is as hidden in the replay as the opponent's; option A treats the two sides the same way.

Masking (decided Nov 2). The prior sees both sides exactly as a player sees them in a replay, at training and at play time.
`battle_bot/public_view.py` builds that view from an engine `Battle`: only the Pokémon that have been sent out, their HP percent,
status and (for the active one) boosts and volatiles, the moves used so far, and the ability and item once revealed. Benched
boosts, unused moves and unrevealed items are absent. Search still runs on the full battle; only the prior's input is masked.
The layout and the names match the replay states (Showdown ids), and a test checks the two have the same keys at each level.

Bugs found by the replay cross-check and fixed: (1) a voluntary switch followed by a faint-induced replacement in the same turn
lost its first switch, because the parser kept only one switch per side per turn; every switch event is now its own decision.
(2) A Roar or Whirlwind drag was counted as the target's choice; it changes the field but is not a decision, so it is excluded.
After the fix the parser and the state pass agree on all 994 games, every mover is alive, and no HP is out of range.

Coverage: our engine's gen 3 pool has 73 species and 113 moves, so 75% of the games are fully playable (every species and move
in them is in the pool), and 99.3% of the move decisions are. Not done yet: training the prior on these states, and deciding
how the bot uses it at play time (its own team is fully known to it, unlike the human's in the replay).

**Idea 1, the learned prior and value from human replays (Nov 2).** One network, two heads, trained on human gen 3 OU games
and used inside the search: the policy (`checkpoints/replay_prior_v1.pt`) ranks our candidate actions and plays our side in the
rollouts, and the value replaces the V100k leaf. Modules: `replays.py` (acquire and parse), `replay_state.py` (public state per
decision), `public_view.py` (the masked view, the only input the prior sees, at training and at play), `replay_prior.py` (the
network, the play-time classes `ReplayPrior` and `ReplayValue`) and `train_replay_prior.py`. The search dispatches on the
checkpoint's kind, so `search:...@prior=<ckpt>:<ckpt>` is the only change to a spec.

Data. The replay site lists only about 3,500 rated gen 3 OU games, so the data is the Metamon raw-replay dataset (Hugging Face
`jakegrigsby/metamon-raw-replays`, the same protocol logs). It holds 246,287 gen 3 OU replays; 78,944 are rated 1200 or
higher. Parsed and masked: 79,938 games; 48,519 (61%) use only species and moves in our engine's pool, and those give
3,121,035 decisions (2.48M training, 0.32M validation, 0.33M test; split by game id). An earlier run on 1,001 games (rated
1400+) had no signal: the policy was below the frequency baseline and the value was at chance on test games. Size was the
limit, not the features.

Held-out test games (`runs/replay/train_v1.json`):

| | Replay prior | Baseline |
|---|---|---|
| Action top-1 (most frequent action for the active species) | 42.8% | 21.8% |
| Action log loss | 1.92 | 3.03 |
| Result accuracy (value head) | 65.1% | 50% |
| Result skill over a coin flip (temperature 1.5, fitted on validation) | +11.5% | — |

Training uses the same masked view as play; a test checks that hidden information (unsent Pokémon, unused moves, unrevealed
items) cannot change the prior's input. Smoke test: the candidate plays Kakuna in the harness with no engine errors.

Round 1 decision (Nov 3, Kakuna, kall, v2 rules, same pairs and seeds as the frozen bot): the candidate bundled all three uses of
the network (the prior's top 6 actions as extra candidates, the prior playing our side in the rollouts, and the replay value as
the leaf in place of V100k). Screen (pairs 0-199) -3.4 +- 6.1 points, confirmation (200-399) -4.9 +- 5.7, pooled -4.1 +- 4.2
over 400 pairs: **not adopted**. The frozen bot scored 43.4% on the screen (its earlier baseline: 43.0%), no engine errors in
either arm. No code bug was found (the prior plays only our side, Greedy stays the default, the value is on the search's scale).
The loss is in how the network was used: (1) the prior's most likely action imitates people and ignores damage, so it is a
weaker rollout continuation than Greedy (a learned rollout policy, N5, already lost 3.6 points); (2) the replay value sees only
the masked view, so it cannot count either side's unrevealed bench, and it was trained on human positions, not rollout ends,
while V100k sees the whole guessed world; (3) six extra candidates add chances to leave Greedy's move on noise (wider candidate
sets were not adopted). Round 2 tests the parts one at a time (`archive/cleanup_2026-11-29/pace/replay_prior_ablation.slurm`): the prior's top 2 or top 6 as
candidates only, with Greedy rollouts and the V100k leaf, and the replay value as the leaf alone.

Round 2 result (Kakuna, screen pairs 0-199, against the frozen bot's round 1 screen run): A (prior's top 2 as candidates)
+1.4 ± 5.8 points; B (top 6) -1.8 ± 6.0; C (replay value as the leaf only) +2.1 ± 5.9. No arm reached the +3 screen bar, so
none went to confirmation. **Decision (Nov 3): idea 1 dropped as a search component.** The prior and value stay in the repo
behind the `@prior=` spec option, default off, like the other dropped levers. The screen intervals are about ±6 points, so a
small real gain under +3 cannot be excluded; the rule asks for +3 on the screen, and none of the three arms showed it.

**Idea 3, the joint search over our next move (Nov 3).** `joint_k=k` (opt-in, off by default; the frozen bot is unchanged,
its tests pass) searches depth 3 as expectiminimax: for each root action and each opponent reply, our k best next moves are
scored, each against a sampled opponent reply, and the best is kept. The earlier joint variants were one step deep (L3's
weighted replies; I5's Nash root over replies). Cost: about 4x per decision (0.78 s against 0.20 s on this machine). Smoke test:
no engine errors. Decision run against the frozen bot (same pairs and seeds as round 1, `archive/cleanup_2026-11-29/pace/joint_search_eval.slurm`):
screen (pairs 0-199) -5.9 ± 6.2 points, confirmation (200-399) -4.5 ± 6.0, pooled -5.2 ± 4.3 over 400 pairs: **not adopted**
(the pooled interval lies entirely below zero). **Decision (Nov 3): idea 3 dropped.** The code stays behind `joint_k`, default
off. Looking further ahead in the search gave no gain; with I4 (more rollouts add nothing) the search's own budget is not the
limit.

Dropped levers keep their code behind opt-in switches (default off), so their tests still run. Removing that code is a separate change
to `search.py` and `adaptive.py`.

### 15. Final status of the four ideas (Nov 3)

The four ideas planned after the Phase 4 freeze (Nov 1–3) are all dropped. The frozen bot is unchanged; each new mechanism
stays in the code behind an opt-in switch, default off.

| Idea | What was tested | Result | Decision |
|---|---|---|---|
| 1. Learned prior and value from human replays | Trained on 79,938 gen 3 OU games (3.1M decisions, Metamon raw-replay dataset). Test imitation: top-1 42.8% (baseline 21.8%); value skill +11.5% | Bundled in the search: -4.1 ± 4.2 pooled. Parts one at a time (screen vs frozen): top-2 candidates +1.4 ± 5.8; top-6 -1.8 ± 6.0; replay value as leaf +2.1 ± 5.9. None reached +3 | Dropped (Nov 3) |
| 2. AlphaZero-style self-play with search-visit targets | Not built. Needs a stable teacher, and was planned to start from idea 1's network | Idea 1's network did not help the search; the earlier policy and PPO networks stayed at 44–49% against Greedy | Dropped before building (Nov 3) |
| 3. Joint-action search (depth 3) | Expectiminimax over our next move: `joint_k=3` | Screen -5.9 ± 6.2, confirmation -4.5 ± 6.0, pooled -5.2 ± 4.3; about 4 times slower | Dropped (Nov 3) |
| 4. Team selection on strong-pilot games | Team games with search, Heuristic, and Greedy-family pilots (60,000 games); a model trained on both data sets (v3) | v2 vs v1 -0.3 ± 2.6; v3 vs v1 +0.5 ± 2.4 (main configuration) | Dropped (Nov 2) |

**Data and model size.** More replay data improved the prior's imitation (1,001 games: no signal; 79,938 games: top-1 42.8%),
but none of the search tests improved, so imitation is not what the search needs. The value head overfits after about three
epochs, and the policy's validation loss flattens by about epoch 27, so the network is not capacity-limited. A bigger model is
not expected to help.

**Ceiling.** Perfect hidden information was worth +3.0 ± 3.5 on 585 pairs (lower bound -0.5), so the bot is near the ceiling of
its current design against this benchmark.

### 16. November round (Nov 1–29): the freeze, the real-server check, and what was closed

The round tested every planned idea against a re-measured baseline on the current code. None cleared its bar, so the
frozen bot is unchanged. The round's working plan was removed once this section was written.

**Freeze (Nov 23, user decision).** Frozen bot: `adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt`,
with no checkpoint changes. The gates are not met: 31.9 ± 1.6% against Kakuna on fixed rules (gate 40%) and 45.9 ± 1.7% on
random rules (gate 50%), both on 1,500 pairs. The 400-pair values are 30.9 ± 3.0% and 47.4 ± 3.3%.

**Real-server check (Nov 28).** The bot played on a real Showdown server (vendored node server, port 8000) with the same
paper teams as the façade (`paper_replays_rc`, standard Gen 3 OU, so fixed rules only), 200 battles per matchup:

| Matchup | Real Showdown | Façade | Chi-square (2x3) |
|---|---|---|---|
| Frozen vs Greedy | 81.5% (163–37), CI 75.5–86.3 | 75.0% (150–50), CI 68.6–80.5 | p 0.115 |
| Frozen vs Kakuna | 25.0% (50–150), CI 19.5–31.4 | 30.5% (61–139), CI 24.5–37.2 | p 0.219 |

There is no detectable platform difference at 200 battles. The Kakuna gap of 5.5 points is within noise; a 5-point gap would
need about 600 battles per side. The first real-server runs were invalid. The check found four bugs in the bridge's view of the
battle, now fixed in `bridge/bot_state.py`, `battle_bot/search.py` and `battle_bot/determinize.py`: Leech Seed's source, partial
and Mean Look trap sources, substitute HP, and the PP of moves Showdown leaves out. The real-server numbers above are the ones to report.

**Closed this round** (each against its bar set in advance; the code stays in the repository behind opt-in switches, off by default):

| Idea | Result | Decision |
|---|---|---|
| A1: Greedy values long-term moves | +0.3 ± 2.1 fixed, −0.2 ± 2.2 random (1,500 pairs, bar +3) | Fails |
| A2: priced position score at the leaves | Offline log-loss gain +0.008, CI [−0.020, +0.037]; no game screen | Fails the offline gate |
| A3: perfect-information ceiling | +7.8 ± 2.1 (1,500 pairs) | Ceiling only |
| A3: hidden-team library (human-replay teams) | −0.7 ± 2.1 (lower bound −2.8) | Fails |
| A4: replay value as the leaf, no `v_at` gate | −5.8 ± 2.0 fixed, −9.7 ± 2.2 random | Clearly harmful; the gate stays at 0.8 |
| R1: `category_rule=by_move` | +0.6 ± 2.1 (1,500 pairs) | Fails |
| Opponent model `opp_v3` vs `opp_v2` | +0.3 ± 2.0 fixed, −0.4 ± 2.1 random | Tie; `opp_v2` stays |
| Value network vs HP-rule leaf | +0.2 ± 2.0 fixed, +0.5 ± 2.1 random (1,500 pairs) | Not significant; kept |
| Item B: replay-trained model predicts Kakuna's moves | Worse than `opp_v2`: d = −0.278 ± 0.019 per game (34,369 decisions) | Fails the offline gate |
| I3: distilled search policy, alone | 28.4% ± 4.0 against the frozen search (parity 50%) | Fails |
| I3: distilled policy as the search's candidate prior | 48.6% ± 2.0 over 800 pairs (bar 53%, lower bound above 50%) | Fails; I3 closed |
| I6: exploiter trained against the frozen bot | Held-out win rate fell from 27.8% to 19.3% over 20 updates | Fails; about 5% of training games were won |
| I7 team builder and N6 outcome-trained teams | Covered by the team-selection test (idea 4) | Closed |
| N7 information gathering | Closed with the hidden-information work | Closed |
| Ability traps (Arena Trap, Magnet Pull, Shadow Tag) | Already implemented and tested in the engine | No change |

**Open at the close of the round.** Item C (Gen 4 and 9 support) matters only if the ladder is a goal. The bot's belief does not
know a foe's trapping ability until it is revealed (small, not measured). The Showdown reference copy `data/raw/showdown` is
pinned at 2ddfa04, which predates the gen 2 toxic rule the test follows (upstream 567c1ce); refreshing it changes 20 files,
Gen 3 included. The full suite has 1,356 tests (1,353 pass, 3 skipped); `tests/showdown_differential` is not run.

**Cleanup (Nov 29).** Invalid real-server runs, smoke runs of the closed experiments, the raw self-play records, the team v2 and
v3 checkpoints, and the job files of finished or closed experiments were moved to `archive/cleanup_2026-11-29/`, not deleted.
Kept: the valid real-server results (`runs/realserver`, `runs/facade_matched`), the item B records (`runs/itemb_records`), the
self-play policy and its evaluation (`runs/selfplay`), the I6 pilot (`runs/exploit_pilot`), and the jobs still referenced by the
code (`pace/recheck.slurm`, `pace/phase4_final.slurm`, `pace/decision_tests.slurm`, `pace/greedy_ablation.slurm`, `pace/engine_frozen.slurm`,
`pace/phase2_baseline.slurm`). `checkpoints/v2_p2.pt` stays in the repository, since the Phase 4 numbers need it. `data/probe` holds
pre-fix records that several scripts still use as their default output folder, so it was left in place.

### Reproduce

Commands are run from the repo root. Outputs go under `runs/` (kept results) and `checkpoints/` (kept models).

```
# Mac environment (one shard); PACE uses scripts/env.sh
source scripts/env_mac.sh

# unit tests (the Showdown differential harness needs its own checkout)
python -m pytest -q --ignore=tests/showdown_differential

# Phase 4: final evaluation, resumable; print the tables
bash scripts/phase4_final.sh
bash scripts/phase4_final.sh report

# decision tests (PACE job, then the report)
sbatch pace/decision_tests.slurm
python scripts/decision_report.py

# V100k: data, rows, afterstates, training (CPU, ~70 min)
python -m battle_bot.collect_rl --summary data/rl/v1
python -m battle_bot.rl_dataset --records data/rl/v1 --out data/rl/v1_enc --workers 10
python -m battle_bot.afterstates --records data/rl/v1 --out data/rl/v1_aft23 --depths 2,3 --workers 10
python -m battle_bot.train_vq --data data/rl/v1_enc --afterstates data/rl/v1_aft23 --select as_regret --label-batch 32 --lr 3e-4 --dropout 0.3 --weight-decay 0.01 --id-dropout 0.3 --w-z 0.3 --mech nobench --curve 0.25,0.5,1 --out checkpoints/vq100k.pt

# head-to-head of the frozen spec against the original bot (same spec strings as scripts/phase4_final.sh)
python -m battle_bot.h2h --a "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt" --b "search:sharp:checkpoints/vq100k.pt" --pairs 400 --rule-set v2 --workers 10 --seed 7691000 --json runs/h2h_frozen.json

# opponent-set inference and the analyzer comparison
python -m battle_bot.infer_data --records data/rl/v1 --out data/inf/v1 --workers 10
python -m battle_bot.train_infer --data data/inf/v1 data/inf/ou --out checkpoints/infer_v1.pt --json runs/5_inference/infer_v1.json

# team model: data, training, evaluation
python -m battle_bot.team_data --games 200000 --workers 10 --out data/team/v1
python -m battle_bot.train_team --data data/team/v1 --out checkpoints/team_v1.pt --json runs/team/train_v1.json
python -m battle_bot.team_eval --model checkpoints/team_v1.pt --arms model,heuristic,random --games 400 --workers 10 --json runs/team/eval_heur.json
```

### Known issues

| Item | Detail |
|---|---|
| Phase 4 spec | The numbers above used the split spec. Rerun for the V100k-only spec before quoting them. `FINAL_SPEC` in `scripts/phase4_final.sh` still points at the split (kept so the numbers reproduce). |
| Greedy ablation | Intermediate steps (forced, belief, human) are not in `runs/phase4/`; only the original and final rungs are available. |
| `checkpoints/infer_v1.pt` vs `infer_v1_rerun.pt` | The Oct 30 rerun (after the fixes) is `checkpoints/infer_v1_rerun.pt`; the tracked `infer_v1.pt` is from Oct 23. The set-inference model is not in the frozen bot. Confirm which file is wanted before deleting either. |
| `v_at` | An earlier plan said 0.6; the code default is 0.8, and the frozen spec does not set it. This README uses 0.8. |
| T-C and T-D recorded values | The 31.5–32.1% and 45.8% figures come from earlier runs. Recomputed: 29.8% (400 pairs, k0) and 46.1% (400 pairs, kall). Use the recomputed values for new comparisons. |
| Earlier "targets met" | The Oct 25 README marked Greedy and MaxDamage targets as met (81.8–91.8%). After the observe fix, the random-rules scores are 68–73%. |
| Split decision history | Recorded as "not adopted" (Oct 25) and "adopted" (Oct 26); dropped Oct 31. See section 9. |
| Shared test pairs | Pairs 0–199 were used for the V2 log-loss test and for the screens. V2 was not selected on them, but the evaluation is not fully independent. |
| Showdown-legal sets | Resolved Oct 31: the learnset check is on by default, so every team draw and every validated set is one Showdown accepts. Benchmarks run before this used the legacy draw (about 16% of Gen 3 team pairs had a refused set), so their numbers are not directly comparable with new ones. The engine golden test still pins the legacy draw (`RARECANDY_SHOWDOWN_LEARNSETS=0`), because it checks engine behaviour, not team draws. |
| PACE Showdown | Never opens port 8000 on PACE (works on the Mac). Shard runs do not need Showdown. |
| `bridge/README.md` numbers | The mirrored Gen 3 OU result (21.7%) and the Elo table come from an earlier configuration. Do not pair them with the current bot. |
| Kakuna under random rules | Kakuna wins about 54% of random-rules games against the frozen bot (46% for us). |

### Where things are

- `runs/`: kept results. `runs/phase4/` (final evaluation), `runs/bench/` (per-game Kakuna results, `kakuna_vs_b_*.jsonl`),
  `runs/post_observe/` (post-fix decision tests), `runs/phase2/` (V2 configurations and loss-mining summaries), `runs/fidelity/` and
  `runs/metamon/` (façade fidelity), `runs/team/`, `runs/botcheck/`, `runs/round2/`, `runs/phase1/`.
- `archive/cleanup_2026-11-29/` (gitignored): the Nov 29 cleanup (see section 16).
- `archive/` (gitignored): the old research plan (`archive/docs/RESEARCH_PLAN.md`), the README from before the cleanup
  (`archive/docs/README_pre_cleanup.md`), superseded run folders (decision logs, scratch shards, and the earlier stage folders),
  finished PACE job files and logs, one-off scripts, and an old checkpoint.
- `pace/` (gitignored): the PACE job files for the current runs (Phase 4, decision tests, Greedy ablation, Phase 2 baseline).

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
* Smogon [Gen 3] OU clauses (`data/gen3/format.json`): Species, Sleep, Evasion, OHKO,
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
  in the Reproduce section above (`command.md` no longer exists).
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