# Showdown parity tooling

Checks that this engine plays gen 1-3 singles exactly like Pokémon Showdown (pinned commit `3661ce4`, the official
simulator and team validator):

| Tool | What it checks | Needs Node |
|---|---|---|
| `run.py` | the same battles in both simulators, compared after every decision (state, timers, legal actions, what each player sees) | yes |
| `data_diff.py` | species, move, item, ability and type-chart data against Showdown's per-generation dex | yes |
| `mc.py` | outcome distributions with each simulator's own RNG (crit and effect chances, rolls, durations) | yes |
| `tests/test_showdown_traces.py` | replays recorded Showdown-verified battles in the engine alone | no (plain pytest) |
| `tests/test_showdown_live.py` | a short live `run.py` pass per format (`showdown` marker) | yes |

Everything runs in the Docker image (Node 22, a Python venv with pytest, Showdown built at the pinned commit), so
nothing is installed or executed on the host. The repository is mounted read-only; results go to `runs/parity/`
(`/out` inside the container):

```sh
bash scripts/parity_docker.sh build                                     # once
bash scripts/parity_docker.sh test                                      # engine + parity tests (traces, live smoke)
bash scripts/parity_docker.sh diff --strict --rng labeled --observe --count 1000 --out /out/gen3.jsonl
bash scripts/parity_docker.sh diff --strict --rng labeled --observe --policy mix --coverage 0.5 --format gen2ubers
bash scripts/parity_docker.sh diff --strict --rng labeled --replay 17   # one case with both logs
bash scripts/parity_docker.sh run python tests/showdown_differential/summarize.py /out/gen3.jsonl
bash scripts/parity_docker.sh run python tests/showdown_differential/data_diff.py
bash scripts/parity_docker.sh run python tests/showdown_differential/mc.py -n 10000
SHOWDOWN_COMMIT=<sha> bash scripts/parity_docker.sh build               # another Showdown version, own image tag
```

Without Docker (Node >= 22 on the host): `bash tests/showdown_differential/setup.sh` once, then the same scripts with
`python3`. `--showdown DIR` (or `SHOWDOWN_DIR`) points at another built checkout.

## How `run.py` works

* **Teams** come from the repository's usage-based `random_team` for the chosen format (`gen{1,2,3}ou`,
  `gen{1,2,3}ubers`) and must pass Showdown's validator; rejected pairs are redrawn and counted. Hidden Power IVs /
  DVs are normalised to Showdown's tables. `--coverage P` records which pool moves, items, abilities and species were
  actually used in battle and, with probability P per case, builds one team member around the least-covered entry
  (still validated by both validators); the run prints the coverage.
* **Choices** come from a seeded policy over the legal actions, which must agree first (`--policy random`, `greedy`,
  `maxdamage`, `setup` - status moves three times out of four - or `mix`, a policy per side per case). A choice
  Showdown rejects (an Imprison-sealed move it keeps selectable) is re-picked in both.
* **Random draws** are pinned the same way in both simulators, so a crit, miss, proc, roll or speed-tie shuffle is the
  same *semantic* draw in both, whatever the number of RNG calls (`--rng`):
  * `quantile` (the original mode): every draw of a case returns one fixed value (quantiles 0.02 … 0.99). Simple, but
    the draws of a battle are perfectly correlated (a crit always comes with every secondary effect) and 9 of the 16
    damage rolls and the 4-hit outcome never occur.
  * `labeled`: each draw gets `hash(case, turn, purpose)`. The purpose (`accuracy`, `crit`, `damage_roll`,
    `secondary`, `speed_tie`, `fx:par:BeforeMove`, `encore:duration`, …) is read from the call stack: the engine's
    function names (`run.py` `ENGINE_LABELS`) and Showdown's core functions or the running effect and event
    (`bridge.js` `CORE` / `sdLabel`). Draws for different purposes are independent, every outcome is reachable, and
    the value does not depend on how many draws came before (Showdown rolls Quick Claw every gen 2-3 turn and a
    gender for gender-less sets; the engine skips draws whose result is certain). The run prints the purposes each
    side drew (one side only = the label maps disagree, or a roll that decides nothing) and the outcome coverage.
* **After every decision** the harness compares every Pokémon's HP / max HP / status / stats / boosts / ability /
  item / PP / Substitute HP, the active Pokémon, weather, Spikes layers, Reflect / Light Screen / Wish, both sides'
  legal actions and the result, and:
  * `--strict`: every volatile, status, side and slot condition with its `duration` / `time` / `stage` / `counter` /
    `hp` / `move` / `layers`, weather turns, the turn number, the last move the mechanics read (gen 3 `lastMove`,
    gen 2 `lastMoveEncore`) and gen 1 modified stats. Representation-only differences are normalised in one place in
    `run.py`, each with its reason (Showdown's one-turn markers and bookkeeping volatiles in `SHOWDOWN_EXTRA_OK` are
    excused only when the engine lacks them).
  * `--observe`: what each player knows about the opponent - species seen, HP as shown, status, stat stages, moves
    used, item and ability once named - read from that player's copy of Showdown's log (`observe_view.py`, which
    follows Showdown's client: `[from] ability:` belongs to the `[of]` Pokémon on `-damage` / `-status` /
    `-weather` / boosts, to the subject elsewhere) against the engine's `observe()`.
* `--max-turns N` stops a matched case at turn N (default 100; 1001 plays to Showdown's turn-1000 tie).
* `--record FILE.json.gz` saves every matched case as a trace (teams, choices, a hash of the engine's compared state at
  each decision) for `tests/test_showdown_traces.py`; `--teams-from OUT_JSONL --replay ID` replays a `--coverage`
  case exactly from its recorded teams. `scripts/parity_docker.sh` fixes `PYTHONHASHSEED`, so policies (which iterate
  over sets) and replays are reproducible.

`bridge.js` is the Node side (JSON lines on stdin/stdout; also `eval`, `labels`, `label_examples`, `dex` and `mc`).

## Results

### Earlier passes

The first audit (10,000 gen3ou) and the first differential runs (10,000 gen3ou, 1,500 gen2ou, 2,000 gen1ou in quantile
mode) are described in the top-level README; their regressions are in `tests/test_showdown_parity.py`,
`test_showdown_parity_regressions.py` and `test_showdown_parity_gen12.py`.

### November 2026 passes

Re-running the earlier table with the current code found 4 divergences (gen3ou 1984 and 3591, gen2ou 171 and 229);
the stricter comparisons, independent draws, wider inputs and the observation check then found more. Every one is
fixed and has a regression test (case ids in the test docstrings):

| Found by | Difference (engine before the fix) |
|---|---|
| quantile | end-of-turn speed ties: Showdown's `speedSort` is a selection sort whose swaps reorder tied handlers before the shuffle (`engine.rng.speed_sort` ports it) |
| quantile | gen 2 Counter / Mirror Coat need the hit to be the attacker's `lastMove` |
| quantile | gen 2 Thief steals as a 100% secondary: no steal when Thief KOs, 255/256 roll |
| strict | gen 2 Sleep Talk leaves no last move, so Encore fails against it |
| strict | a failed Protect roll keeps the `stall` volatile until the residual |
| labeled | gen 2 Tri Attack (`statusRoll` from par / frz / brn on the hit, 51/256, a `brn` roll thaws even when the secondary fails); gen 3 order brn / par / frz; no effect in gen 1 |
| labeled | gen 1 a missed Wrap still cancels a recharge, and the recharge turn then runs Hyper Beam again |
| labeled | gen 1 Endless Battle Clause: a tie once everything left on both sides is frozen |
| labeled | no entry effects once the switch action's faints ended the battle |
| wide | status-cure berries (Lum, Chesto, Miracle, Mint) react at the end of the action, after a faint replacement (Showdown gen <= 4 `Update`) |
| wide | gen 1 the hit that breaks a Substitute ends a multi-hit move |
| wide | gen 1 partial trapping ends as a turn opens once either side has fainted or lost its half |
| wide | gen 2-3 a Ghost's Curse fails against a Substitute (no HP cost) |
| wide | gen 2 Rest through Sleep Talk keeps Nightmare |
| wide | gen 3 Truant's volatile stays until the residual |
| wide | gen 1 PP is 6 bits: a move forced at 0 PP underflows to 63 |
| data | gen 2 has no type immunity to burn, freeze or poison (except Poison types): Tri Attack burns Fire types |
| observe | the leads' entry effects at battle start are ordered by Showdown's `insertChoice` on a speed tie (`engine.rng.insert_order`) |
| observe | abilities are public only when Showdown names them: not Pressure (gen 3 tells only its owner), Levitate's Ground immunity, Clear Body against a move with secondaries, an Effect Spore sleep, a failed Synchronize or an Intimidate that did nothing; Natural Cure is (also on a Pursuit KO); a move called by Sleep Talk becomes known |

The gen 2 behaviours that need their own switch are preset-only rule fields (`PARITY_FIELD_KEYS` in
`engine/rules.py`: `counter_last_move`, `thief_secondary`, `sleep_talk_no_last_move`, `gen2_status_immunities`), kept
out of the rule vector, `Rules.sample` and the random-rules sweep, so recorded draws and checkpoints are unaffected.
The observation fixes change what `observe()` reveals (fewer abilities in gen 3), so bot inputs on the same games
change slightly.

Results with the final code (pinned `3661ce4`, seed 20261003; "match" = every decision of every battle):

| Pass | gen3ou | gen2ou | gen1ou | Ubers (gen 3 / 2 / 1) |
|---|---|---|---|---|
| quantile + strict, random policy, ids 0- | 3,000 / 3,000 | 1,500 / 1,500 | 2,000 / 2,000 | |
| labeled + strict + observe, random policy, ids 0- | 3,000 / 3,000 | 1,500 / 1,500 | 2,000 / 2,000 | |
| labeled + strict + observe, mixed policies, coverage 0.5, ids 1,100,000- | 2,000 / 2,000 ¹ | 1,499 / 1,500 ² | 1,500 / 1,500 | 500 / 500 each |
| long games (setup policy, to the turn-1000 tie), ids 1,200,000- | 150 / 150 | 149 / 150 ² | 150 / 150 | |

¹ after the last fixes (5 cases were a log-reader gap for `-activate|…|item: Focus Band`, 1 the double-replacement
order). ² open: gen2ou cases 1100985 and 1200113 (an HP difference), not yet investigated.

Coverage-guided teams exercised every pool move, item, ability and species in every format. `data_diff.py`: 0
differences in gens 1-3. `mc.py`: all 12 native-RNG scenarios agree (N = 10,000 per simulator, chi-square p 0.09-0.99).
`tests/fixtures/showdown_traces/`: 289 recorded Showdown-verified battles (6 formats, 12 of them past turn 100).

Interface-only differences the harness normalises: gen 1 shows a single "Fight" button while asleep / frozen /
partially trapped and hides a late Wrap lock ("maybeLocked"); the engine lists the actual choice. Showdown keeps
Imprison-sealed moves selectable and rejects them at choice time; the harness re-picks in that case.

## Re-recording the traces

After an intended engine change that `tests/test_showdown_traces.py` flags (check the case against Showdown first, with
the command in the failure message), re-record from the repository root:

```sh
mkdir -p runs/parity/traces
for f in gen3ou gen2ou gen1ou; do bash scripts/parity_docker.sh diff --strict --rng labeled --observe --policy mix \
  --coverage 0.5 --start 800000 --count 60 --format $f --record /out/traces/$f.json.gz; done
for f in gen3ubers gen2ubers gen1ubers; do bash scripts/parity_docker.sh diff --strict --rng labeled --observe \
  --policy mix --coverage 0.5 --start 800000 --count 25 --format $f --record /out/traces/$f.json.gz; done
for f in gen3ou gen2ou gen1ou; do bash scripts/parity_docker.sh diff --strict --rng labeled --observe --policy setup \
  --max-turns 1001 --start 900000 --count 4 --format $f --record /out/traces/${f}_long.json.gz; done
cp runs/parity/traces/*.json.gz tests/fixtures/showdown_traces/
```
