# Showdown parity tooling

Checks that this engine plays gen 1-3 singles exactly like Pokémon Showdown (the official simulator and team
validator), pinned in `setup.sh` to Showdown master `567c1ce` (5 Nov 2026; the work before that used `3661ce4`, still
buildable with `SHOWDOWN_COMMIT=3661ce40bf9001d185ce078b8920e12304204609`):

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

Results against the earlier pin `3661ce4` (commit `954430c`; seed 20261003; "match" = every decision of every
battle):

| Pass | gen3ou | gen2ou | gen1ou | Ubers (gen 3 / 2 / 1) |
|---|---|---|---|---|
| quantile + strict, random policy, ids 0- | 3,000 / 3,000 | 1,500 / 1,500 | 2,000 / 2,000 | |
| labeled + strict + observe, random policy, ids 0- | 3,000 / 3,000 | 1,500 / 1,500 | 2,000 / 2,000 | |
| labeled + strict + observe, mixed policies, coverage 0.5, ids 1,100,000- | 2,000 / 2,000 ¹ | 1,499 / 1,500 ² | 1,500 / 1,500 | 500 / 500 each |
| long games (setup policy, to the turn-1000 tie), ids 1,200,000- | 150 / 150 | 149 / 150 ² | 150 / 150 | |

¹ after the last fixes (5 cases were a log-reader gap for `-activate|…|item: Focus Band`, 1 the double-replacement
order). ² open at the time: gen2ou cases 1100985 and 1200113 (an HP difference); both match against master.

Coverage-guided teams exercised every pool move, item, ability and species in every format. `data_diff.py`: 0
differences in gens 1-3. `mc.py`: all 12 native-RNG scenarios agree (N = 10,000 per simulator, chi-square p 0.09-0.99).
`tests/fixtures/showdown_traces/`: 289 recorded Showdown-verified battles (6 formats, 12 of them past turn 100).

### Moving to Showdown master `567c1ce` (121 commits later)

The new pin still matched the static data exactly, but two upstream changes moved gen 1-3 behaviour: "Overhaul
'SwitchIn' event for Gens 3 and 4" (#11185) and "Gens 3-4: fix knocked off item implementation" (#12374). The engine
follows them (regression tests updated or added, the pinned-era ones rewritten):

| Upstream change | Engine now |
|---|---|
| gen 1-2 Toxic becomes poison at switch-out (was switch-in), silently | converts on switch-out; the opponent still sees "tox" until the next switch-in / damage line (`observe()`) |
| gen 3 Sleep Talk turns are given back at switch-out (was switch-in) | same |
| entry hazards act during the switch itself, before the next Pokémon switches in; gen 3 weather abilities start right after them (after turn 0) | `Battle._enter` |
| the newcomers' entry effects run as one SwitchIn event, sorted by priority (weather on turn 0, Intimidate, Trace, the rest) then by a Speed order drawn once | `Battle._run_switch_in_effects`; the battle-start insertion order of the previous section is gone |
| gen 3: a replacement that dies to Spikes cancels the other newcomers' entry effects; only its side chooses again while the other side's replacement stays queued | `Battle._queued_switches` |
| Roar / Whirlwind run the dragged-in Pokémon's entry at once | no more deferred entries |
| gen 2: a Pursuit KO is resolved without a win check, so the switch (and its entry burn damage) completes before the battle ends | the earlier gen 2 fix is reversed |
| a Pursuit KO is resolved before SwitchOut: Natural Cure says nothing | no reveal |
| gen 3: a knocked-off Pokémon can steal an item with Thief, and loses it (silently) on its next switch-in | same; `Pokemon.stale_item` keeps the opponent's view |
| `getMoves`: in singles an Imprison seal (a hidden disable) counts as usable, so the request offers the sealed move; choosing it with nothing else usable becomes Struggle | same (`Battle._sealed_only`) |

Found while checking against master, not upstream changes (each has a regression test with its case id):

| Found by | Difference (engine before the fix) |
|---|---|
| wide | Imprison treats every typed Hidden Power as the one move `hiddenpower` (success check, sealing, failing) |
| wide | gen 1 Wrap restarts the target's 2-turn trap on every hit, the last one included |
| observe | a stat drop is capped before the TryBoost event: Intimidate on a Clear Body Pokémon already at -6 Attack is a 0 drop, so Clear Body stays silent (and unrevealed); Keen Eye, like Clear Body, says nothing against a move with secondaries |
| wide | gen 2 Present's heal fails against a Substitute: the heal sets `infiltrates`, which the gen 2-4 Substitutes never check |
| long | gen 2 has no Update after a single hit: a Miracle Berry stolen with Thief is eaten at the end of the action, after the after-move poison damage |

Results against master `567c1ce` with the final engine (seed 20261003; "match" = every decision of every battle):

| Pass | gen3ou | gen2ou | gen1ou | Ubers (gen 3 / 2 / 1) |
|---|---|---|---|---|
| quantile + strict, random policy, ids 0- | 3,000 / 3,000 ¹ | 1,500 / 1,500 | 2,000 / 2,000 ¹ | |
| labeled + strict + observe, random policy, ids 0- | 3,000 / 3,000 | 1,500 / 1,500 | 2,000 / 2,000 ¹ | |
| labeled + strict + observe, mixed policies, coverage 0.5, ids 1,700,000- | 2,000 / 2,000 | 1,500 / 1,500 | 1,500 / 1,500 ¹ | 500 / 500 each (gen 1 ¹) |
| long games (setup policy, to the turn-1000 tie), ids 1,800,000- | 150 / 150 | 150 / 150 | 150 / 150 ¹ | |

¹ run just before the last three fixes in the table above, which cannot change them: gen 1 has no items or abilities
and its stat changes take their own path, and a gen 3 run without `--observe` does not compare ability reveals. The
first master pass found exactly those three cases (gen3ou 1701359, gen2ou 1700620, long gen2ou 1800063); the other
gen 2 / gen 3 rows were re-run after the fixes. The two cases left open against `3661ce4` (gen2ou 1100985 and 1200113)
match against master.

Coverage-guided teams again exercised every pool move, item, ability and species in every format. `data_diff.py`: 0
differences in gens 1-3. `mc.py`: all 12 scenarios agree (N = 10,000 per simulator, chi-square p 0.003-0.77; the
lowest, gen2_icebeam, gives p 0.09 at N = 40,000). `tests/fixtures/showdown_traces/`: 267 recorded Showdown-verified
battles (6 formats, 12 of them past turn 100), recorded against master.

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
