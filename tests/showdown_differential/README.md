# Showdown differential harness

Plays the same generated battles in this engine and in Pokémon Showdown (pinned commit `3661ce4`, the
official simulator and team validator) and stops each battle at the first compared difference.

Recommended: run everything in the Docker image (Node 22, a Python venv with pytest, Showdown built at the
pinned commit), so nothing is installed or executed on the host. The repository is mounted read-only and
results go to `runs/parity/` (`/out` inside the container):

```sh
bash scripts/parity_docker.sh build                                  # once
bash scripts/parity_docker.sh test                                   # engine + parity pytest subset
bash scripts/parity_docker.sh diff --count 1000 --out /out/gen3.jsonl
bash scripts/parity_docker.sh diff --format gen2ou --count 300
SHOWDOWN_COMMIT=<sha> bash scripts/parity_docker.sh build            # another Showdown version, own image tag
```

Without Docker (needs Node >= 22 on the host):

```sh
bash tests/showdown_differential/setup.sh                               # once: download + build Showdown
python3 tests/showdown_differential/run.py --count 1000 --out /tmp/gen3.jsonl
python3 tests/showdown_differential/run.py --format gen2ou --count 300  # also gen1ou
python3 tests/showdown_differential/run.py --replay 17                  # one case, both logs
```

`--showdown DIR` (or `SHOWDOWN_DIR`) points at another built checkout. The harness is not part of the
pytest run; the regressions it found live in `tests/test_showdown_parity*.py`.

## How it works

* Teams come from the repository's usage-based `random_team` for the chosen preset and must pass
  Showdown's validator for the matching format (`gen3ou`, `gen2ou`, `gen1ou`); rejected pairs are
  redrawn and counted (they are mostly egg-move / event combinations the engine's validator accepts on
  purpose). Hidden Power IVs / DVs are normalised to Showdown's tables so both see the same stats.
* Random draws are pinned the same way in both simulators, so a crit, miss, proc, damage roll or speed-tie
  shuffle is the same *semantic* draw in both, whatever the number of RNG calls. Two modes (`--rng`):
  * `quantile` (default, the original mode): every draw of a case returns one fixed 32-bit value (cycling
    through the quantiles 0.02 … 0.99). Simple, but the draws of a battle are perfectly correlated (a crit
    always comes with every secondary effect) and only 7 values are ever used (9 of the 16 damage rolls and
    the 4-hit multi-hit outcome never occur).
  * `labeled`: each draw gets `hash(case, turn, purpose)`. The purpose (`accuracy`, `crit`, `damage_roll`,
    `secondary`, `speed_tie`, `fx:par:BeforeMove`, `encore:duration`, …) is read from the call stack: the
    engine's function names (`run.py` `ENGINE_LABELS`) and Showdown's core functions or the running
    effect and event (`bridge.js` `CORE` / `sdLabel`). Draws for different purposes are independent, every
    outcome is reachable, and the value does not depend on how many draws came before (Showdown rolls Quick
    Claw every gen 2-3 turn and a gender for gender-less sets; the engine skips draws whose result is certain).
    The run prints the purposes each side drew (a purpose seen on one side only means the label maps
    disagree, or a roll that decides nothing) and the engine's outcome coverage per purpose.
* A seeded random policy picks among the legal actions, which must agree first. A choice Showdown rejects
  (an Imprison-sealed move it keeps selectable) is re-picked in both.
* After every decision the harness compares every Pokémon's HP / max HP / status (fainted normalised) /
  stats / boosts / ability / item / PP / Substitute HP, the active Pokémon, weather, Spikes layers,
  Reflect / Light Screen / Wish presence, both sides' legal actions and the result.
* `--strict` also compares the timers and counters: every volatile, status, side and slot condition with its
  `duration` / `time` / `stage` / `counter` / `hp` / `move` / `layers` fields, weather turns left, the turn
  number, the last move the mechanics read (gen 3 `lastMove`, gen 2 `lastMoveEncore`) and gen 1 modified stats
  of the active Pokémon. Representation-only differences are normalised in one place in `run.py`, each with
  its reason: Showdown's one-turn markers and bookkeeping volatiles (`SHOWDOWN_EXTRA_OK`, excused only when
  the engine lacks them), typed Hidden Power ids, gen 1-2 Toxic counters (kept in `residualdmg`), and so on.
* Battles in which both actives had equal Speed are reported separately (`diverged_tie`).
* `summarize.py <out.jsonl>` tallies the first difference of each diverged case by kind.

`bridge.js` is the Node side (JSON lines on stdin/stdout; it also has `eval`, `labels` and `label_examples`
commands for debugging).

## Results at the time of writing (seed 20261003, 100-turn cap, final code)

| Format | Battles | Match Showdown at every decision |
|---|---|---|
| gen3ou | 10,000 (ids 0–9,999) | 10,000 |
| gen2ou | 1,500 (ids 0–1,499) | 1,500 |
| gen1ou | 2,000 (ids 0–1,999) | 2,000 |

"Match" covers the compared state listed above (quantile mode, without `--strict`).

### November 2026 runs (Docker image, pinned `3661ce4`, seed 20261003, 100-turn cap)

Re-running the table above with the current code found 4 tie-related divergences (gen3ou 1984 and 3591,
gen2ou 171 and 229). The strict and labeled modes then found more. Every one is fixed in the engine and has a
regression test in `tests/test_showdown_parity_regressions.py` / `test_showdown_parity_gen12.py`:

| Found by | Difference (engine before the fix) |
|---|---|
| quantile | end-of-turn speed ties: Showdown's `speedSort` is a selection sort whose swaps reorder tied handlers before the shuffle (`engine/rng.py` `speed_sort` now ports it) |
| quantile | gen 2 Counter / Mirror Coat need the hit to be the attacker's `lastMove` (fail against a move called by Sleep Talk) |
| quantile | gen 2 Thief steals as a 100% secondary: no steal when Thief KOs, and the 255/256 roll |
| strict | gen 2 Sleep Talk leaves no last move, so Encore fails against it |
| strict | gen 3 a failed Protect roll keeps the `stall` volatile (expires at the residual) |
| labeled | gen 2 Tri Attack: `statusRoll` from (par, frz, brn) on the hit, 51/256 secondary, and a `brn` roll thaws even when the secondary fails; gen 3+ order (brn, par, frz); gen 1 no effect |
| labeled | gen 1 a missed Wrap still cancels the recharge, and the queued recharge then runs Hyper Beam again (PP paid) |
| labeled | gen 1 Endless Battle Clause: a tie once everything left on both sides is frozen |
| labeled | the newcomer's entry effects never run once the switch action's faints ended the battle |

The gen 2 differences that need their own switch are new preset-only rule fields (`PARITY_FIELD_KEYS` in
`engine/rules.py`: `counter_last_move`, `thief_secondary`, `sleep_talk_no_last_move`), kept out of the rule
vector, `Rules.sample` and the random-rules sweep so recorded draws and checkpoints are unaffected.

Final results, both RNG modes with `--strict` (every case matches at every decision):

| Format | Battles | quantile + strict | labeled + strict |
|---|---|---|---|
| gen3ou | 3,000 (ids 0–2,999) | 3,000 | 3,000 |
| gen2ou | 1,500 (ids 0–1,499) | 1,500 | 1,500 |
| gen1ou | 2,000 (ids 0–1,999) | 2,000 | 2,000 |

Labeled-mode outcome coverage (gen3ou, 1,000 battles) reaches every outcome of accuracy, crit, all 16 damage
rolls, every multi-hit count, sleep length, Encore length, thaw, full paralysis, secondary chances and speed
ties; only rare purposes (Psywave's 101 powers, a fourth Protect in a row) stay partly covered. Still not
compared: message order and what each player sees (planned next), and anything past the 100-turn cap.

Interface-only differences the harness normalises: gen 1 shows a single "Fight" button while asleep / frozen /
partially trapped and hides a late Wrap lock behind the full move list ("maybeLocked"); the engine lists the
actual choice. Showdown keeps Imprison-sealed moves selectable and rejects them at choice time; the harness
re-picks in that case (none occurred in the final runs).
