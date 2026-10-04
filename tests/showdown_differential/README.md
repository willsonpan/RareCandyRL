# Showdown differential harness

Plays the same generated battles in this engine and in Pokémon Showdown (pinned commit `3661ce4`, the
official simulator and team validator) and stops each battle at the first compared difference.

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
* Every random draw in both simulators returns one fixed 32-bit value per case (cycling through the
  quantiles 0.02 … 0.99). Crits, misses, procs, damage rolls and speed-tie shuffles are therefore the same
  *semantic* draw in both, whatever the number of RNG calls. This tests mechanics, not the PRNG or the
  distribution of outcomes.
* A seeded random policy picks among the legal actions, which must agree first. A choice Showdown rejects
  (an Imprison-sealed move it keeps selectable) is re-picked in both.
* After every decision the harness compares every Pokémon's HP / max HP / status (fainted normalised) /
  stats / boosts / ability / item / PP / Substitute HP, the active Pokémon, weather, Spikes layers,
  Reflect / Light Screen / Wish presence, both sides' legal actions and the result. Volatile timers and
  message order are not compared directly (they show up once they change state).
* Battles in which both actives had equal Speed are reported separately (`diverged_tie`).

`bridge.js` is the Node side (JSON lines on stdin/stdout; it also has an `eval` command for debugging).

## Results at the time of writing (seed 20261003, 100-turn cap, final code)

| Format | Battles | Match Showdown at every decision |
|---|---|---|
| gen3ou | 10,000 (ids 0–9,999) | 10,000 |
| gen2ou | 1,500 (ids 0–1,499) | 1,500 |
| gen1ou | 2,000 (ids 0–1,999) | 2,000 |

"Match" covers the compared state listed above; volatile timers, message order and information disclosure
are only checked indirectly (through the state they change). Every random draw is pinned to one value per
case, so this verifies mechanics, not the shape of the random distributions.

Interface-only differences the harness normalises: gen 1 shows a single "Fight" button while asleep / frozen /
partially trapped and hides a late Wrap lock behind the full move list ("maybeLocked"); the engine lists the
actual choice. Showdown keeps Imprison-sealed moves selectable and rejects them at choice time; the harness
re-picks in that case (none occurred in the final runs).
