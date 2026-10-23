# battle_bot - learned parts of the battle bot

Results and reasoning: `README.md` (section "Battle bot"). Every command: `command.md` (section 5, one part per stage).
This file is the map from stages to modules and tests.

## Stages

| Stage | Question it answers | Main modules | Tests |
|---|---|---|---|
| 1. Original plan (kept) | Can a policy network learn from Greedy, then from self-play? No: 44-49% vs Greedy. | `collect_bc`, `data`, `clone`, `train_bc`, `ppo`, `pool`, `train_ppo`, `agent`, `eval`, `compare`, `train_eval` | `test_data`, `test_clone`, `test_ppo`, `test_selfplay`, `test_eval`, `test_agent`, `test_cli` |
| 2. Rollout search (HP rule) | How much does planning by simulation add? About 20 points vs Greedy. | `search` (presets, specs, rollouts), `determinize` (guessed worlds), `search_eval`, `costs`, `paired`, `profile_leaf` | `test_search`, `test_search_core`, `test_search_presets`, `test_fast_clone`, `test_paired` |
| 3. Learned position value V | Does a learned judge of the end of a line beat the HP rule? Yes, a little: 73.7% vs 70.4%. | `state_features`, `mech`, `oracle`, `records`, `behavior`, `collect_rl`, `rl_dataset`, `afterstates`, `vq_net` (V and Q), `train_vq`, `qbench`, `continuation_check`, `h2h`, `gate` | `test_oracle`, `test_records`, `test_rl_dataset`, `test_state_features`, `test_vq_net`, `test_qbench`, `test_h2h`, `test_afterstates`, `test_collect_rl` |
| 4. RL on the bot's own games | Does TD learning on on-policy games help? Offline ranking yes; games not confirmed. | `collect_rl --player`, `rl_dataset --sides player`, `train_vq --onpolicy --onp-target td`, `scripts/onp_calibration.py`, `gate` | `test_rl_stage`, `test_onpolicy_records`, `test_td_targets` |
| 5. Opponent-set inference | What hidden sets do opponents probably have? Model beats usage frequencies on items. | `infer_data`, `infer_net`, `train_infer`, `infer_analyzer` (the Model analyzer, `heuristics/analysis.py`) | `test_infer`, `test_infer_analyzer` |

Shared pieces: `features.py` (observation and action encoding; the mechanics block from `heuristics/score.py`),
`model.py` (`BattleNet`), `rollout.py` (play and record games), `rulesets.py` (random rule sets for training and
evaluation), `engine/observe.py` (what a side may see).

`battle_bot/__init__.py` loads the PyTorch parts on first use, so `search` and `search_eval` run without PyTorch
(only `--vq` needs it).

## Rules for the code

* A policy sees only `engine.observe(battle, side)` and the `Request`, never the raw `Battle`. The search copies
  and simulates the battle, but its decision uses only what its own side can see.
* Hidden information is guessed, never read: unseen Pokemon, moves, items, abilities, stat spreads and exact HP
  of seen Pokemon are all re-drawn for each guessed world (`determinize.py`).
* The search's leaf scorer is either the HP rule or V (`vq_path`), chosen by the spec: `sharp` or
  `sharp:checkpoints/vq100k.pt`.
* Seeds: training games start at 20,000,000+, OU inference at 21,000,000+, QBench at 30,000,000+, on-policy games
  at 40,000,000+; evaluation blocks are 7,600,000+, and head-to-heads and profiles 7,690,000-7,699,999.

## Why the original plan changed

The policy network was trained on game results (one win or loss per game, shared by about 25 decisions), which is
too little signal to beat a strong opponent. Its observation had no damage or speed numbers, so it had to learn
the damage formula first; the mechanics block (`MECH_DIM` = 67 numbers) fixed agreement with Greedy (63.8% -> 80.6%
on held-out decisions). Even so, PPO stayed flat against Greedy, and the search, which averages over many guessed
worlds at every turn, beat Greedy without any training. The network is kept for comparison.

## Tests

```
python -m pytest tests/test_features.py tests/test_model.py tests/test_rollout.py tests/test_clone.py tests/test_data.py tests/test_eval.py tests/test_ppo.py tests/test_selfplay.py tests/test_cli.py tests/test_agent.py -v   # the RL battle bot tests (needs PyTorch)
python -m pytest tests/test_search_core.py -v  # search and its measurement tools
python -m pytest -q                            # everything (about 4 minutes)
```

Slow tests play or train full games (the 80-game Greedy vs Max Damage check, fitting a teacher, one PPO update,
and the command-line runs). Use `-m "not slow"` to skip them.
