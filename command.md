# Commands

Run everything from the repository root. Every command is one line (PowerShell and bash).
Time estimates are for an 8-core machine (data collection measured, the rest scaled from sandbox timings, ±50%).

---

## 0. One command for everything (recommended)

### What the bot is, in simple terms
- **The bot is a search.** At every turn it guesses the parts of the game it cannot see (the opponent's unrevealed Pokemon, moves
  and stats), tries each of Greedy's top candidate moves a few turns ahead in every guess, and keeps the move that ends up best.
- **The part that is learned is the judge** (a small neural network, the *value network*). After a look-ahead the bot has to say "how
  good is this position for me?" - the network answers with a win probability. A better judge makes the same search play better.
- **How the judge is trained (reinforcement learning):** play games, record every position and how the game ended, train the
  network to predict "chance I win from here". The training target is TD(lambda): a mix of the real result and the network's own
  prediction a few moves later, so it learns from its own estimates too. (Iteration 0 uses many cheap Greedy-vs-Greedy games and
  bootstraps from a simple 12-number judge fitted on them; a neural judge trained on results alone overfits, TD fixes that.) Then the loop repeats: the *search with the new judge* plays
  the next batch of games (so the games get better), those games train the next judge, and so on (policy iteration). The iteration
  that wins most against Greedy is kept.
- **Rewards:** +1 win, -1 loss at the end of a game. Nothing else is hand-written: the judge works out which positions are good.
- **Search budget is the speed knob:** the *fast* search (4 guesses x 2 turns) is the base; the best *deeper* budget found by the
  pipeline is the add-on (the lobby's "Search Bot (deep)").
- Optional (`--with-net`): also train a *policy network* by imitating the search, to play without a look-ahead. It has a kill switch
  because this has not improved the network alone so far.

### Run it
`battle_bot/pipeline.py` runs everything, stage by stage, with the fast search so judge iterations and evaluations take minutes
instead of an hour. It keeps no state besides its output files: stop it any time (Ctrl+C, reboot, walltime) and run the same
command again, finished steps are skipped.

Profiles: `smoke` (5-10 min, checks that every stage runs), `quick` (a couple of hours), `full` (overnight).
Results land in `runs/<name>/` (`report.md`, `results/*.json`, `logs/`); the lobby files go to `checkpoints/best/`.

PowerShell (Windows or anywhere with PowerShell):
```
.\scripts\run_pipeline.ps1 -Profile smoke
```
```
.\scripts\run_pipeline.ps1 -Profile full -Background
```
Follow a background run (stop it with `Stop-Process`; the same command resumes later):
```
Get-Content runs\main\console.log -Wait -Tail 30
```
Without the wrapper (any shell): `python -m battle_bot.pipeline --profile full`. Print every command without running anything: add
`--dry-run`. One stage: `--only judge_loop`; start at one: `--from sweep`; recompute: `--force`; the older 12-number judge:
`--judge-model logistic`; the optional policy network: `--with-net` (`-WithNet`). Stages: `judge0, hp_eval, base_eval, judge_loop,
judge_gate, sweep, export_search` (+ `net_clone, net_loop` with `--with-net`, `export`; `--with-tests` adds the test gate).

### Phase 1: does the learned judge actually help?
`--phase1` runs only `judge0, hp_eval, base_eval, judge_loop, judge_gate`. `hp_eval` is the control: the same fast search with the
fixed HP rule instead of a learned judge. Every judge evaluation is compared with it game by game (same team pairs, seeds and
sides). `judge_gate` then replays fresh games, on seeds no judge was trained or selected on, with the HP rule, the best judge and
the first judge, and prints **PASS** (the learned judge is clearly better), **FAIL** (clearly worse) or **INCONCLUSIVE**. Results:
`runs/<name>/results/judge_gate.json` and the "Phase 1" section of `runs/<name>/report.md`.

Quick read (~1-1.5 h on 8 workers):
```
python -m battle_bot.pipeline --profile quick --phase1 --name phase1_quick
```
The real verdict (~3.5-4.5 h; 800 fresh games per gate arm), in the background:
```
.\scripts\run_pipeline.ps1 -Profile full -Phase1 -Name phase1 -Background
```
(any shell: `python -m battle_bot.pipeline --profile full --phase1 --name phase1`)
If the gate says INCONCLUSIVE, measure a smaller effect on more fresh games (re-runs only the gate, ~1 h per 800 extra games):
```
python -m battle_bot.pipeline --profile full --phase1 --name phase1 --only judge_gate --gate-games 1600 --force
```
Compare any two evaluations played with the same `--seed` and `--games` yourself:
```
python -m battle_bot.paired runs/phase1/results/gate_best.json runs/phase1/results/gate_hp.json
```

### When the gate is INCONCLUSIVE: is the judge no better, or never consulted?
Both arms search the same position with the same rollout seeds, and the judge only scores the ends of rollouts, so the two
searches walk identical worlds and differ only in the leaf score. This reports how many decisions the judge can reach
(`skip_gap` hands the rest to Greedy), how often it changes the action, and the rollout noise next to `min_gap` (~6 min
for 200 games on 10 workers):
```
python -m battle_bot.judge_influence --value runs/phase1_quick/checkpoints/value_it0.npz --search-preset fast --games 200 --workers 10 --json runs/phase1_quick/results/judge_influence_it0.json
```
Measured on `value_it0`: the judge reaches 85.6% of real choices and changes the action on 23.3% of them, so it is *not*
locked out. The standard error of a candidate's gain over Greedy's choice is 0.042 against `min_gap` 0.030, so noise alone
clears the bar on 40% of contested decisions, and the judge leaves Greedy 38.9% of the time against the HP rule's 25.1%.

Those noisy departures turn out to be **net positive**: `--min-z` (leave the default only on a gain of that many standard
errors) made every arm worse, so the search's edge over Greedy comes from deviating often, not from deviating carefully.
`sweep_judge.ps1` sweeps search settings over the same 400 gate games and `compare_sweep` lines them all up game by game
against `gate_hp` (each `hp_*` arm is the control for the judge arm beside it: a setting that helps both is a search fix,
not a judge win):
```
.\scripts\sweep_judge.ps1 -Set bar        # the bar for leaving Greedy, and the turn cap     (~35 min)
.\scripts\sweep_judge.ps1 -Set budget     # a thinner gap, no skipping, more rollouts/depth  (~85 min)
.\scripts\sweep_judge.ps1 -Set combo      # the two settings that gained, together and alone (~50 min)
python -m battle_bot.compare_sweep --dir runs/phase1_quick/results --baseline gate_hp
```
All the findings are in the header of `scripts/sweep_judge.ps1`. The two that matter:

* **The judge is no better than the HP rule at any budget tried.** The sweep's best and worst arms did not replicate on 400
  fresh games (seed 7000000): 8 rollouts with every decision searched (`sharp` before it took Greedy's top 6) went from
  +5.6% to **+1.8% +- 5.2%**, and the judge vs the HP rule at that budget from -5.1% to **+3.0% +- 4.9%**. Pooled: the
  budget is probably a small real gain (~+3-4%); the judge vs the HP rule is ~-1%, no difference.
* **How many actions the search looks at is worth far more than the judge ever was.** Against the same search at Greedy's
  top 3 (400 games per arm, seed 7500000): top 4 **+3.5%**, top 5 **+5.0%**, top 6 **+7.2%**, top 8 **+5.5%**, all **+6.2%**.
  A clean rise to 6 then a flat top, so `sharp` now uses `candidates=6`. It stops climbing because the rollout budget is
  fixed: more candidates split the same evidence, so a lucky candidate wins more often.
```
.\scripts\sweep_judge.ps1 -Set headroom -Preset sharp -Seed 7000000   # ceilings: perfect information, wider candidates
.\scripts\sweep_judge.ps1 -Set width -Preset sharp -Seed 7500000      # the candidate-width ladder (~70 min)
```
* **Perfect information is worth +14.2% +- 4.8%** (`--privileged`, which searches the real battle). That is the ceiling on
  any learned opponent / belief model, and the largest gap left.
* Settings picked as the best of many arms on the same seeds are overstated; confirm on fresh seeds before believing them:
```
python -m battle_bot.search_eval --search-preset sharp --games 400 --workers 10 --seed 7000000 --json runs/phase1_quick/results/confirm_hp_sharp.json
python -m battle_bot.paired runs/phase1_quick/results/confirm_hp_sharp.json runs/phase1_quick/results/confirm_hp_fast.json
```

### After Phase 1: what the later stages build on (Phases 2-4)
The gate decides how the stages after Phase 1 score rollout ends (`--search-judge auto`): the learned judge only if it
**PASS**ed, else the HP rule. They all search with `--play-preset` (default `sharp`), while Phase 1 itself stays on `fast`
so its results remain comparable. Continue the Phase 1 run folder from the sweep, with the network and random rules:
```
python -m battle_bot.pipeline --profile quick --name phase1_quick --from sweep --with-net --random-rules-share 1.0 --net-role proposer
```
* `--random-rules-share 1.0`: the network's label games are played under sampled rule sets, and its evaluations (alone, inside
  the search, and the export comparison) follow (`--eval-rules auto`). "Random rules" means the same thing everywhere now
  (`battle_bot/rulesets.py`): bag items are off unless the network's action layout has item slots, as `collect_bc` and
  `train_ppo` already did. The 68.5% random-rules result above was measured with bag items on; re-measure it.
* `--net-role proposer`: the network only adds its move as one more candidate; Greedy stays the default and plays the rollouts,
  so a network weaker than Greedy can help the search but not hurt it. `base` (the default) is expert iteration: the
  network is the default move and plays our rollouts.
* The export puts the network into `bot.json` only if, paired on the same games, the search with it is not worse.
* `sharp_deep` (the same search with 16 rollouts) is in the sweep as the candidate deep add-on; it has not been measured yet.

Label runs report how many labels differ from the move the search started from (Greedy's, or the network's as `base`):
that share is all distillation can teach beyond its starting policy. With `--json` the games are also a paired-comparable
evaluation (`battle_bot.paired` reads it):
```
python -m battle_bot.collect_search --search-preset sharp --random-rules-share 1.0 --games 400 --out data/search/r1 --json runs/labels_r1.json
```
The search under random rules, and with the network as a proposer:
```
python -m battle_bot.search_eval --search-preset sharp --random-rules-share 1.0 --games 400 --seed 7500000 --json runs/rr_sharp.json
python -m battle_bot.search_eval --search-preset sharp --random-rules-share 1.0 --games 400 --seed 7500000 --policy-checkpoint checkpoints/bc_gen3ou.pt --policy-role proposer --json runs/rr_sharp_bc.json
python -m battle_bot.paired runs/rr_sharp_bc.json runs/rr_sharp.json
```
**Measured** (`.\scripts\sweep_judge.ps1 -Set checks -Preset sharp -Seed 7500000`, 400 games per arm, paired):
* the `sharp` search under random rules (bag items off): **67.8% +- 4.6%** vs Greedy - the baseline for random rules.
* `search_it1.pt` as a **proposer adds nothing at width 6**: all 400 games identical. Its move was inside Greedy's top 6 at
  every one of 242 decisions checked (and Greedy's first choice 90% of the time), so the candidate list never changed.
  A network can only help as a proposer once it suggests moves Greedy ranks 7th or lower; until then its value is as
  the player itself (the network alone) or as the search's base policy.
* `--belief teammates`: **no effect** (below).

**Distillation on gen 3 OU (`--only net_clone,net_loop --with-net --net-role proposer`, quick profile):** the network
alone went from 43.4% to **44.2% +- 4.4%** vs Greedy - no gain, kill switch. Read these against the right reference:
**Greedy itself scores 45.4% +- 4.4% against Greedy on the same 500 evaluation games** (`compare` seed 0 happens to
favour the opponent), and the clone plays a top-scored Greedy move at every decision (Greedy's exact move 94.9% of the
time; the rest are ties). So the starting network *is* Greedy, and the trained one still plays at Greedy's level.
The labels carried signal (41.4% of 61,356 differ from Greedy's move), but the network did not learn it in a way that
carries over: on held-out games it picks the search's move 54.6% of the time, below the 58.6% of never leaving Greedy.
A quarter of the labels made it worse (34.8%); all of them only brought it back. The Greedy anchor
(`--greedy-anchor`, `scripts/anchor_test.ps1`) raises that agreement to ~57% and the network to 44-46%: Greedy's level
again. The labels are kept in `runs/phase1_quick/data/search/it1`.

**The labels are learnable; the network is not learning them.** `label_noise` searches every decision of real games 4
times with different seeds (1,906 decisions, `sharp`, gen 3 OU): two searches agree 72.0%, a search leaves Greedy 43.3%,
and when one does, another picks the *same* move 60.1% of the time - the departures are mostly a property of the
position, not rollout luck. Predicting a search from the others' most common choice is right **76.4%**, against 56.7% for
always predicting Greedy: about 20 points a network could learn, of which the trained ones (54.6-57.4%) got none.
```
python -m battle_bot.label_noise --search-preset sharp --games 48 --repeats 4 --json runs/phase1_quick/results/label_noise_sharp.json
```
**Training longer overfits.** 20 epochs at 3x the learning rate on the same labels (`scripts/anchor_test.ps1 -Anchors 0,2
-Epochs 20 -Lr 3e-4 -SkipUntrained`): training accuracy climbs to 66-70%, held-out accuracy peaks at 55.8% (no anchor,
epoch 6) / 57.5% (anchor 2, epoch 1) and ends at 52.6% / 51.3% - never above the 58.6% of playing Greedy's move - and the
networks play 42.4% / 41.0% against Greedy's own 45.4% on those games. With ~25,000 labels that differ from Greedy, and
two searches of a position disagreeing 28% of the time, the network memorises noise instead of the ~20 learnable points.
What could change that: far more labels, less noisy ones (soft targets, or several searches per position), a smaller or
regularised network, or inputs closer to what the search computes.

**More labels of this kind would not help.** `data_curve` trains on nested parts of the labels and validates all on the
same 3,486 held-out ones (best epoch kept; never leaving Greedy scores 58.2% there):

| labels | no anchor | anchor 2 |
|---|---|---|
| 7,870 | 48.2% | 58.1% |
| 14,895 | 53.0% | 57.9% |
| 29,192 | 54.9% | 57.5% |
| 57,870 | 56.0% | 57.5% |

Without the anchor each doubling buys less (+4.8, +1.9, +1.1 points): the clone recovering from what small data does to
it, levelling off below Greedy. With it, flat at Greedy's line. The ~20 learnable points of `label_noise` are what the
search does when it re-examines the *same* position; a network must generalise across positions from inputs that
describe one turn, while the search's departures come from looking two turns ahead.
```
python -m battle_bot.data_curve --data runs/phase1_quick/data/search/it1 --init checkpoints/bc_gen3ou.pt --json runs/phase1_quick/results/data_curve.json
```

**Where perfect information pays: the Pokemon already seen.** `--reveal` (diagnostic, cheats) lets the guessed worlds
keep part of the truth. On the same 400 gen 3 OU games as `width_s7500000_top6` (guessing everything, 81.0%):

| the search sees | win rate | paired vs guessing everything |
|---|---|---|
| everything (`--privileged`) | 91.2% | +10.5% +- 4.3% |
| the revealed Pokemon's true sets (`--reveal seen`) | 90.8% | +9.9% +- 4.3% |
| the true unseen bench (`--reveal bench`) | 85.2% | +4.2% +- 4.8% (not clear) |

About 95% of the gap is the hidden moves, item, ability and stats of the opponent's revealed Pokemon. Split further
(`-Set reveal_parts`, same games): their true **moves** +4.0% +- 4.7%, true **stats and exact HP** +3.5% +- 4.7%, true
**item and ability** -2.0% +- 3.0% - no single part is clear, moves and stats share the gap, items and abilities do not
matter.

What could close it: in this simulator the opponent's sets come from the same generator `determinize.py` guesses with
(`engine.team.random_set`, usage statistics), so a better *prior* has nothing to learn. What the guesses ignore is the
evidence of the battle itself: who moved first bounds the opponent's speed; the damage it dealt and took bounds its
attack and bulk; the moves it chose say which hidden moves it probably lacks (Greedy plays its best-scored move, so a
hidden move that would have scored higher is unlikely). Keeping only guesses consistent with what happened samples the
posterior instead of the prior. The first two are game physics and hold against any opponent; the third assumes a
Greedy-like opponent, the opponent model the search's rollouts already use.

**Speed check (`--evidence speed`).** The engine records who acted first whenever both active Pokemon used a move at the
same priority (`Battle.speed_log`); a revealed opponent's guessed spread is re-drawn from usage until it agrees with every
such turn (12 tries). The unfiltered guess contradicted the turn order in 9.3% of 955 guesses with evidence; with the
check, 0%. Measured on the same 400 games as `width_s7500000_top6`: **+1.5% +- 2.7%** (82.5% vs 81.0%; 30 games changed,
18 for the better) - the expected size (it fixes ~9% of stat guesses, and true stats are worth +3.5% in all), below what
400 games resolve. ~9% slower. Off by default until confirmed.
```
python -m battle_bot.search_eval --search-preset sharp --games 400 --seed 7500000 --evidence speed --json runs/phase1_quick/results/evidence_s7500000_speed.json
python -m battle_bot.paired runs/phase1_quick/results/evidence_s7500000_speed.json runs/phase1_quick/results/width_s7500000_top6.json
```
```
.\scripts\sweep_judge.ps1 -Set reveal -Preset sharp -Seed 7500000
python -m battle_bot.paired runs/phase1_quick/results/reveal_s7500000_seen.json runs/phase1_quick/results/width_s7500000_top6.json
```

**Phase 4 (heuristic step): guessing the opponent's bench.** `--belief teammates` draws each unseen opposing Pokemon from
the usage teammate statistics of the revealed ones instead of the plain usage prior. Measured: -0.9% +- 2.8% under random
rules (only 33 of 400 games changed at all) and -0.6% +- 4.6% on gen 3 OU, so it stays off. Perfect information is still
worth +14.2%, so that gap is not mainly *which* Pokemon are on the bench:
```
python -m battle_bot.search_eval --search-preset sharp --games 400 --seed 7500000 --belief teammates --json runs/belief_teammates.json
python -m battle_bot.paired runs/belief_teammates.json runs/phase1_quick/results/width_s7500000_top6.json
```

### How long each part takes, and how fast you can check results
Estimates for 8 workers, scaled from your own logged timings (3,000 Greedy games in 361 s; 400 default-search games in 41 min) and from
sandbox measurements; the first `smoke` run prints the real `s/game` of your machine, and every evaluation line repeats it.

| Part | Profile `quick` / `full` | Cost model |
|---|---|---|
| `judge0`: Greedy games + value network | 3,000 / 6,000 games: ~8 / ~15 min (+ 1-4 min fitting) | ~0.15 s per game (8 workers) |
| `base_eval`: fast search vs Greedy | 200 / 400 games: ~5 / ~10 min | ~1.4 s per game (8 workers) |
| `judge_loop`, per iteration | 500 / 1,500 search games ~12 / ~35 min + fit + evaluation | fast search games, then `eval_games` more |
| `sweep` | quick: fast + default 200 games ~5 + ~20 min; full: 4 budgets x 300 games ~2-2.5 h | default ~6 s/game, deep ~10 s, long ~9 s, fast ~1.4 s |
| `export_search`, `export` | seconds | |
| `--with-net` (optional), per iteration | ~3 h (labels ~2 h, training 15-30 min, evaluations ~15 min) | kill switch usually stops after one |

Totals: `smoke` 5-10 min, `quick` ~1.5-2 h, `full` ~5-6 h without `--with-net`.

Quick looks while you wait: the **held-out judge quality** (log loss, accuracy) prints seconds after every judge fit and is the least noisy signal;
win rates need games: 100 games +-9 points, 200 +-6.5, 400 +-4.5, 1,000 +-3 (95%; the evaluations use the same seeds and sides, so comparisons
between judges are a bit tighter). `--eval-games 100` (any of `--judge0-games --judge-games --sweep-games --label-games --net-eval-games`) shrinks a
stage for a fast, noisy check; `--only base_eval --force` re-runs one evaluation.

Over ssh (the run keeps going after you disconnect):
```
ssh me@box "cd RareCandyRL && DETACH=1 scripts/run_pipeline.sh --profile full --name main"
```
Slurm (one job, the whole node; submit the same line again to resume, or chain N resuming jobs):
```
sbatch slurm/pipeline.sbatch full main
```
```
slurm/submit.sh full main 3
```
Edit the `module load` / `conda activate` lines in `slurm/pipeline.sbatch` for your site. `slurm/collect_array.sbatch` shows how to
spread the label collection of the optional policy network over several nodes (`collect_search --part I/N`); advanced, untested on a cluster.

Reading the result: `runs/<name>/report.md` lists every evaluation (win rate against Greedy with a 95% interval) and the held-out
quality of each judge (`results/judge_it*_metrics.json`: log loss / accuracy of predicting the winner). With `--with-net` the policy
network has a kill switch: it needs `--net-gate` (default +2 points) more wins against Greedy per iteration or it stops; `--net-gate -1`
switches it off, `--net-target` (default 0.66) counts as success; it is added to the Search Bot only if the search with it is not
worse than without.

Lobby: `python -m web.server` lists **Search Bot** (fast preset) and **Search Bot (deep)**. They read `checkpoints/best/bot.json` (or
`$RARECANDY_BOT`) and play the trained value network, and the policy network if there is one, inside the search. The value network is
plain numpy (no PyTorch needed); the server hands the bot the battle only so it can copy and simulate it - its decisions use only what
it has seen.

Search budgets (`--search-preset` of `search_eval`, `collect_search`, `train_value`): `fast` 4 rollouts x 2 steps, `default` 16 x 4,
`deep` 32 x 4, `long` 16 x 6; any single flag (`--rollouts`, `--depth`, ...) still overrides the preset. Judges: `train_value --model
neural|logistic`, `--td-lambda`. Network evaluation is parallel: `python -m battle_bot.compare --checkpoint X -n 1000 --workers 8` (the
result does not depend on `--workers`; numbers differ slightly from older single-process runs because every game has its own seeds).

---

## 1. Setup

Install the test and browser-UI dependencies (the engine itself needs nothing extra):
```
pip install pytest flask
```

Install the RL battle bot dependencies (CUDA build of PyTorch optional, used for training when available):
```
pip install torch numpy
```

Silence the harmless `pynvml is deprecated` warnings PyTorch prints in Anaconda:
```
pip uninstall pynvml
```
```
pip install nvidia-ml-py
```

### GPU check

Is an NVIDIA GPU and driver present (shows the GPU, driver and the highest CUDA version it supports):
```
nvidia-smi
```

Can PyTorch use it (needs `True` and a CUDA version; `None` means a CPU-only PyTorch build):
```
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('PyTorch CUDA build:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none visible')"
```

If it prints `False` / `None`: replace the CPU-only build with a CUDA build (pick cu124, cu121 or cu118 - not newer
than the "CUDA Version" nvidia-smi shows):
```
pip uninstall -y torch
```
```
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Quick GPU smoke test (a matrix product on the GPU):
```
python -c "import torch; x = torch.randn(4096, 4096, device='cuda'); print('ok', float((x @ x).sum()))"
```

Quick battle-bot GPU test (20 games in memory, one epoch; the header must say `device cuda`):
```
python -m battle_bot.train_bc --games 20 --epochs 1 --device cuda --out checkpoints/gpu_test.pt
```

Watch GPU use while training (refreshes every 2 s; Ctrl+C to stop):
```
nvidia-smi -l 2
```

Laptops: plug in the charger and use the high-performance power mode, or the GPU may be throttled or switched off.

---

## 2. Tests

Run every test (~1-2 min):
```
python -m pytest
```

Skip the slow tests (full games and training):
```
python -m pytest -m "not slow"
```

Only the RL battle bot tests:
```
python -m pytest tests/test_bb_*.py -v
```

One battle bot section (features, model, rollout, bc, rl, selfplay, agent, eval, cli):
```
python -m pytest -m bc -v
```

Show why tests were skipped:
```
python -m pytest -rs
```

Stop at the first failure with the full error:
```
python -m pytest -x --tb=long
```

### Showdown parity check (engine vs Pokemon Showdown)

Download and build the pinned Pokemon Showdown once (needs Node.js and bash):
```
bash tests/showdown_differential/setup.sh
```

Compare 1,000 gen 3 OU battles (run again after any engine change; every battle should match):
```
python tests/showdown_differential/run.py --count 1000 --out sd-gen3.jsonl
```

Compare gen 2 OU battles:
```
python tests/showdown_differential/run.py --format gen2ou --count 500
```

Compare gen 1 OU battles:
```
python tests/showdown_differential/run.py --format gen1ou --count 500
```

Replay one battle and print both simulators' logs:
```
python tests/showdown_differential/run.py --replay 17
```

---

## 3. Play in the browser

Without a trained checkpoint (Random, Max Damage and Greedy bots; the Trained Bot shows as unavailable):
```
python -m web.server
```

With the default checkpoint: once `checkpoints/ppo/latest.pt` exists, the same command enables the Trained Bot:
```
python -m web.server
```

With a specific checkpoint, e.g. the best evaluation of the fixed-preset PPO run (PowerShell):
```
$env:RARECANDY_CHECKPOINT = "checkpoints/ppo/best.pt"; python -m web.server
```

With a behaviour-cloning checkpoint (PowerShell):
```
$env:RARECANDY_CHECKPOINT = "checkpoints/bc_gen3ou.pt"; python -m web.server
```

Back to the default checkpoint in the same PowerShell window:
```
Remove-Item Env:RARECANDY_CHECKPOINT
```

Open the address the server prints; pick an opponent in the lobby or in the team builder's top bar.

---

## 4. Heuristic bots: evaluate and tune

### Evaluate

Round robin of all available bots on gen 3 OU:
```
python scripts/eval_bots.py -n 200
```

Greedy vs Max Damage (~66% expected):
```
python scripts/eval_bots.py --bots greedy maxdamage -n 500
```

Greedy vs Max Damage on a new random rule set every game:
```
python scripts/eval_bots.py --bots greedy maxdamage -n 500 --random-rules
```

Heuristic team selector vs random teams:
```
python scripts/eval_selectors.py -n 300
```

Human predictor:
```
python scripts/eval_predict.py -n 150
```

Verifier on random rules:
```
python scripts/eval_verify.py -n 150 --random-rules
```

Opponent analyzer:
```
python scripts/eval_analysis.py -n 120
```

Predicted metagame on random rules:
```
python scripts/eval_meta.py -n 200 --random-rules
```

### Tune

Retune all six heuristics (~1 h; writes the new constants into `heuristics/*.py`):
```
python scripts/tune_heuristics.py
```

Retune only the battle bot (Greedy weights) with larger, less noisy trials:
```
python scripts/tune_heuristics.py --target battle --mode descent --games 400 --confirm 500
```

Try a tuning run without changing the source files, and keep a report:
```
python scripts/tune_heuristics.py --target battle --mode descent --games 400 --confirm 500 --no-patch --json tune-report.json
```

Other tuning targets (replace `battle` above): `select`, `analysis`, `verify`, `predict`, `meta`.
Battle-bot trials of 160 games have about ±3.6 points of noise; use 400+ games for small differences.

---

## 5. RL battle bot: fixed preset (gen 3 OU)

Times are for an 8-core machine with a GPU, +-50%. Run one job at a time (everything except network training is
CPU-bound). Keep `checkpoints/bc_gen3ou.pt`, `data/bc` and `data/search/it1` (the 116 k labels from before).

How the bot works (details: battle_bot/README.md): **search plays** - at every decision it guesses the opponent's
hidden information 16 times, plays each candidate move a few turns ahead in every guess and judges where it ends up.
Two trained parts plug into it, and each has its own track below:
- **A. the judge** (`value.py`): scores the end of each look-ahead; learned by RL from game results, then from the
  search's own games (policy iteration);
- **B. the network**: picks the default move, a candidate and our moves inside the look-ahead; also plays alone in
  the web lobby. New: a per-action scorer (`--action-head`) that rates each move from its own numbers, and DAgger
  labels (`--play network`) on the positions the network itself reaches.

Reference results (400 games vs Greedy): search with the HP rule and Greedy inside 71.8%; search with the network
from `data/search/it1` inside 72.5%; that network alone 49.3% (clone 48.6%).

### 5.1 Gate: tests (~5 min)

```
python -m pytest -k "bb_ or tactical or search or value or action_head" -x --tb=short
```

### A. Train the judge (RL) and check the search

A1. Iteration 0: judge learned from Greedy-vs-Greedy games (~5 min, no PyTorch):
```
python -m battle_bot.train_value --games 3000 --workers 8 --save-data data/value/it0.npz --out checkpoints/value_it0.json
```
A2. Search with that judge vs Greedy (~25 min); compare with 71.8%:
```
python -m battle_bot.search_eval --games 400 --workers 8 --value checkpoints/value_it0.json
```
A3. Iteration 1: judge learned from the search's own games, plus the earlier ones (~1 h):
```
python -m battle_bot.train_value --games 1000 --workers 8 --source search --value checkpoints/value_it0.json --data data/value/it0.npz --save-data data/value/it1.npz --out checkpoints/value_it1.json
```
A4. Check it (~25 min):
```
python -m battle_bot.search_eval --games 400 --workers 8 --value checkpoints/value_it1.json
```
Repeat A3 / A4 (iteration k+1: `--value checkpoints/value_itK.json --data data/value/it0.npz ... itK.npz
--save-data data/value/itK+1.npz --out checkpoints/value_itK+1.json`) while the check improves. Call the best one
`BEST_JUDGE` below (or leave `--value` out if none beats 71.8%).

A5. Optional search settings (each ~40-60 min); keep a setting only if it beats the same command without it:
```
python -m battle_bot.search_eval --games 400 --workers 8 --value checkpoints/value_it1.json --rollouts 32
```
```
python -m battle_bot.search_eval --games 400 --workers 8 --value checkpoints/value_it1.json --depth 6
```
```
python -m battle_bot.search_eval --games 400 --workers 8 --value checkpoints/value_it1.json --candidates 4
```

### B. Train the network

B1. Per-action scorer on the existing labels (~15 min). It starts as an exact copy of the clone's play:
```
python -m battle_bot.train_bc --data data/search/it1 --init checkpoints/bc_gen3ou.pt --action-head --epochs 4 --batch-size 512 --lr 1e-4 --num-workers 4 --device cuda --out checkpoints/net_ah_it1.pt
```
B2. Network alone (~15 min); the same labels without the scorer gave 49.3% vs Greedy, 49.5% vs the clone:
```
python -m battle_bot.compare --checkpoint checkpoints/net_ah_it1.pt --vs-checkpoint checkpoints/bc_gen3ou.pt --opponents greedy maxdamage -n 1000
```
B3. DAgger labels: the network plays, the search (with the best judge) labels its decisions (~4-5 h per 1000 games;
resumable):
```
python -m battle_bot.collect_search --games 1000 --workers 8 --base-checkpoint checkpoints/net_ah_it1.pt --play network --value checkpoints/value_it1.json --out data/search/dagger1
```
B4. Train on them, then check alone and inside the search (~15 min + 15 min + ~1 h):
```
python -m battle_bot.train_bc --data data/search/dagger1 --init checkpoints/net_ah_it1.pt --epochs 4 --batch-size 512 --lr 1e-4 --num-workers 4 --device cuda --out checkpoints/net_ah_it2.pt
```
```
python -m battle_bot.compare --checkpoint checkpoints/net_ah_it2.pt --vs-checkpoint checkpoints/net_ah_it1.pt --opponents greedy -n 1000
```
```
python -m battle_bot.search_eval --games 400 --workers 8 --policy-checkpoint checkpoints/net_ah_it2.pt --value checkpoints/value_it1.json
```
Repeat B3 / B4 with the newest network while the network-alone result improves.

If any command aborts with "Fatal Python error: Aborted" or "OMP: Error #15" (Windows + Anaconda: numpy's MKL and
PyTorch each load an OpenMP runtime), run `$env:KMP_DUPLICATE_LIB_OK = "TRUE"` in that PowerShell window first.

How to read: a single 1000-game compare has +-3 points, a 400-game search_eval +-4.4; treat smaller differences as
noise. The search bot needs the engine's battle object (it copies it and re-draws everything the bot has not seen),
so it runs in `search_eval`; the web lobby plays the network alone.

---

## 6. RL battle bot: random rule sets

Random rule sets use teams of 1-6 Pokemon, so games are shorter and every step is faster. Delete old outputs and run
the gate first (section 5). Search labels (collect_search) currently support a fixed preset only, so this pipeline is
cloning + optional PPO. ~3-6 h.

Collect teacher games under a new random rule set each game: ~1 M decisions (~15 min):
```
python -m battle_bot.collect_bc --games 10000 --workers 8 --random-rules-share 1.0 --maxdamage-share 0.25 --out data/bc/random
```

Behaviour cloning (GPU ~10-20 min; CPU only: `--num-workers 2 --device cpu`, ~1-2 h):
```
python -m battle_bot.train_bc --data data/bc/random --epochs 12 --batch-size 512 --lr 5e-4 --num-workers 4 --device cuda --out checkpoints/bc_random.pt
```

Evaluate the clone on random rule sets, 300 games per opponent (~5 min), and on gen 3 OU (does it transfer?):
```
python -m battle_bot.compare --checkpoint checkpoints/bc_random.pt --rules random -n 300
```
```
python -m battle_bot.compare --checkpoint checkpoints/bc_random.pt -n 300
```

PPO sanity run (20 updates, ~10 min), then the main run (300 updates, ~2-3 h):
```
python -m battle_bot.train_ppo --init checkpoints/bc_random.pt --updates 20 --current-prob 0 --heuristic-prob 1 --hp-reward 0.2 --random-rules-share 1.0 --workers 7 --device cuda --checkpoint-dir checkpoints/ppo_random_sanity
```
```
python -m battle_bot.train_ppo --init checkpoints/bc_random.pt --updates 300 --hp-reward 0.2 --random-rules-share 1.0 --workers 7 --device cuda --checkpoint-dir checkpoints/ppo_random
```

Progress, head to head against the clone, final report:
```
python -m battle_bot.compare --checkpoint checkpoints/ppo_random/best.pt --rules random -n 400
```
```
python -m battle_bot.compare --checkpoint checkpoints/ppo_random/best.pt --vs-checkpoint checkpoints/bc_random.pt --opponents greedy --rules random -n 300
```
```
python -m battle_bot.train_eval --checkpoint checkpoints/ppo_random/best.pt -n 500
```

---

## Notes for both pipelines

- Collection resumes: to add games, raise `--games` (e.g. 20000) and re-run into the same folder, then clone again.
- Collection is CPU-bound and cloning mostly GPU-bound, so one dataset can collect while the other clone trains. Run
  the self-play trainings one after the other: both are CPU-bound, in parallel each takes twice as long.
- Each PPO update line shows the learner's win rate in that batch (a mix of opponents, so it is not comparable with
  the evaluations), collection time and the PPO metrics. Healthy: `approx_kl` around 0.001-0.02 (it is the k3
  estimate, never negative), `clip_frac` below ~0.2, `entropy` roughly flat, `epochs` usually 2-4. The first 5 updates
  only train the value head (`policy 0`), because the shaped reward changes what the critic must predict. An update
  stops its passes early when `approx_kl` passes 1.5 x `--target-kl`.
- `--hp-reward` (default 0, 0.2 in the commands above) adds potential-based shaping on (our HP fractions - theirs):
  the optimal policy is unchanged, the critic just gets a dense baseline. `--faint-reward` is an older, sparser
  alternative.
- Opponent mix: `--current-prob` (self-play), `--heuristic-prob` (bots), the rest past checkpoints (self-play while
  none exist yet). Bots: greedy, maxdamage, random, and the curriculum bots greedy_eps10 / greedy_eps25 / greedy_eps50
  (Greedy playing a random legal move 10 / 25 / 50% of the time). Games come in pairs: same opponent, same teams, the learner on each side in turn.
- `--anchor-kl` (default 0.02) penalises drifting away from the starting clone; the update lines show it as
  `kl_anchor`. Raise it (0.05-0.1) if evaluations fall, set 0 to remove it.
- Knobs: `--lr` (default 3e-5), `--target-kl` (0.02), `--value-warmup` (default 5 here), `--entropy-coef` (0.001),
  `--games-per-update` (256, even), `--ppo-epochs`, `--clip-eps`, `--minibatch-size` (512), `--eval-every` (10),
  `--eval-games` (200), `--device`. Bigger `--games-per-update` is the most reliable way to a cleaner gradient.
- Speed: `--workers N` plays the games in N processes (default: CPU cores - 1, up to 8).
