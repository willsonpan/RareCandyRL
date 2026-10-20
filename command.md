# Commands

Run everything from the repository root. The battle bot is built in stages; each stage has its own results folder
under `runs/` and its own section below. Numbers and reasoning are in `README.md`, section "Battle bot".

| Stage | What it adds | Lobby bot | Results |
|---|---|---|---|
| 1 | The original plan: behaviour cloning, then PPO (kept; never beat Greedy) | none | - |
| 2 | Rollout search with the HP rule | Search Bot | `runs/2_search` |
| 3 | Learned position value V (oracle labels, afterstate rankings) | Trained Search Bot | `runs/3_value` |
| 4 | Reinforcement learning on the bot's own games (TD targets; not adopted) | none | `runs/4_rl` |
| 5 | Opponent-set inference (for the Model analyzer) | Model analyzer | `runs/5_inference` |
| 6 | Next: team selection and human play (not built) | - | - |

Stage 1 is in section 5.1, stages 2-5 in 5.2-5.5. Sections 1, 2 and 4 cover setup, tests and the heuristic bots.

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

```
python -m web.server
```

Lobby bots: Random, Max Damage, Greedy, **Search Bot** (rollout search, nothing learned) and **Trained Search Bot**
(the same search, with the value network `checkpoints/vq100k.pt`). The Trained Search Bot is listed only when PyTorch
is installed and its checkpoint exists, so it never quietly plays as the Search Bot. The Model analyzer needs
`checkpoints/infer_v1.pt`.

The search bots' settings come from `checkpoints/bot.json` (or the file named in `$env:RARECANDY_BOT`), a JSON object
keyed by bot id. Without the file, the defaults are used:

```
{"search": "sharp", "search_trained": "sharp:checkpoints/vq100k.pt"}
```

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

## 5. Battle bot stages

Settings below assume 10 cores (`--workers 10`) and a GPU for training when there is one (`--device cuda`). Seed
blocks are listed at the end of the README's "Battle bot" section, so evaluation games never overlap training games.
Data and checkpoints are not in git: regenerate them with the commands here.

### 5.1 Stage 1: behaviour cloning and PPO (the original plan, kept for comparison)

```
python -m battle_bot.collect_bc --games 10000 --workers 8 --out data/bc/gen3ou
python -m battle_bot.train_bc --data data/bc/gen3ou --epochs 5 --out checkpoints/bc_gen3ou.pt
python -m battle_bot.compare --checkpoint checkpoints/bc_gen3ou.pt
python -m battle_bot.train_ppo --init checkpoints/bc_gen3ou.pt --updates 300 --hp-reward 0.2
python -m battle_bot.train_eval --checkpoint checkpoints/ppo/latest.pt -n 500
```

Random rule sets: add `--random-rules-share 1.0` to `collect_bc` and run `compare --rules random -n 300`.

### 5.2 Stage 2: rollout search (HP rule)

Search presets: `fast`, `sharp` (the reported one), `sharp_d1`, `sharp_d3`, `sharp_deep`, `long`. A search spec is
`<preset>[@field=value,...][:checkpoint]`, for example `sharp:checkpoints/vq100k.pt`.

```
python -m battle_bot.search_eval --search-preset sharp --games 800 --workers 10 --seed 7600000 --json runs/2_search/ou_sharp.json
python -m battle_bot.search_eval --search-preset sharp --random-rules-share 1.0 --games 800 --workers 10 --seed 7600000 --json runs/2_search/rr_sharp.json
python -m battle_bot.search_eval --search-preset sharp --opponent maxdamage --games 800 --workers 10 --seed 7600000 --json runs/2_search/rr_sharp_maxdmg.json
python -m battle_bot.paired runs/2_search/rr_sharp.json runs/2_search/rr_sharp_b2.json
```

Speed: `python -m battle_bot.profile_leaf --positions 100 --checkpoint checkpoints/vq100k.pt`.

### 5.3 Stage 3: the learned position value V

1. Labelled games (oracle values of each action, from 2 positions per game):

```
python -m battle_bot.collect_rl --games 100000 --workers 10 --out data/rl/v1
python -m battle_bot.collect_rl --summary data/rl/v1
```

2. Training rows and afterstate rankings:

```
python -m battle_bot.rl_dataset --records data/rl/v1 --out data/rl/v1_enc --workers 10
python -m battle_bot.afterstates --records data/rl/v1 --out data/rl/v1_aft23 --depths 2,3 --workers 10
```

3. Training (GPU, about 70 minutes; the reported network is `checkpoints/vq100k.pt`):

```
python -m battle_bot.train_vq --data data/rl/v1_enc --afterstates data/rl/v1_aft23 --select as_regret --label-batch 32 --lr 3e-4 --dropout 0.3 --weight-decay 0.01 --id-dropout 0.3 --w-z 0.3 --mech nobench --curve 0.25,0.5,1 --out checkpoints/vq100k.pt --json runs/3_value/data_100k/train_v100k.json
python -m battle_bot.train_vq --summarize runs/3_value/ablation
```

4. Games against Greedy and against the Search Bot (paired with the stage 2 baseline):

```
python -m battle_bot.search_eval --search-preset sharp --vq checkpoints/vq100k.pt --random-rules-share 1.0 --games 800 --workers 10 --seed 7600000 --json runs/3_value/games/rr_v100_b1.json
python -m battle_bot.paired runs/3_value/games/rr_v100_b1.json,runs/3_value/games/rr_v100_b2.json runs/2_search/rr_sharp.json,runs/2_search/rr_sharp_b2.json --a-name sharp+V100k --b-name sharp
python -m battle_bot.h2h --a "search:sharp:checkpoints/vq100k.pt" --b "search:sharp" --pairs 400 --random-rules-share 1.0 --workers 10 --seed 7691000 --json runs/3_value/games/h2h_rr.json
```

5. Offline benchmark (QBench, 3,000 fixed positions) and the kill switch (does the value hold when the search keeps
playing its own continuation?):

```
python -m battle_bot.collect_rl --games 3000 --workers 10 --shard-games 20 --labels-per-game 1 --label-rollouts 32 --mix greedy=1,search_fast=1 --seed 30000000 --out data/qbench/v1
python -m battle_bot.qbench --bench data/qbench/v1 --procedures greedy sharp sharp_d1:checkpoints/vq100k.pt --json runs/3_value/qbench_v1.json
python -m battle_bot.qbench --from-json runs/3_value/qbench_v1.json --compare sharp_d1:checkpoints/vq100k.pt=sharp
python -m battle_bot.continuation_check --bench data/qbench/v1 --shards 15 --policy greedy --workers 10 --json runs/2_search/cc_greedy.json
python -m battle_bot.continuation_check --bench data/qbench/v1 --shards 15 --policy fast --workers 10 --json runs/2_search/cc_fast.json
python scripts/cc_rank_shift.py runs/2_search/cc_greedy.json runs/2_search/cc_fast.json
```

6. Adopting a new network: the gate runs paired games against the current one, then a head-to-head; a borderline pass
is confirmed on fresh seeds.

```
python -m battle_bot.gate --candidate checkpoints/vq_cand.pt --current checkpoints/vq100k.pt --out runs/4_rl/r1 --workers 10
```

### 5.4 Stage 4: reinforcement learning on the bot's own games (not adopted)

The RL-stage network kept as evidence is `checkpoints/archive/vq_td_n4.pt`. Its training summary is in
`runs/4_rl/train/` and its gate results in `runs/4_rl/td_n4/`.

```
python -m battle_bot.collect_rl --player "search:sharp:checkpoints/vq100k.pt" --opponents "greedy=75,search:sharp=25" --games 20000 --workers 10 --out data/rl/onp_r1
python -m battle_bot.rl_dataset --records data/rl/onp_r1 --out data/rl/onp_r1_enc --sides player --workers 10
python -m battle_bot.train_vq --data data/rl/v1_enc --afterstates data/rl/v1_aft23 --init checkpoints/vq100k.pt --onpolicy data/rl/onp_r1_enc --onp-target td --td-n 4 --onp-batch 256 --label-batch 32 --w-z 0.3 --weight-decay 0.01 --lr 1e-4 --epochs 6 --patience 2 --select onp_recal --out checkpoints/vq_td_n4.pt
python scripts/onp_calibration.py --onpolicy data/rl/onp_r1_enc checkpoints/vq100k.pt checkpoints/archive/vq_td_n4.pt
python -m battle_bot.gate --candidate checkpoints/archive/vq_td_n4.pt --current checkpoints/vq100k.pt --out runs/4_rl/td_n4 --workers 10
```

### 5.5 Stage 5: opponent-set inference (the Model analyzer)

```
python -m battle_bot.collect_rl --games 50000 --workers 10 --seed 21000000 --random-rules-share 0 --mix "greedy=40,greedy_r=40,eps=10,maxdamage=10" --labels-per-game 0 --out data/rl/ou_inf
python -m battle_bot.infer_data --records data/rl/v1 --out data/inf/v1 --workers 10
python -m battle_bot.infer_data --records data/rl/ou_inf --out data/inf/ou --workers 10
python -m battle_bot.train_infer --data data/inf/v1 data/inf/ou --out checkpoints/infer_v1.pt --json runs/5_inference/infer_v1.json
```

### 5.6 Stage 6: next (not built)

Team selection (a team model or a contextual bandit over candidate teams: one game result attaches to one team
choice, which suits RL), and a check of the lobby bots against human play. No commands yet.

### 5.7 Tests for the battle bot

```
python -m pytest tests/test_search_core.py tests/test_search_presets.py tests/test_vq_net.py tests/test_rl_stage.py tests/test_onpolicy_records.py -q
python -m pytest tests/test_bb_model.py -v
```

---

