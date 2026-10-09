# battle_bot - learned battle bot

All commands (data collection, training, evaluation) are listed in `command.md` at the repository root.

Status: every step is implemented (`tests/test_bb_*.py`, `tests/test_tactical.py`). The lobby's "Trained Bot" plays
`checkpoints/ppo/latest.pt` (or `$RARECANDY_CHECKPOINT`) once it exists. No trained result is shipped: the repository
contains no checkpoints or teacher data, so follow `command.md` section 5 (or 6) from the start.

## One command

`python -m battle_bot.pipeline --profile smoke|quick|full` trains the search's value network by reinforcement learning (TD(lambda) on the
search's own games, iterated), compares search budgets, and exports the result for the lobby's **Search Bot**
(`checkpoints/best/bot.json`). The policy network of the earlier sections is optional (`--with-net`). See `command.md` section 0.

## Components

| Section | Files | Tests |
|---|---|---|
| foundation | `features.py` (encoding incl. the mechanics block, `ActionIndexer`), `model.py` (`BattleNet`), `rollout.py` (games, `Transition`) | `test_bb_features.py`, `test_bb_model.py`, `test_bb_rollout.py` |
| behaviour cloning | `data.py` + `collect_bc.py` (teacher data), `clone.py` + `train_bc.py` (training) | `test_bb_data.py`, `test_bb_clone.py` |
| reward / RL | `ppo.py`: `compute_gae`, `ppo_loss`, `net_policy_fn`, `PPOTrainer.update` (reward: +1 / -1 / 0 at the end of `play_episode`, optional potential-based HP shaping `--hp-reward`) | `test_bb_ppo.py` |
| self-play | `pool.py` (`OpponentPool`), `PPOTrainer.collect_selfplay_batch` / `train`, `train_ppo.py` | `test_bb_selfplay.py`, `test_bb_cli.py` |
| evaluation | `eval.py`, `compare.py`, `train_eval.py` | `test_bb_eval.py`, `test_bb_cli.py` |
| deployment | `agent.py` (`LearnedBot`); `web/bots.py` `TrainedBot` wraps it for the lobby | `test_bb_agent.py` |

Training is sequential: teacher data -> behaviour cloning -> PPO against fixed opponents (sanity check) ->
self-play with the pool. Every command is in `command.md`.

## Teacher data for behaviour cloning

```bash
python -m battle_bot.collect_bc --games 10000 --workers 8 --maxdamage-share 0.25 --out data/bc/gen3ou      # fixed preset
python -m battle_bot.collect_bc --games 10000 --workers 8 --random-rules-share 1.0 --maxdamage-share 0.25 --out data/bc/random   # random rules
python -m battle_bot.collect_bc --games 10000 --workers 8 --random-rules-share 0.3 --out data/bc/mix        # 70/30 mix
```

Random rule sets (`Rules.sample`, bag items switched off unless `--bag-item-kinds` is set) include gen 1-2
mechanics, whose games run about twice as long: ~225 decisions per game, ~1.9 games/s per core, ~57 bytes per
decision on disk (10,000 games: ~2.2 M decisions, ~130 MB, ~1.5 h on one core / ~11 min on 8 workers).

GreedyBot vs GreedyBot on gen 3 OU (fixed preset), both sides recorded (~109 decisions per game), written as
compressed shards of 250 games plus `meta.json` (format in `data.py`). Re-running the command resumes.
``--maxdamage-share 0.25`` puts a Max Damage bot on one side of that share of the games (only Greedy's decisions
are recorded there). Measured on one core with the mechanics block: ~3.4 games/s; disk ~170 bytes per decision.

Reading it back (`battle_bot/data.py`):
- `split_files(folder)` - train / validation split by shard (= by game).
- `ShardStream(files, batch_size=...)` - streams ready-made batches, a few shards at a time: RAM stays at about
  `buffer_shards` x 90 MB per DataLoader worker, whatever the dataset size. Use
  `DataLoader(stream, batch_size=None, num_workers=k)` and `stream.set_epoch(e)` each epoch.
- `load_shards(folder, files=..., expand_rules=False)` + `take(data, idx)` - everything in memory (validation,
  small sets); `expand_rules=False` keeps one copy of each distinct rules vector instead of one per decision.

| Games (gen 3 OU) | Decisions | Disk | RAM: ShardStream (2 shards, per worker) | Time, 8 workers |
|---|---|---|---|---|
| 1,000 | ~100 k | ~16 MB | ~0.4 GB | ~1.5 min |
| 10,000 | ~1.0 M | ~160 MB | ~0.4 GB | ~13 min |
| 50,000 | ~5 M | ~0.8 GB | ~0.4 GB | ~65 min |

Observation: 4,354 numbers (float16 on disk, ~170 bytes per decision compressed). Loading everything with
`load_shards` needs ~8.7 KB per decision, so stream for anything large.

Streaming speed (one process): ~20 k decisions/s at batch 1024; on a GPU use 2-4 loader workers.

## The observation: what the net sees

`features.encode_observation` builds one vector per decision from `engine.observe` only: our active Pokemon and
theirs (move slots in fixed places so they line up with the policy outputs), our 6 and their 6 Pokemon by team
position, the field, and a **mechanics block** (`MECH_DIM` = 67 numbers, from `heuristics.score.tactical_view`):

- the current matchup: damage the foe's best hit does to us, the chance it KOs us, our best hit on them, who moves
  first, the 1v1 damage-race margin, status / weather chip damage, the foe's chance to act;
- per own move slot: expected damage (fraction of the foe's max HP), KO chance, move order including priority, and
  whether a status move would land;
- per team position: the same numbers for switching that Pokemon in (the foe's best hit on it, its best hit on the foe,
  move order, race margin, entry hazard damage).

These are the *mechanics* Greedy's scores are built from (damage formula, stat estimates for hidden foes, speed order),
without the weights that combine them, so the network still has to learn the strategy. Everything comes from public
information; the block is all zeros before a matchup exists (team preview, unrevealed foe).

## Why earlier training runs did not improve (and what was changed)

Measured on the first real run (clone, then PPO): the clone agreed with Greedy on only 64.7% of decisions (47% on
switches), lost to Greedy ~70% of the time, and 100 PPO updates left the evaluations flat while the policy drifted
~0.15 nats away from the clone. Causes and fixes:

| Cause | Fix |
|---|---|
| The raw observation contains no damage / KO / speed numbers; the net had to learn the damage formula from win / loss. The clone was far weaker than Greedy and PPO started from there. In a same-data test (68 k decisions, small MLP) held-out agreement went 63.8% -> 80.6% (switches 38% -> 76%) when the mechanics block was added. | mechanics block (above); behaviour cloning with a decaying learning rate; teacher games partly against Max Damage |
| Opponent mix 50% mirror self-play / ~40% old copies / 10% heuristic bots: ~8 Greedy games per update. Mirror games say nothing about beating Greedy. | default 10% current net / 70% heuristic bots (3 of 4 Greedy) / 20% past checkpoints |
| 64-128 games per update on a win / loss reward: the gradient was mostly noise, and Adam turns noise into a random walk (KL from the clone grew while evaluations stayed flat). | 256 games per update in side-swapped pairs, potential-based HP shaping (`--hp-reward`), advantages standardised over the whole batch (not per 256-sample minibatch), lower-variance KL estimate for early stopping, weaker anchor (0.02) |
| 100-game evaluations have +-9 points of noise: 34% vs 31% was indistinguishable. | 200 games every 10 updates with +- intervals, `best.pt` saved on the best mean evaluation |

## Search-based training (expert iteration)

PPO on the game result could not improve on Greedy: one win or loss says almost nothing about any single decision,
and 256-game batches carry about +-3 points of noise. Search-based training gives every decision its own label.

**How the "reward" works.** There is no per-step reward to assign credit with. For a decision of ours,
`search.py` evaluates each candidate action directly:

1. guess a world: copy the battle and re-draw everything about the opponent we have not seen (`determinize.py`:
   unseen Pokemon replaced by random ones, unseen moves / item / ability of seen Pokemon re-drawn from usage sets);
   the copy looks exactly like the real battle from our side;
2. play the candidate action; the opponent plays what Greedy would play *in that guessed world*; then Greedy plays
   both sides for `depth` more steps (iteration 2+: our side plays the previous network instead);
3. score the final position from our side: **+1 / -1 / 0 if the game ended, otherwise the HP potential**
   (sum of our HP fractions minus theirs, divided by the team size, so in [-1, 1]);
4. `Q(a)` = the mean score over `rollouts` guessed worlds. All candidates use the same worlds and seeds (common
   random numbers), so their difference is not drowned in luck.

The label is the default move (Greedy's, or the previous network's) unless another candidate scores at least
`min_gap` (0.03) higher; the value head learns the chosen move's `Q`, a far less noisy critic target than the game
result. The last decision of each game also keeps the real result. This is approximate policy iteration: the
rollouts evaluate the current policy, the margin rule improves on it, the network distils the improvement, and the
next iteration's rollouts use the improved network.

Why "fair": the first version searched copies of the real battle. It beat Greedy 86.5% (200 games) because it knew
the opponent's hidden team and next move, and training on its labels gained nothing (search_it1: 46.6% against
Greedy, clone 48.6%; it matched its own labels only 49.5% of the time). Diagnosis on 147 positions: hiding the
opponent's move changed the search's choice 44% of the time, and re-running with another seed changed it 27% of
the time (6 rollouts; 8% with 24). Hence: guessed worlds, more rollouts, and the min-gap rule.

Speed (measured on 147 positions, sandbox): rollouts run in rounds of 4 and stop once no candidate can still beat
the default by `min_gap` (1.6x faster, the same choice as all 16 rollouts on every position, ~10 rollouts on average);
decisions where Greedy's best leads its second by 80+ score units keep Greedy's move without search (the full search
never overturned those); no search after turn 100 (stalled games); the last candidate plays on the guessed world
itself instead of another copy. Your 200-game check (78.0% +- 5.7% against Greedy) used the full search; the faster
one makes the same choices.

**Play-time search (the bot that is meant to reach 2:1).** Distilling the search into the network alone gained
nothing on 1000 games of labels (47.7% vs Greedy): only ~18% of labels leave Greedy's move and half of those flip
when re-run with other seeds (measured on 143 positions; 32 extra confirmation rollouts did not change that), so a
network sees too few consistent deviations. The search itself is strong because it averages over many guesses in
the exact position every turn. So the search now plays, with the network inside it (`search_eval
--policy-checkpoint`): the network gives the default move, one candidate and our rollout moves; RL iterations
(`collect_search --base-checkpoint` + `train_bc --init`) improve the network on the search's labels. Labels are soft
by default (softmax of the searched values, temperature 0.03) so noisy gains average out over many positions;
`--targets choice` gives one-hot labels. Guessed worlds are strict: besides unseen Pokemon / moves / item / ability,
the stat spread and exact HP of seen Pokemon are re-drawn (HP from the observed percentage). Sandbox, strict search
with Greedy inside: 42-17-1, 70.0% +- 11.6% over 60 games (about 2.5:1).

**Learned judge (the RL component that drives the search).** Training the policy network never moved it past
Greedy, but the search's strength depends on how it judges the position at the end of each rollout. That judge is
now learned: `value.py` describes a position with a dozen "ours minus theirs" numbers (HP, Pokemon left, active
HP, status, sleep / freeze, who is faster, stat boosts, Spikes, type advantage, and endgame versions of HP and
Pokemon left) and a logistic model turns them into an expected result. `train_value.py` learns it from game
results (every position labelled with how its game ended: Monte Carlo policy evaluation) and iterates: the search
plays with the current judge, the next judge is learned from those games (policy iteration). Sandbox, iteration 0
(1500 Greedy-vs-Greedy games): held-out log loss 0.476 vs 0.489 for the HP rule; search with it vs Greedy:
43-16-1 (71.7%) over 60 games, against 42-17-1 (70.0%) with the HP rule on the same games: no clear
gain yet (iterations on the search's own games untested).

**Network training improvements.** (1) `--action-head` (model.py ActionScorer): one small MLP with shared weights
scores every move slot from that move's own numbers (damage, KO chance, move order, status landing, Greedy's score
and choice flag, plus the matchup) and another every switch slot (the switch-in's matchup numbers), added to the
policy head's logits. Its last layer starts at zero, so `train_bc --init <plain clone> --action-head` starts from
exactly the clone's play; `BattleNet.load(..., action_head=True)` adds it to an old checkpoint. (2) DAgger:
`collect_search --play network --base-checkpoint <net>` lets the network play while the search only labels, so the
labels cover the positions the network itself reaches.

| Step | Command |
|---|---|
| go / no-go: search vs Greedy | `python -m battle_bot.search_eval` |
| labels | `python -m battle_bot.collect_search` (shards with `target_probs`, `search_value`) |
| distil | `python -m battle_bot.train_bc --data <labels> --init <clone>` |

Fair search, measured in the sandbox (one core, 16 rollouts x 4 steps, Greedy's top 3, min gap 0.03, paired
sides): the fair search beat Greedy **31-9 (77.5% +- 12.9%) over 40 games**
(~40 s per game per core). Lower than the privileged search's 87%, as expected, and still well above 50%; it is the
ceiling of what the labels can teach, not what the trained network will reach.

The observation also carries Greedy's own score for each action slot (`features.greedy_block`, 24 numbers), so the
clone starts from Greedy's ranking and the search labels only have to teach it where to deviate. This makes the
learned bot "Greedy plus learned corrections" at play time, which is the intent.

## Self-play speed

`--workers N` plays each update's games in N processes (the mechanics block makes a game ~30% slower than before:
roughly 256 games in ~35 s with 7 workers). Each update also runs on the GPU with `--device cuda`. Evaluation games
use the same workers.

## Tests

One test file per component (`tests/test_bb_*.py`). A function raising NotImplementedError would make its tests
skip ("not implemented yet") rather than fail. Needs PyTorch; without it the files skip.

| Run | Command |
|---|---|
| everything | `python -m pytest tests/test_bb_*.py -v` |
| one component | `python -m pytest tests/test_bb_model.py -v` (features, model, rollout, clone, ppo, selfplay, agent, eval, cli) |
| by section | `python -m pytest -m bc -v` (markers: features, model, rollout, bc, rl, selfplay, agent, eval, cli) |
| quick only | `python -m pytest tests/test_bb_*.py -m "not slow"` |
| one test | `python -m pytest tests/test_bb_ppo.py::test_gae_one_step -v` |
| see why skipped | add `-rs` |
| stop at first failure | add `-x --tb=long` |

Slow tests play or train on full games: the 80-game Greedy vs Max Damage check (~66% expected), fitting the
teacher, one PPO update, and the command-line runs.
