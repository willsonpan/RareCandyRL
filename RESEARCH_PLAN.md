# RareCandyRL: research plan

*Last updated: 2026-10-24, 23:46 (Mac time). Written so that a new agent can generate lever ideas from it alone.*

---

## 0. Start here (for a new agent)

**What the project is.** RareCandyRL is a Pokémon battle bot (Gen 1–3, with later-generation rules added as Gen 3 rules)
that plays well under **any rules**. It combines rollout search over guessed hidden information, an adaptive model of
the opponent's type (rule-based types plus a learned human-style model), a learned value network (V100k, and V2 under
test), and rule-aware team building. The reference opponent is **Kakuna**, Metamon's strongest public agent (a learned
policy trained on human replays). Our bot is evaluated against Kakuna through a façade (`bridge/server.py`) that lets
Metamon's client play against our engine. Heuristic opponents (**Greedy**, **MaxDamage**) are used as sanity checks.

**Where we stand (Oct 24, 2026).**
- The frozen bot (section 2) is the best configuration tested so far. Against Kakuna it scores about **44–47%** in
  mirrored play with the v2 random rules, and **71.8%** in own-team mode (our team model builds our team). Against
  Greedy and MaxDamage it scores 82–92%.
- **No lever tested so far has beaten the frozen bot by a significant margin.** Five Phase 1 search levers (L1–L5), the
  Phase 1 forced-rule tests (R1, R3, `protect_rule`) and the V2 value network all show no clear effect. One candidate is
  still pending: the **split** leaf scorer (2B.4), whose 200-pair screen showed +5.0 ± 6.7 points against whole V2.
- Targets T-C (fixed rules, mirrored, Kakuna ≥ 40%) and T-D (random rules, mirrored, Kakuna ≥ 50%) are **not met**
  (section 1). The gap to Kakuna is real and persistent. In the random-rules block the current frozen bot scores 46% against Kakuna, so Kakuna wins about 54% of games. (`bridge/README.md` reports a 68%-to-32% split at `k=all`, from an earlier configuration.)
- Our bot's advantage over Greedy (about +300 Elo) does not transfer to Kakuna: against Kakuna it is about −130 to −200
  Elo (`bridge/README.md`). The working hypothesis is that search over our own model of the game is not the main thing
  Kakuna does well; Kakuna's learned policy is. Levers that improve the search itself have not moved the Kakuna score.

**What a new idea needs to do to be useful.** Beat the frozen bot against Kakuna, on the same pairs, by a margin that
survives the decision rule in section 3. Ideas that only help against Greedy or MaxDamage are not enough.

**Read these first:** `runs/INDEX.md` (where every result file is), `bridge/README.md` (the façade and the Kakuna
results), and `battle_bot/README.md` (the bot's modules).

---

## 1. Targets

| # | Target | Benchmark | Recorded value | Recomputed (Oct 24) | Goal | Status |
|---|---|---|---|---|---|---|
| T-A | Beat Greedy | mirrored, fixed and random rules | 81.8–85.4% | — | ≥ 75% | ✅ |
| T-B | Beat MaxDamage | mirrored, fixed and random rules | 84.5–91.8% | — | ≥ 75% | ✅ |
| T-C | Kakuna, fixed rules | mirrored, Gen 3 OU | ~32% (31.5–32.1) | **29.8%** (400 pairs, `p1_base_k0`); 31.4% in the v2 control (`p3ctl_k0`, 800 games) | **≥ 40%** | ❌ needs +8 |
| T-D | Kakuna, random rules | mirrored, v1 random-rules block | 45.8% | **46.1%** (400 pairs, `p1_base_kall`) | **≥ 50%** | ❌ needs +4 |

*Discrepancy:* the recorded T-C and T-D values come from earlier runs. The recomputed values come from the files in
`runs/bench/`, and differ by 1–2 points. Both are within the noise of a 400-pair run (section 3). Use the recomputed
values for new comparisons, and reconcile the recorded ones before quoting them.

**Mirrored** means both sides get the same random teams (play only). **Own teams** means our team model builds our team
against Kakuna's competitive team (`RARECANDY_MODEL_TEAM=1`). T-C and T-D stay defined on the existing benchmarks. The v2
rule block (R1–R8) is a **separate** benchmark and never changes T-C or T-D.

---

## 2. The frozen bot (current best)

```
adaptive@model=checkpoints/opp_v2.pt,v2_path=checkpoints/v2_p2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt
```

**Adopted Oct 26 (split leaf scorer, P2.3):** V100k scores the leaves for Greedy-heavy beliefs and V2
(`checkpoints/v2_p2.pt`, the round-1 V2, a copy of `runs/phase2/v2_best.pt`, md5 74c86ec2…) for the others. The
adoption rule was met (P2.1: fresh +7.1 ± 6.4; pooled 400 pairs +6.1 ± 4.6), though the split was picked on the
screen pairs. It replaces the previous frozen spec (V100k as the leaf scorer everywhere, i.e. without `v2_path`), which is
`adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt`. The V2 file lives in `checkpoints/` because `runs/` is gitignored (the reproducibility
rule). Round 2 of expert iteration (P2.2) is the next step; its rescreen is `pace/p22_rescreen.slurm`.

**Components, in order of a decision:**

1. **Belief over the opponent's type** (`battle_bot/adaptive.py`). Four belief worlds track whether the opponent plays
   Greedy, MaxDamage or a human-style policy, from the moves it has made. The learned model `checkpoints/opp_v2.pt`
   supplies the human-style type.
2. **Guessed worlds** (`battle_bot/determinize.py`). Eight worlds are drawn in proportion to the belief weights. Each
   world fills in the opponent's hidden information (sets, items, unseen Pokémon).
3. **Candidates** (`battle_bot/search.py`, preset `sharp`). Greedy's top 6 actions for our side (`candidates=6`).
   Human-style worlds use the learned model for the opponent's first reply, batched.
4. **Rollouts.** Each candidate is played in each world for 2 steps (`depth=2`, `rollouts=8`). Rollout steps after the
   first skip voluntary switches (`rollout_switches=forced`, S1).
5. **Leaf score.** V100k (`checkpoints/vq100k.pt`) scores the leaves when the Greedy weight is at least `v_at`.
   **Default `v_at = 0.8`** (`AdaptiveConfig`). The frozen spec does not set it, so 0.8 is the value used. (An earlier
   version of this plan said 0.6; the code is authoritative.) Below `v_at` the HP rule scores the leaves.
6. **Choice.** The best candidate by mean value over the worlds, if it beats Greedy's default by `min_gap = 0.03`;
   otherwise the default (Greedy's top move). The skip rule is off (`skip_gap = 0` in `sharp`).

**Own-team mode:** the team model `checkpoints/team_v1.pt` builds our team (`RARECANDY_MODEL_TEAM=1`). Our team is then
fixed for the game; the bot plays it as the frozen spec does.

**Reproducibility.** Every file the spec names is in the repository, and paths are repo-relative. The Phase 1 code keeps
this behaviour with every lever off (golden tests: `tests/test_rules_v1_golden.py` and `tests/test_battle_golden.py`).
There is no git tag for the pre-lever code; use the commit history.

---

## 3. Methodology rules

1. **Pair everything.** Compare variants on identical pairs and seeds with `scripts/paired_compare.py`. Each game scores
   1 (win), 0.5 (tie) or 0 (loss) for the search side (`battle_bot/paired.py`). A pair is the same two teams played
   twice with sides swapped.
2. **Noise is large.** Two identical 200-pair runs differed by 6.5 points (2c 35.8% vs rerun 29.2%). Consequences:
   - A single 200-pair run can only detect effects of about 6 points or more.
   - Bases use **400 pairs** (or two pooled 200-pair runs).
   - Several levers are screened at once, so the best-looking one is partly luck (the winner's curse). A screen never
     adopts anything by itself.
3. **Decision rule.** A screen uses **pairs 0–199** of the base, paired against the same pairs. A confirmation uses the
   **unseen pairs 200–399** (`--start 200 --pairs 200`), paired against the base's games on those pairs.
   - screen estimate ≤ −3 points → **drop**
   - screen estimate ≥ +3 points → **"maybe"**: run the confirmation; anything in between is dropped unless it is nearly
     free (cheaper or equal time)
   - **adopt** only when the confirmation's own estimate is positive **and** the pooled 400 pairs have a 95% interval
     above 0 (`paired_compare` prints it)
   - a lever that costs more than 1.5× the thinking time must also show a pooled estimate ≥ +3
   - combinations of adopted levers are confirmed on 400 fresh pairs (step 2A.2)
4. **Development seeds:** rules 7,770,000; battles 7,790,000.
5. **Final-evaluation seeds** (never used for tuning): rules 9,100,000; battles 9,200,000; house 9,250,000.
6. **Pair blocks used so far.** Pairs 0–199: test and screen. Pairs 200–399: confirmation. Pairs 400–1399: V2 training
   data (round 1). Pairs 1400–2399: reserved for round 2 of expert iteration.
7. **Memory and workers.** About 3.5 GB per façade shard; `--shards auto` (3 on the Mac, 4 on an 8-core PACE node).
   Never run engine jobs with many workers during a shard run.
8. **Ports.** Each shard run uses a block of ports starting at `--port-base` (default 8100). Concurrent runs on one node
   must use different bases. Used so far: 8100 (default, rule jobs), 8200+10t (Phase 2 arrays), 8300+ (round 2), 8400
   (split confirmation), 8500+10t (N1 screen).

---

## 4. Completed work

### 4.1 The original eight-step plan

| Step | Result | Status |
|---|---|---|
| 1. Prove opponent modelling is the lever | +22.6 against MaxDamage with an exact model (69.2% → 91.9%) | ✅ |
| 2. Adaptive type-tracker bot | recognises the opponent in about 2–5 moves; 92.6% vs MaxDamage | ✅ |
| 3. Opponent data collection | 230,863 decisions (heuristics, 200 styles, 6 Metamon agents); held out: MediumIL, Alakazam, 20 styles | ✅ |
| 4. Learned opponent model | v2: 52% top-move accuracy on Kakuna (Greedy's move matches 38%); generalises to held-out agents | ✅ v2 in use |
| 5. Learned model in the bot | Kakuna, mirrored: fixed 23.8% → 32.1%, random 32.2% → 45.8% | ✅ |
| 6. Opponent-aware value network V2 (RL) | see section 6 (T1b) | ⏳ Phase 2 |
| 7. Retune the search | width, depth and more worlds: no gain against the stand-in | ✅ dropped |
| 8. Final evaluation | see section 8 | ⏳ Phase 4 |

### 4.2 Random-rules and team track

| Item | Result |
|---|---|
| Heuristics on random rules | 82.0% vs Greedy, 84.5% vs MaxDamage |
| Per-rule effects | too noisy to single out rules |
| Team building against Kakuna's own competitive teams | +15 to +18. Full system: fixed ≈ 32.5% (pooled), random 51.9% (as-is teams 45.9%); random-team control 17.8% fixed |
| Rule-blind repair of Kakuna's teams | implemented; 0 fallbacks |
| Own-team mode, v2 random rules, frozen bot (`p3v100k_ownteam`, pairs 0–199) | **71.8%** (400 games); best single number so far |

### 4.3 Round 1: infrastructure

| Item | Result |
|---|---|
| Parallel façade shards (`scripts/kakuna_shards.py`) | 8–13 games per minute (was 3); memory-aware `--shards auto`; thread limits; 0 restarts |
| Robust client restarts, staggered startup | done |
| Fresh-seed options in all runners | done |
| Profiling | Greedy's scoring in rollouts takes about 68% of the time (switch scoring about 40%) |
| Temperature calibration of the opponent model | T ≈ 1.2; worse on Kakuna; dropped |

### 4.4 Round 2: screens (against the pooled base)

| Change | Result | Decision |
|---|---|---|
| S1: cheaper rollouts (`rollout_switches=forced`) | ≈ 0, 33% faster | ✅ adopted |
| B1: set inference (against Kakuna's own teams) | ≈ −5 | ❌ (retested on mirrored teams as L1) |
| C4a: team chosen against a metagame sample | ≈ −1 | ❌ |
| C1: opponent model v5 (agreement flags) | ≈ 0 | ❌ |
| Base calibration | identical runs differ by up to about 6.5 points | → 400-pair bases |

### 4.5 Lessons so far

- The gains come from **modelling the opponent at all**, **team building** and **rule awareness**.
- Better opponent-model accuracy, calibration, metagame team selection, wider or deeper search, V2 log-loss, and the
  Phase 1 search levers do not add strength against Kakuna.
- Against Kakuna the leaves are scored by V100k (above `v_at`) or the HP rule (below it), and candidates are limited to
  Greedy's top 6. Both have now been varied (Phase 1 L2–L5, Phase 2 split), without a clear gain.

### 4.6 Phase 1 search screens, rule tests and Phase 2 data (Oct 23–24, 2026)

**Phase 1 search levers, Kakuna k0, pairs 0–199, paired against the base on the same pairs** (`runs/bench/kakuna_vs_b_p1_*`):

| Lever | Spec | Score (lever vs base) | Difference ± 95% | Decision |
|---|---|---|---|---|
| L2 learned candidates for our side | `own_top=2` | 29.8% vs 30.8% | −1.0 ± 5.2 | dropped (no screen reached +3) |
| L3 weighted opponent replies | `reply_k=2` | 32.0% vs 30.8% | +1.2 ± 5.4 | dropped |
| L4 endgame deepening | `endgame=2` | 29.2% vs 30.8% | −1.5 ± 5.1 | dropped |
| L5 lower min_gap | `min_gap=0.01` | 30.9% vs 30.8% | +0.1 ± 5.5 | dropped |
| L1 set inference on mirrored teams | `infer_path=checkpoints/infer_v1.pt` | 28.5% vs 30.8% | −2.2 ± 5.3 | dropped |

The base k0 score over 400 pairs is 29.8%. No lever reached +3, so none went to confirmation.

**Forced-rule tests** (400 pairs, k0, v2 rule list; control 31.4%, `p3ctl_k0`):

| Test | Score | Difference ± 95% | Decision |
|---|---|---|---|
| R1 `category_rule=by_move` | 35.1% | +3.7 ± 4.2 | not adopted |
| R3 `status_immunities=modern` | 30.4% | −0.9 ± 4.0 | not adopted |
| `protect_rule=gen2` (v1 rule) | 30.8% | −0.6 ± 3.8 | not adopted |

**Comparators on the v2 random-rules block, pairs 0–199** (the frozen bot is the reference):

| Bot | Score | vs frozen bot (paired) |
|---|---|---|
| Frozen bot (`p2v2_adaptive_kall`) | 44.0% | — |
| Greedy (`p2v2_greedy_kall`) | 29.9% | −14.1 ± 5.7 |
| Original bot, `search:sharp:checkpoints/vq100k.pt` (`p2v2_original_kall`) | 34.5% | −9.5 ± 5.8 |

Also run but **not compared here**: `p2v1_greedy_kall` and `p2v1_original_kall` (30.6%, 31.0%). Their rule block was not
verified against the v2 block, so do not pair them with the v2 bot. The v1 frozen bot (`p1_base_kall`) scored 45.0% on
pairs 0–199 (46.1% over 400 pairs), with no clear difference from the v2 frozen bot (44.0%).

**Phase 2 data (2B.1):** 2,000 Kakuna games on pairs 400–1399 (4 tasks × 500 games, frozen bot, v2 kall). Scores
42.0%, 43.8%, 44.6%, 46.4%. Tasks 2 and 3 were rerun after a port collision (both on one node).

**V2 training (2B.2–2B.3):** `cfg_calib` chosen by validation log-loss (0.530 vs 0.538 for V100k; `cfg_head_lr1e-5`
0.534; `cfg_all_lr1e-5` 0.538). Independent test log-loss 0.512 vs 0.539 for V100k (the test games are pairs 0–199 of the
frozen bot's logs, which are also the screen pairs; V2 was not chosen on them).

**Own-team baseline** on v2 (pairs 0–199): frozen bot 71.8%, V2 70.8%.

---

## 5. Phase 1: play-strength levers and rule expansion (status: done, levers dropped)

### Track T1: play strength (targets T-C and T-D)

| Step | What | Status |
|---|---|---|
| 1.1 | Freeze the base spec | done (section 2) |
| 1.2 | **Base runs**, mirrored, 400 pairs, fixed (k0) and random (kall), L7 on | done (`p1_base_k0`, `p1_base_kall`) |
| 1.3 | **L7 outcome logging**: `RuleSweep.build` attaches the pair/swap/k assignment; the bot logs each decision; `scripts/l7_join.py` attaches each game's result | done, on in every later run |
| 1.4 | **L2** learned candidates for our side | implemented, tested, screened, dropped |
| 1.5 | **L3** weighted opponent replies | implemented, tested, screened, dropped |
| 1.6 | **L4** endgame deepening | implemented, tested, screened, dropped |
| 1.7 | **L5** lower `min_gap` | implemented, tested, screened, dropped |
| 1.8 | **L1** set inference on mirrored teams | implemented, tested, screened, dropped |
| 1.9 | Tests | done (per lever: defaults unchanged, legal actions, logging format, join) |
| 1.10 | Screens, k0, pairs 0–199 | done (section 4.6) |
| 1.11 | Confirmations | not needed (no lever reached +3) |

**Spec fragments** (added to `sharp@rollout_switches=forced`): L2 `,own_top=2`; L3 `,reply_k=2`; L4 `,endgame=2`
(`endgame_cap=60`; rollouts continue past `depth` while both sides have ≤ 2 Pokémon); L5 `,min_gap=0.01`; L1
`,infer_path=checkpoints/infer_v1.pt`.

**L7 decision log** (`--decision-log DIR` on `kakuna_shards.py`, or `RARECANDY_DECISION_LOG`): one record per decision
(zlib-compressed pickle, one file per server process): encoded state from our side, legal-move mask, chosen and Greedy's
slot, search value, belief weights, last-12 opponent agreement flags, the leaf used (`leaf`: `v100k`, `v2` or `hp`), and
the game's `(k, pair, swap)`. Logging never changes a decision (tested) and never stops a game.

### Track T2: rule expansion R1–R8 (later-generation mechanics as Gen 3 rules)

**Design constraints:**
- **No new names.** No new moves, items, abilities, species or types, so Metamon's client stays on `gen3ou`.
- **Every new rule defaults to Gen 3 behaviour.** All presets play exactly as before.
- **Versioned rule list.** `RARECANDY_RULE_SET=v1` (default) draws exactly as before; `v2` also draws R1–R8. The v1
  random-rules block stays byte-identical (test: the rule draws of pairs 0–199 are unchanged).
- **The rule vector keeps its length.** `RuleField.in_vector` (default True) is False for the new fields, so every
  existing checkpoint keeps working. R1 reuses the existing `category_rule` field.

| Rule | Field | Values (default first) | What it changes | Status |
|---|---|---|---|---|
| **R1** Physical/special split (Gen 4) | `category_rule` | `by_type`, `by_move` | category from the move, not its type; Hidden Power always Special under `by_move` | implemented, tested; forced test +3.7 ± 4.2 (not adopted) |
| **R2** Modern power and accuracy (Gen 6+) | `move_numbers` | `gen3`, `modern` | patch table of base power and accuracy for pool moves (`data/raw/moves_current.json` → `move_patch_modern.json`) | implemented, tested |
| **R3** Status immunities (Gen 6–7) | `status_immunities` | `gen3`, `modern` | powder moves fail on Grass types; Electric types cannot be paralysed. Outside the rule vector | implemented, tested; forced test −0.9 ± 4.0 (not adopted) |
| **R4** Sandstorm Sp. Def. boost (Gen 4) | `sand_spdef_boost` | False, True | Rock ×1.5 Special Defense in sand | implemented, sanity-tested |
| **R5** Hidden Power at 60 (Gen 6) | `hidden_power_power` | `variable`, `fixed60` | Hidden Power base power 60 | implemented, sanity-tested |
| **R6** Modern Knock Off (Gen 6) | `knock_off_rule` | `gen3`, `modern` | 65 power, ×1.5 vs a removable item | implemented; targeted test 36 of 120 games differ, win rate −3.3 ± 8.0 vs Greedy (no significant effect at this size). Knock Off is on a team in only about 2.5% of pairs, so random runs rarely reach it |
| **R7** Weather from abilities lasts 5 turns (Gen 6) | `ability_weather_turns` | `permanent`, `five` | ability-started weather ends after 5 turns | implemented, sanity-tested |
| **R8** Type-scaled Spikes | `spikes_damage` | `fixed`, `type_scaled` | switch-in chip scales with Ground effectiveness | implemented, sanity-tested |

**Protect rule** (v1 rule, `protect_rule=gen2`): forced test −0.6 ± 3.8, not adopted.

**Forced-rule mechanism:** `RARECANDY_FORCE_RULE="key=value,..."` (`bridge/rule_sweep.py`: `parse_forced`,
`force_rules`). The paired design uses the same seeds and teams, changing only the forced rule. 11 tests
(`tests/test_rule_force.py`).

**Steps:** 2.1 patch table (done), 2.2 rule schema (done), 2.3 engine (done), 2.4 Greedy and features (done), 2.5 versioned
sweep (done), 2.6 per-rule tests (done), 2.7 engine sanity (done), 2.8 façade smoke under v2 (done).

### Phase 1 timing (as measured)

Throughput depends on the machine and the shard count, so check the run logs for current numbers. The base k0 run took
534 minutes on the Mac, against about 80 expected. The extra time came from a stall of about 4 hours at about 1 game per
minute, whose cause was not identified (the stall is visible in the run log at `runs/bench/p1_base_run.log`).

---

## 6. Phase 2: combine, value network, new benchmark

### T1: combine and confirm

| Step | What | Status |
|---|---|---|
| 2A.1 | Combine the Phase 1 winners into one spec | not possible: no Phase 1 lever was adopted |
| 2A.2 | Confirm the combination on 400 fresh pairs | not run (nothing to combine) |
| 2A.3 | Check interactions if a combination underperforms | not run |

### T1b: V2, the opponent-aware value network (step 6)

| Step | What | Status |
|---|---|---|
| 2B.1 | **Data:** L7 logs of the frozen bot on pairs 400–1399 (4 PACE nodes), joined to outcomes | done: 2,000 games, 24,845–25,951 decisions per task |
| 2B.2 | **Model:** `encode_state` features, belief summary, rule vector → win probability; initialised from V100k | done (`battle_bot/value2.py`, `battle_bot/v2_train.py`) |
| 2B.3 | **Training:** binary cross-entropy on outcomes; configurations `cfg_calib` (scale and bias on V100k's logit), `cfg_head_lr1e-5`, `cfg_all_lr1e-5`; picked by validation log-loss | done. `cfg_calib` picked. `runs/phase2/v2_best.pt` |
| 2B.4 | **Integration:** `adaptive@v2_path=<ckpt>`: V100k leaf for Greedy-heavy beliefs (weight ≥ `v_at`), V2 leaf for the other beliefs, HP rule if no V2 | built and tested (`tests/test_adaptive_v2_leaf.py`); smoke game ran (78 V2 decisions, 58 V100k) |
| 2B.5 | **Screens:** stand-in (engine), then Kakuna k0 and kall, 200 pairs | done (below) |
| 2B.6 | **Expert iteration:** generate search-value targets with the chosen bot, retrain, rescreen | hooks ready (`ROUND`, `SPEC` in `pace/phase2_data.slurm`; `SPEC` is a full spec string; round 2 uses pairs 1400–2399). **Not run.** Waits for P2.1 |

**Results (PACE, Oct 24; each paired on the same pairs):**

| Comparison | Result (ours; difference ± 95%) |
|---|---|
| Screen, pairs 0–199: V2 vs V100k | 43.0 vs 44.0: −1.0 ± 5.8 |
| Confirm, pairs 200–399: V2 vs V100k | 43.4 vs 46.6: −3.2 ± 5.5 |
| Own-team, V2 vs V100k | 70.8 vs 71.8: −1.0 ± 5.1 |
| Split (2B.4) vs whole V2, screen, pairs 0–199 | 48.0 vs 43.0: +5.0 ± 6.7 (not significant alone) |
| Engine stand-in, V2 vs V100k, 400 pairs | 47.7% ± 2.3 (borderline below 50%) |
| Log-loss, independent test games, V2 vs V100k | 0.512 vs 0.539: gain 0.027 ± 0.016 |
| Log-loss, validation games, V2 vs V100k | 0.530 vs 0.538: gain 0.008 ± 0.016 (not significant) |

**Decision (Oct 24):** V2 as the leaf scorer is **not adopted**. Its log-loss gain has not produced more games won. The
split (2B.4) is the one open candidate, and goes to the confirmation in T1c.

*Earlier, validation-only tests (80 games, not significant):* V100k scored 0.430 log-loss on validation (constant 0.726);
fine-tuning every configuration tried (all parameters, head only, lr 1e-3 / 1e-4 / 1e-5) made validation worse; the
calibration (scale and bias on the logit) also made it worse (0.490). Validation at this size was too noisy to choose
between them.

### T1c: next steps for Phase 2 (decided Oct 24)

| Step | What | Rule and resources | Status |
|---|---|---|---|
| P2.1 | **Split confirmation:** the split spec on fresh pairs 200–399 (`pace/phase2_split_confirm.slurm`), paired against the whole-V2 confirmation and the pooled 400 pairs | adopt only if the confirmation's own estimate is positive **and** the pooled 400-pair interval is above 0. One node, about 35 minutes | **run (PACE, Oct 24, 23:47).** Confirmation +7.1 ± 6.4 vs whole V2 (pairs 200–399); pooled 400 pairs +6.1 ± 4.6 (interval +1.5 to +10.7). **Rule met**, with a caveat: the split was picked on the screen pairs 0–199, so the fresh confirmation alone is the clean estimate, and its interval includes 0 |
| P2.2 | **Expert iteration, round 2 (2B.6):** after P2.1 only. Data with the chosen spec (`ROUND=2`, pairs 1400–2399), retrain on rounds 1 and 2 (`ROUNDS="1 2"`), rescreen on pairs 0–199 | four nodes, about 40 minutes each. Waits for P2.1, since its data uses the spec that P2.1 chooses | **Run (PACE, Oct 26–27)**: round-2 V2 under the split, pairs 0–199: 49.5% vs 48.0% for the round-1 split, +1.5 ± 6.3 (no clear difference; below the +3 screen bar, so no fresh confirmation). **Round 1 stays frozen.** Setup: data `ROUND=2 SPEC=… sbatch --export=ALL pace/phase2_data.slurm` (header of that file), then `ROUNDS="1 2" sbatch pace/phase2_train.slurm`, then `sbatch pace/p22_rescreen.slurm` (chained with `--dependency=afterok`) |
| P2.3 | **Decide Phase 2:** adopted → the split is the frozen-bot candidate; not adopted → Phase 2 closes with V2 unused | — | rule met (P2.1); **awaiting the decision** (adopting changes the frozen bot) |
| P2.4 | **2C.4 retrain with the extended rule vector** | not needed: the rule tests showed no effect. Revisit only if V2 falls behind under the new rules | not needed |

**Concurrency:** P2.1 can run at the same time as the N1 screen (section 7, T1d) and as work on the Mac. P2.2 must wait
for P2.1.

### T2: the new benchmark (v2 random rules: Gen 3 plus R1–R8)

| Step | What | Status |
|---|---|---|
| 2C.1 | v2 random-rules block (`RARECANDY_RULE_SET=v2`, kall): frozen bot, Greedy and the original bot, mirrored | done (`p2v2_adaptive_kall`, `p2v2_greedy_kall`, `p2v2_original_kall`; pairs 0–199 for the comparison) |
| 2C.2 | Compare with the v1 block: does Kakuna lose more under v2? (`scripts/rule_gain.py` per rule) | partly: the v1 frozen bot and the v2 frozen bot are within noise (45.0% vs 44.0% on pairs 0–199). Per-rule analysis not recorded as run |
| 2C.3 | Own-team variant on v2 (team model plus rule-blind repair) | done: frozen bot 71.8%, V2 70.8% (pairs 0–199) |
| 2C.4 | Retrain with an extended rule vector (`in_vector=True`) | not needed (section P2.4) |
| 2C.5 | More later-generation rules, if the v2 gap is promising | not started; see section 10 |

---

## 7. New levers (T1d)

These come from outside the original plan. Each is screened with the section 3 decision rule. None has been screened yet
except N1's smoke runs (no signal, 4 pairs each).

| ID | Lever | What | Status (Oct 24) | Where | Next step |
|---|---|---|---|---|---|
| N1 | **Root combination rule** | combine the per-world values by vote, median or lower confidence bound, not only the mean (targets strategy fusion) | **implemented** (`SearchConfig.root_agg` = `mean`, `vote`, `median`, `lcb`; `root_z`); 10 tests (`tests/test_root_agg.py`); smoke run in head-to-head (4 pairs each, no signal) | `battle_bot/search.py`: `root_top` | **screened (PACE, Oct 25; `pace/n1_root_screen.slurm`)**, pairs 0–199 vs `n1_base`: vote +0.6 ± 5.5, median −0.1 ± 5.7, lcb +0.6 ± 5.9. No clear difference; **not adopted** |
| N2 | **Differential test of the search model** (not a bot lever) | run the Showdown harness on many battles to find model bugs | **run:** 2,000 Gen 3 OU battles (1,428 to the end, 572 to the cutoff) and 500 Gen 2 OU battles (169 and 331). **0 mismatches**, about 205,000 transitions. Limit: Showdown has no R1–R8, so the rules are not covered | `tests/showdown_differential/run.py` (Mac) | extend coverage: checks of R1–R8 against their definitions |
| N3 | **Log mining of losses** (not a bot lever) | group L7 decisions by game; win rate against departures from Greedy, game length, V-leaf use, opponent type | **implemented and run** (`scripts/loss_mining.py`, 3 tests). 2,000 Phase 2 games: win rate 44.2% ± 2.2. Departure quartiles: 54.3% → 48.1% → 40.4% → 33.8% (lowest to highest). Lost games deviated more in turns 20–39 (5.8 vs 4.3 per game). **Correlational:** longer games have more decisions and lost games are longer | `runs/phase2/loss_mining_p2data1.json` | controlled test **built** (Oct 26): `search_off=20-39` turns search off in those turns (`tests/test_n3_window.py`), one arm vs `n1_base` on pairs 0–199 (`pace/n3_midgame_screen.slurm`). **Run (PACE, Oct 26): search off in turns 20–39 scores 38.9% vs 45.0% for `n1_base`, −6.1 ± 5.5 (worse).** Midgame search helps; the midgame departures from Greedy are not a cause of losses to remove |
| N4 | **Damage-based inference of the opponent's spread and item** | extend set inference so each observed hit narrows the unseen EVs, nature and item | not implemented | — | Mac, then engine screen |
| N5 | **Learned rollout policy** | distil the opponent model into a fast rollout policy (Greedy's scoring takes about 68% of rollout time) | not implemented | — | engine screen, then Kakuna. First if the N3 midgame finding holds |
| N6 | **Outcome-trained team selection** | train the team builder on game results (the deferred C4b). Own-team mode reached about 71% | not implemented; deferred (section 10) | — | PACE |
| N7 | **Information gathering** | value moves that reveal the opponent's set, not only their immediate damage | not implemented (a change to the search objective) | — | later |

**Recommended order (as of Oct 24):** run N1's screen with P2.1; start N4 or N5 once the N3 midgame finding has a
controlled test.

### 7.1 Seven larger ideas (Oct 25)

Generated after the Phase 1 levers were dropped, to answer "what could significantly improve the bot", ignoring minor
constraints except those that cannot be removed (no human data for random rules). They are labelled I1–I7 here so they
do not clash with the lever IDs N1–N7 above.

| ID | Idea | What | Status (Oct 25) | Blocker or next step |
|---|---|---|---|---|
| I1 | **Kakuna-taught move prior** | use a prior over our moves, trained on Kakuna's choices, to rank candidates and to pick rollout moves | **dropped (Oct 26): screened, no gain, not adopted** (vs `n1_base`, pairs 0–199: candidates only −2.6 ± 5.5 points; rollouts −6.5 ± 5.9, worse; both −5.5 ± 5.5; none clears the +3 rule. Learnability gate (seed 0) passed, but narrowly: top-move agreement with Kakuna 27.2% vs 24.6% baseline (gain +2.5, CI +0.6 to +4.6); KL gain −0.043 (CI −0.060 to −0.027); 600/150/250 games, 47,382 rows; early stop at epoch 4. Seeds 1 and 2 (same data): seed 1 passes (top gain +3.4, CI +1.4 to +5.2; KL CI −0.084 to −0.053); seed 2 fails (top gain +1.6, CI +0.05 to +3.4; KL CI −0.057 to +0.001, upper bound above zero; early stop at epoch 1). A weak signal that is not stable across seeds, which did not translate into search gain): `SearchConfig.prior` (the prior plays our side in the rollouts), `prior_top` (its top-N actions join the candidates), `prior_rollout=0` (candidates only); `battle_bot/student_policy.py`; default off, so the frozen spec is unchanged. Data: `pace/i1_data.slurm` (20 shards × 50 games, Kakuna's probabilities with the engine features, pairs ≥ 1000). Gate: `pace/i1_train.slurm` (`scripts/phase2_learn.py`, seed 0 is the prior). Screen only if the gate passes: `pace/i1_screen.slurm` (cand / roll / both vs `n1_base`, pairs 0–199). Overlap: L2 (dropped) and C1 (not adopted) are close to the candidate arm, so the rollout arm is the new test |
| I2 | **Kakuna critic as leaf evaluator** | score search leaves with Kakuna's critic instead of the V network | **dropped as a leaf oracle (Oct 26)**: the critic beats the HP rule, but is not clearly better than the V network, and the oracle costs days (`scripts/probe_kakuna_critic.py`, `scripts/critic_probe.sh`, `scripts/critic_v_join.py`, `scripts/critic_probe_check.py`, `bridge/server.py --decision-value`, `pace/critic_probe.slurm`; tests in `tests/test_critic_probe.py`) | PACE 400 games, 19,126 decisions (Kakuna won 223, lost 177), joined to the V network on the same decisions. AUC: critic 0.824 [0.792, 0.855]; HP rule 0.791 [0.753, 0.827]; V network 0.842 [0.814, 0.872]. Critic minus HP +0.034 [+0.008, +0.058]; V network minus HP +0.052 [+0.023, +0.079]; V network minus critic +0.018 [−0.008, +0.046] (includes 0). Out-of-fold gains over HP: critic +0.042 [+0.026, +0.061]; V network +0.061 [+0.040, +0.085]; V network over critic +0.036 [+0.018, +0.054]; critic over V network +0.016 [+0.007, +0.030]. Caveats: the V network reads the full engine state, hidden information included, so it is an upper bound for its leaf use; the critic sees only Kakuna's view. The critic's state value and the chosen action's Q coincide (correlation 0.9999) because Kakuna's policy is near-deterministic (median chosen probability 0.97), so the two critic signals are one. The earlier 200-game run without the V network (critic minus HP +0.042 [−0.003, +0.086]) is superseded. Next idea: I1 (move prior) |
| I3 | **AlphaZero-style loop** | the search's own visit counts and values become training targets for a policy and value net, repeated | not started | the existing expert iteration (round 2) is the closest; a new loop needs a stable teacher first |
| I4 | **Faster search** | cut the rollout cost: Greedy's scoring takes about 68% of rollout time (see N5) | profiled Oct 26 (40 decisions): Greedy's `base_action` is about 51% of search time, not 68%; a per-state `_best_hit` cache already exists (about 70% hits); battle cloning about 14%. **Rollout-count screen (PACE, Oct 27; `pace/rollouts_screen.slurm`, adopted split, pairs 0–199 vs the 8-rollout split):** rollouts=4: 39.8% vs 48.0%, −8.2 ± 6.0 (worse); rollouts=16: 48.0% vs 48.0%, +0.0 ± 6.2 (no gain). Halving the search costs games, but doubling it adds nothing, so more search is not the lever at this budget. I4 is therefore not worth building for strength. Not started. A speedup needs a bit-exact equivalence test, and only pays off if the saved time buys more rollouts |
| I5 | **Equilibrium root (Nash over replies)** | in each guessed world our candidates and the opponent's replies play a zero-sum game; the root plays the candidate with the largest equilibrium weight | **not adopted** (screened Oct 25; confirmed on fresh pairs, pooled 400 pairs: no clear difference from control or base) (`SearchConfig.root_game` = `none` or `nash`, default `none`; `solve_row_mix`, `nash_top`; 13 tests in `tests/test_root_game.py`) | screen and confirmation results below |

**I5 screen result (pairs 0–199, v2 kall, 200 common pairs each):**

| Arm | Win rate vs Kakuna | Paired difference vs n1_base (frozen) | Paired difference vs ctl (reply_k=2) |
|---|---|---|---|
| `n5_ctl` (reply_k=2, no game) | 44.2% | −0.8 ± 5.7 | — |
| `n5_nash2` (reply_k=2, game) | 47.8% | +2.8 ± 5.7 | +3.5 ± 5.8 |
| `n5_nash1` (reply_k=1, game) | 46.4% | +1.4 ± 5.9 | — |
| `n1_base` (frozen) | 45.0% | — | — |

Reading: no arm reaches the screen's ±3 decision bar against the frozen base with an interval clear of 0. `nash2` is the
only arm whose point estimate is at or above +3, and only against its own control (+3.5, interval includes 0). Under the
section 3 rule (confirm on fresh pairs before adoption), `nash2` is a confirmation candidate, not an adopted lever.

**Confirmation (decided Oct 25):** `pace/n5_confirm.slurm` runs `n5conf_base`, `n5conf_ctl`, `n5conf_nash2` on fresh
pairs 200–399 (ports 9400–9420). Run on PACE (job 14423852, completed).

| Comparison | Pairs | Result |
|---|---|---|
| `n5conf_nash2` vs `n5conf_ctl` | 200–399 | −1.4 ± 6.0 |
| pooled `nash2` vs `ctl` | 0–399 | 47.3% vs 46.2%, +1.1 ± 4.2 |
| pooled `nash2` vs frozen base | 0–399 | 47.3% vs 46.5%, +0.8 ± 4.1 |

Decision: **not adopted.** The fresh-pair run gave a negative point estimate, and the pooled intervals include 0 against both
the control and the base. The code stays behind `root_game` (default `none`).
| I6 | **Exploiter agents** | train agents to beat the current bot, then train the bot against them | not started | PACE training budget; a fixed exploiter set would be needed for a fair comparison |
| I7 | **Team builder on search-piloted games** | choose teams using games played by the search bot (extends N6) | not started | depends on N6's outcome-trained team selection |

**I5 details.** With one reply per world (the frozen bot, `reply_k` = 1), each world's game has one column, so the
equilibrium is just the best candidate in that world: a fractional vote. The game only differs from the mean when
`reply_k` > 1 (the top replies are weighted by probability in the mean, but the game treats them as the worst case the
opponent can choose). Fictitious play (400 rounds, deterministic, column player starts from one pseudo-count per column)
gives the mix; it is approximate for games with several columns. Weights are not used in the game: this is the
zero-sum reading of the opponent, which is the point of the lever. Expect a difference only where the replies disagree.

**I2 decision (Oct 25: probe first).** Using Kakuna's critic at search leaves requires (a) a conversion of our engine's
battle state into Metamon's observation tokens for each side, and (b) the recurrent state carried along each rollout
path. Both are days of work with an uncertain payoff, so the first step is a probe: log Kakuna's critic values for its
legal actions at states from real Kakuna games (no search change), and compare them with our leaf scores on the same
states. If the critic's values do not track outcomes, the leaf oracle is dropped before any adapter is built.

**I2 probe, as built.** The client (`scripts/probe_kakuna_critic.py`) hooks amago's `Agent.get_actions` and the state
embedding, and computes Kakuna's Q for all 13 actions with the same code as the ensemble's critic scoring. Each row
also has the HP rule from Kakuna's side (what Kakuna can see; unseen opposing Pokemon count as alive at full HP) and the
game's outcome from the client's battle. The analysis (`scripts/critic_probe_check.py`) compares three signals against
the outcome: the critic's state value (its policy-weighted Q over legal actions), the Q of the chosen action, and the
HP rule. It reports AUCs with game-level bootstrap intervals, the critic's gain over the HP rule (game-grouped,
rank-feature logistic cross-validation), and the AUC by turn bucket.

**Known gap.** The comparison is against the HP rule, not against the V network that the search uses at leaves
(`vq100k.pt`). The V network takes an engine battle, and the client only has the poke-env view, so comparing with it
needs the façade's engine state for the same turns (a follow-up change to the façade's log).

**Scale note.** Kakuna's Q values are in its own return units (values near 1,500–2,000 for most states, reward
multiplier 10, gammas up to 0.999). Only ranks matter for the AUC and the rank-feature regression, so the scale does not
affect the verdict.

---

## 8. Phase 3: decision point

| Situation | Action |
|---|---|
| T-C ≥ 40% and T-D ≥ 50% on 400-pair confirmations | freeze the bot → Phase 4 |
| Not met | **L9:** distil a non-Kakuna Metamon agent's critic into V2 (probe its value per decision through the façade, join to engine states via the decision logs). **L10:** a policy prior distilled from the search (AlphaZero-style). Each screened as in Phase 1. **Not built.** |
| Time gate | compute is no longer the constraint (Phase 1's Kakuna work was about 9 hours of machine time); the freeze date is a decision to revisit, not a consequence of the schedule. The workshop paper still waits for Phase 2 (decided) |

---

## 9. Phase 4: final evaluation (fresh seeds, shards)

**Step 4.0, prerequisite: façade fidelity.** Confirm and record the real-Showdown vs façade comparison in
`runs/metamon/calibration/` with `python -m bridge.calib_compare` (each format passes if p > 0.01 in the win/loss/tie
chi-square test), including the Kakuna run. This is the paper's evidence that the façade does not handicap Metamon's
agents. It needs no shard time. `scripts/fidelity_4_0c.sh` is written and syntax-checked, but **not smoke-tested**.

*Smoke result (24 Oct 2026, Mac):* the real-Showdown reference ran (GymLeader vs Grunt, 2 battles). The façade side
stopped with `KeyError: 'rhydon'`: the engine has 73 species, and Metamon's `paper_replays` teams use species it lacks
(Kangaskhan, Volbeat, Blastoise, Rhydon, Wailord, Magmar, Electrode, ...). The Phase 1 team set `competitive_rc` avoids
them. Step 4.0c is deferred to Phase 4. On PACE, Showdown starts but never opens port 8000 (it works on the Mac); the cause
is not found.

**Step 4.0c, head-to-head fidelity of Kakuna.** The heuristic baselines are too weak to show a subtle handicap. 4.0c
plays Kakuna against the *same* opponent (the stand-in bot and Greedy, mirrored teams) on the real Showdown server and on
the façade, about **1,000 games each**, and compares win/loss/tie counts with the chi-square test (p > 0.01). It needs a
few nights of Kakuna time and must be done before the paper's Phase 4 numbers are quoted. The Kakuna-vs-stand-in and
Kakuna-vs-Greedy matchups for our bot are **not built**: they need a real-Showdown client for our bot.

**Platform split (decided 24 Oct 2026):** work that starts the Node Showdown server stays on the **Mac**: `compete_ref.py`,
`calib_compare`, `fidelity_4_0c.sh`, and any real-Showdown client for our bot. Shard runs and engine runs go to **PACE**.
`kakuna_shards.py` starts `bridge.server` (the Python façade) and does not use Node Showdown, so PACE needs only the
Python environment and the scripts. Results move back with `rsync`.

**Final-evaluation seeds:** rules 9,100,000; battles 9,200,000; house 9,250,000. Nothing tuned on these.

| Group | Runs | Pairs |
|---|---|---|
| Kakuna, mirrored: original bot vs final bot | fixed, v1 random, v2 random | 400 |
| Kakuna, own teams: full system vs control (random team) | fixed, v1 random | 400 |
| Held-out MediumIL and Alakazam, own teams | fixed, v1 random | 200 |
| Engine: Greedy and MaxDamage, original vs final bot | fixed, v1 random (+ v2) | 200 |

About 12–16 hours: 2–3 overnight batches, one resumable script that prints the paper's tables at the end. Reported per
condition: the score ± 95% interval, paired differences, as-is vs repaired team splits, and thinking time.

---

## 10. Phase 5: paper (after results settle)

| Venue | Deadline | Notes |
|---|---|---|
| AAAI-27 workshop + arXiv | about Nov 20, 2026 | non-archival |
| IJCAI 2027 | about mid-January 2027 | main version: adds V2/RL and the v2 rules |
| IEEE CoG 2027 | about March 2027 | fallback |

**Core claims:**
1. A rule-generalisation benchmark, including later-generation rules.
2. Opponent-assumption diagnosis and adaptive modelling.
3. Rule-aware team building.
4. Negative results: modelling accuracy, set inference, metagame selection, search width, the Phase 1 search levers, V2 log-loss.
5. Methodology: paired designs and noise calibration.

---

## 11. Deferred and not planned

| Item | Status |
|---|---|
| Full Gen 4 support | deferred (weeks to months; confirm Kakuna supports Gen 4 first) |
| Gen 9 support | not planned (months; Kakuna's Gen 9 support uncertain) |
| R9: Terastallization-like type change | deferred (protocol and fairness risk) |
| R10: new moves or items (Stealth Rock, Life Orb, Choice Scarf, ...) | deferred (Metamon parser risk) |
| Later-generation rule candidates for the v2 block | e.g. Gen 5+ sleep counter on switching, Sturdy as a Focus Sash, modern multi-hit odds |
| Set inference retrained on real teams | deferred |
| Team model retrained on game outcomes (C4b, N6) | deferred |
| More opponent data or new model versions | not planned (no gain from v4/v5) |
| Wider or deeper search as a route to strength | dropped (no gain against the stand-in) |

---

## 12. Risks

| Risk | Mitigation |
|---|---|
| Kakuna noise hides small gains | 400-pair bases and confirmations, pairing, pooling |
| A new rule is implemented wrongly | per-rule tests; Greedy agrees with the engine; engine sanity runs; values cross-checked with Showdown's current data |
| The differential harness cannot test R1–R8 | per-rule definition tests (section 5, T2); a forced-rule paired screen |
| v1 benchmark drift | test that v1 rule draws are unchanged; versioned sweep |
| Learned parts blind to the new rules | the search simulates them anyway; retrain with an extended vector if needed (P2.4) |
| Memory pressure in shard runs | `--shards auto`; no parallel heavy engine jobs |
| Port collisions between concurrent shard runs | a distinct `RC_PORT_BASE` per concurrent job (section 3, item 8) |
| Not enough time | Phase 3 time gate; the paper's claims do not depend on reaching T-C |

---

## 13. Known issues and inconsistencies

| Item | Detail |
|---|---|
| `v_at` | section 2 of the earlier plan said 0.6; the code default is 0.8, and the frozen spec does not set it. This document uses 0.8 |
| T-C and T-D recorded values | 31.5–32.1 and 45.8 are from earlier runs; the files give 29.8 (400 pairs, k0) and 46.1 (400 pairs, kall). Reconcile before quoting |
| `bridge/README.md` numbers | the mirrored Gen 3 OU result there (21.7%, own teams 23.9%) comes from an earlier configuration. Do not pair it with the current bot |
| `p2v1_*` comparator runs | rule block not verified against the v2 block. Not compared |
| Split confirmation (P2.1) and N1 screen | written; not run as of this writing |
| Expert iteration hooks | `SPEC` must be a full spec string (fixed Oct 24). Round 2 pairs are 1400–2399 (fixed Oct 24). Port base depends on `ROUND` (fixed Oct 24) |
| Shared test pairs | pairs 0–199 are the test set for the V2 log-loss and also the screen pairs for the split and V2 comparisons. V2 was not selected on them, but the evaluation is not fully independent |
| Phase 4 fidelity | `calib_compare` and `fidelity_4_0c.sh` not fully smoke-tested; the façade lacks several species Metamon's teams use |
| PACE Showdown | never opens port 8000 on PACE (works on the Mac); cause not found. Not needed for shard runs |
| `scripts/l7_join.py` departure count | counts unrecorded Greedy defaults (about 5% of decisions) as departures; `scripts/loss_mining.py` does not |
| `team_bt.pt`, `team_v1.prev.pt`, `runs/archive/` | purpose not recorded in this document; check before use |
| Elo table in `bridge/README.md` | the Elo figures there (for example, RareCandy vs Kakuna −202 at k=0, −130 at all) come from an earlier configuration. They support the qualitative finding, but are not current |
| Phase 1 screen logs | `runs/bench/kakuna_vs_b_p1_l*_k0.jsonl` exist; the results in section 4.6 were recomputed from them on Oct 24 |

---

## 14. Reference

**Checkpoints (`checkpoints/`):**
- `opp_v2.pt`: opponent model in use (the human-style type of the belief).
- `vq100k.pt`: V network (V100k), the leaf scorer above `v_at`.
- `team_v1.pt`: team model for own-team mode.
- `infer_v1.pt`: set-inference model (L1).
- `team_bt.pt`, `team_v1.prev.pt`, `archive/`: purpose not recorded here; see section 13.
- `runs/phase2/v2_best.pt` (= `cfg_calib`): V2, the learned leaf scorer tested in section 6.

**Data:**
- `data/probe/step3/rec/`, `data/probe/step3/dataset.npz` (opponent data).
- `data/raw/moves_current.json` (Showdown's current move data); `data/raw/move_patch_modern.json` (R2 patch table).

**Results:**
- `runs/bench/kakuna_vs_b_<name>_k<k>.jsonl`: per-game results of each Kakuna run. Names used: `p1_base_k0`, `p1_base_kall`,
  `p1_l1..l5_k0`, `p2v2_adaptive_kall`, `p2v2_greedy_kall`, `p2v2_original_kall`, `p2v1_greedy_kall`,
  `p2v1_original_kall`, `p2data1_t0..t3_kall`, `p3ctl_k0`, `p3r1on_k0`, `p3r3on_k0`, `p3prot_k0`, `p3v2_screen_kall`,
  `p3v2_confirm_kall`, `p3v2_ownteam_kall`, `p3v100k_confirm_kall`, `p3v100k_ownteam_kall`, `p3split_screen_kall`.
- `runs/bench/l7/`: decision logs; `runs/phase2/`: V2 data, training outputs, `selection.json`, `train.npz`, the loss-mining
  report `loss_mining_p2data1.json`.
- `runs/INDEX.md`: where every result file is. Read it before running anything new.

**Key scripts:**
- Runs: `scripts/kakuna_shards.py` (façade shards; `--spec`, `--name`, `--k`, `--rule-set`, `--start`, `--pairs`,
  `--shards`, `--port-base`, `--decision-log`, `--force-rule`).
- Analysis: `scripts/paired_compare.py` (paired comparison with 95% interval), `scripts/l7_join.py` (decisions joined to
  results), `scripts/merge_joined.py`, `scripts/phase2_pick.py`, `scripts/loss_mining.py` (N3), `scripts/rule_gain.py`.
- Environments: `scripts/env_mac.sh` (Mac; sets `RC_PY`), `scripts/env.sh` (PACE).
- Engine and tests: `battle_bot/search.py`, `battle_bot/adaptive.py`, `battle_bot/v2_train.py`, `battle_bot/value2.py`,
  `battle_bot/team_select.py`, `bridge/rule_sweep.py`, `bridge/server.py`, `tests/` (unit tests; run with
  `$RC_PY -m pytest -q --ignore=tests/showdown_differential`).

**Environment switches:**
- Teams: `RARECANDY_OPP_TEAM_SET=competitive_rc`, `RARECANDY_OPP_TEAM_SIDE=0`, `RARECANDY_MODEL_TEAM=1`,
  `RARECANDY_MODEL_TEAM_SIDE=1`.
- Rules: `RARECANDY_RULE_SET=v1|v2`; `RARECANDY_FORCE_RULE="key=value,..."` (forced rule, paired designs).
- Logging: `RARECANDY_DECISION_LOG=<dir>` (L7), `RARECANDY_BELIEF_LOG=<path>`.
- Port base for shard runs: `RC_PORT_BASE` (default 8100).

**Spec syntax:** `adaptive[@key=value,...]:<search spec>`, where the search spec is `preset[@field=value,...][:vq_path]`.
Examples: the frozen bot (section 2); `adaptive@v2_path=<ckpt>:sharp:checkpoints/vq100k.pt` (the split, 2B.4);
`sharp@root_agg=vote` (N1).

**Standard runs:**
- Kakuna, mirrored, 200 pairs (run time depends on the node; check the logs):
  `python scripts/kakuna_shards.py --spec "$SPEC" --name NAME --k 0|all --rule-set v1|v2 --start 0 --pairs 200 --shards auto`.
- Own teams: the same command with the four team switches exported.
- Paired comparison: `python scripts/paired_compare.py A.jsonl B.jsonl`.
- Full unit suite (Mac, outside the sandbox): `$RC_PY -m pytest -q --ignore=tests/showdown_differential` (about 3 minutes).

**PACE:** account `gts-awu36`, partition `cpu-small`, QOS `embers`, 8 cores and 40 GB per task. Repo at
`~/scratch/RareCandyRL`. Job scripts in `pace/` (gitignored, copied by hand). Jobs in use or written:
`phase2_data.slurm` (array 0–3), `phase2_train.slurm`, `phase2_eval.slurm` (array 0–3), `phase2_confirm.slurm` (array
0–2), `phase2_split_confirm.slurm` (single job, not run), `phase2_report.slurm`, `rule_force_test.slurm` (done),
`protect_rule_test.slurm` (done), `n1_root_screen.slurm` (array 0–3, not run), `phase1_remaining.slurm`.

**Environment and platform constraints (Mac):** sandboxed tools cannot start shard runs (torch shared memory, DataLoader
workers), and cannot reach the Hugging Face hub (set `HF_HUB_OFFLINE=1`). Run tests with full permissions.

**Environment notes:** the `rarecandy` conda environment (`RC_PY`) is the Python for everything on the Mac.
