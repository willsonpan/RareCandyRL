# RareCandyRL: research plan

*Last updated: 2026-10-20*

RareCandyRL is a Gen 1-3 Pokémon battle bot built to play well under **any rules**. It combines rollout search,
adaptive opponent modelling (rule-based types plus a learned human-style model) and rule-aware team building. It is
evaluated against heuristic opponents and against Metamon's strongest public agent, Kakuna, on fixed and randomized
rules.

---

## 1. Targets

| # | Target | Benchmark | Now | Goal | Status |
|---|---|---|---|---|---|
| T-A | Beat Greedy | mirrored, fixed and random rules | 81.8–85.4% | ≥ 75% | ✅ |
| T-B | Beat MaxDamage | mirrored, fixed and random rules | 84.5–91.8% | ≥ 75% | ✅ |
| T-C | Kakuna, fixed rules | mirrored, Gen 3 OU | ~32% (31.5–32.1) | **≥ 40%** | ❌ needs +8 |
| T-D | Kakuna, random rules | mirrored, **existing** random-rules block (v1) | 45.8% | **≥ 50%** | ❌ needs +4 |

**Mirrored** means both sides get the same random teams (play only). T-C and T-D stay defined on the existing
benchmarks. New rules (Phase 1, T2) create a **separate** benchmark (v2) and never change these.

---

## 2. The frozen bot (current best)

```
adaptive@model=/home/huyic/probe/models/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt
```

1. Track the opponent's type (Greedy, MaxDamage, human-style) from its moves (4 belief worlds).
2. Draw 8 guessed worlds, split between the types by belief weight.
3. Search Greedy's top 6 candidates; human-style worlds use the learned model v2 for the first reply (batched).
4. Score the leaves with the HP rule (V100k only when the Greedy weight is ≥ 0.6).
5. S1: rollout steps after the first skip voluntary switches (33% faster, no measurable strength cost).

**Own-team mode:** the team model (`checkpoints/team_v1.pt`) builds our team (`RARECANDY_MODEL_TEAM=1`).

---

## 3. Methodology rules

1. **Pair everything.** Compare variants on identical pairs and seeds with `scripts/paired_compare.py`.
2. **Kakuna noise is large.** Two identical 200-pair runs differed by 6.5 points (2c 35.8% vs rerun 29.2%).
   - A single 200-pair run can only detect effects of about 6 points or more.
   - Bases use **400 pairs** (or two pooled 200-pair runs).
   - Confirmations of adopted changes use 400 pairs.
3. **Decision rule for a screen:**
   - clearly positive → adopt
   - positive point estimate within noise → "maybe": combine and confirm at 400 pairs
   - negative → drop
4. **Development seeds:** rules 7,770,000; battles 7,790,000.
5. **Final-evaluation seeds** (never used for tuning): rules 9,100,000; battles 9,200,000; house 9,250,000.
6. **Memory:** about 3.5 GB per façade shard; `--shards auto` (3 on this machine). Never run engine jobs with many
   workers during a shard run.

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
| 6. Opponent-aware value network V2 (RL) | — | ⏳ Phase 2 |
| 7. Retune the search | width, depth and more worlds: no gain against the stand-in | ✅ dropped |
| 8. Final evaluation | — | ⏳ Phase 4 |

### 4.2 Random-rules and team track

| Item | Result |
|---|---|
| Heuristics on random rules | 82.0% vs Greedy, 84.5% vs MaxDamage |
| Per-rule effects | too noisy to single out rules |
| Team building against Kakuna's own competitive teams | +15 to +18. Full system: fixed ≈ 32.5% (pooled), random 51.9% (as-is teams 45.9%); random-team control 17.8% fixed |
| Rule-blind repair of Kakuna's teams | implemented; 0 fallbacks |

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
| S1: cheaper rollouts | ≈ 0, 33% faster | ✅ adopted |
| B1: set inference (against Kakuna's own teams) | ≈ −5 | ❌ (retest on mirrored teams: L1) |
| C4a: team chosen against a metagame sample | ≈ −1 | ❌ |
| C1: opponent model v5 (agreement flags) | ≈ 0 | ❌ |
| Base calibration | identical runs differ by up to about 6.5 points | → 400-pair bases |

### 4.5 Lessons

- The gains come from **modelling the opponent at all**, **team building** and **rule awareness**.
- Better opponent-model accuracy, calibration, metagame team selection and wider or deeper search do not add strength.
- Against Kakuna the leaves are scored by the HP rule, and candidates are limited to Greedy's top 6. Both are untested
  levers.

---

## 5. Phase 1 (current): play-strength levers plus rule expansion

Tracks T1 and T2 are implemented **together in one coding pass**, then screened. T3 (choosing the rules) is
done: **R1–R8**. Paper writing is postponed until results settle.

### Track T1: play strength (targets T-C and T-D)

| Step | What | Details |
|---|---|---|
| 1.1 | Freeze the base spec | the spec in section 2 |
| 1.2 | **Base runs** | mirrored, **400 pairs**, fixed rules (k0) and random rules (kall), shards |
| 1.3 | **L7: outcome logging** | `RuleSweep.build` attaches the pair/swap/k assignment to the battle; the bot logs every decision (full state from our side, belief weights, agreement flags, assignment) to per-process files; a join script attaches each game's result from the run's merged results. Switched on in every later run: data for V2. |
| 1.4 | **L2: learned candidates for our side** | add the learned model's top 2–3 moves *for our own side* to Greedy's top 6 (search options `own_model=PATH`, `own_top=K`) |
| 1.5 | **L3: weighted opponent replies** | each world plays the learned model's top-k replies (k = 2–3) weighted by probability instead of one sampled reply (`reply_k=K`); cost ≈ k× rollouts, paid for by S1 |
| 1.6 | **L4: endgame deepening** | when both sides have ≤ 2 Pokémon left, rollouts play to the end of the game, with a step cap (`endgame=2`) |
| 1.7 | **L5: lower `min_gap`** | spec only: `min_gap=0.01` |
| 1.8 | **L1: set inference on mirrored teams** | spec only: `infer_path=checkpoints/infer_v1.pt` (mirrored teams come from the generator the model was trained on) |
| 1.9 | Tests | unit tests per lever: defaults unchanged, legal actions, logging format, the join |
| 1.10 | **Screens** | each lever alone, fixed rules, 200 pairs, paired against 1.2 |
| 1.11 | Random-rules check | positive levers rerun on kall, 200 pairs, against the kall base |

### Track T2: rule expansion R1–R8 (later-generation mechanics as Gen 3 rules)

**Design constraints:**

- **No new names.** No new moves, items, abilities, species or types, so Metamon's client stays on `gen3ou`.
- **Every new rule defaults to Gen 3 behaviour.** All presets play exactly as before.
- **Versioned rule list.** `RARECANDY_RULE_SET=v1` (default) draws exactly as before; `v2` also draws R1–R8.
  The existing random-rules block must stay byte-identical (test: the rule draws of pairs 0–199 are unchanged).
- **The rule vector keeps its length.** A new `RuleField` attribute `in_vector` (default True) is set to False for the
  new fields; `vector()` and `vector_size()` skip them, so every existing checkpoint keeps working. R1 reuses the
  existing `category_rule` field, which is already in the vector.

| Rule | Field | Values (default first) | Engine | Greedy and features | Data |
|---|---|---|---|---|---|
| **R1** Physical/special split (Gen 4) | existing `category_rule` | `by_type`, `by_move` (make it available, `engine=True`) | `Dex.load` keeps `categoryModern` as `Move.split_category`; one helper `move_category(move, rules)` used in `get_damage`, `_old_damage` and anywhere else `category` decides physical vs special; Hidden Power is always Special under `by_move` | `observe._move_view` gives the rule's category (Hidden Power included); `score._move_info` falls back to the rule-aware category; `state_features._move_block` likewise | already in the move data (`categoryModern`) |
| **R2** Modern power and accuracy (Gen 6+) | `move_numbers` | `gen3`, `modern` | a patch table of base power and accuracy for pool moves whose current values differ, applied when the active move is created and in the accuracy check | `observe` move views and `score._move_info` use the patched numbers | `data/raw/moves_current.json` (downloaded) → `data/raw/move_patch_modern.json` built by a script |
| **R3** Status immunities (Gen 6–7) | `status_immunities` | `gen3`, `modern` | under `modern`: powder moves (flag `powder`) fail against Grass types; Electric types cannot be paralysed (`set_status`, any source) | `score._status_blocked` | the `powder` flag exists in the data |
| **R4** Sandstorm Special Defense boost (Gen 4) | `sand_spdef_boost` | False, True | Rock types ×1.5 Special Defense in sand (damage step, special moves) | `score._defense_stat` reads the weather | none |
| **R5** Hidden Power at 60 (Gen 6) | `hidden_power_power` | `variable`, `fixed60` | `state.py`: `hp_power = 60` | already flows through `observe` and the guessed worlds | none |
| **R6** Modern Knock Off (Gen 6) | `knock_off_rule` | `gen3`, `modern` | 65 power, ×1.5 if the target holds a removable item; item removal unchanged | `score` base power for Knock Off | none |
| **R7** Weather from abilities lasts 5 turns (Gen 6) | `ability_weather_turns` | `permanent`, `five` | `set_weather`: an ability-started weather gets 5 turns; requires `weather=moves_and_abilities` | Greedy's weather check unchanged (it reads the current weather) | none |
| **R8** Type-scaled Spikes | `spikes_damage` | `fixed`, `type_scaled` | switch-in damage = layer fraction × Ground effectiveness (immune types unchanged) | `score._spike_chip` | none |

| Step | What |
|---|---|
| 2.1 | Build the R2 patch table from Showdown's current data (`scripts/build_move_patch.py`) |
| 2.2 | Rule schema: the R2–R8 fields, `in_vector=False`, `category_rule` made available; presets default to Gen 3 |
| 2.3 | Engine: R1–R8 (find the Spikes switch-in and Knock Off handlers: `engine/conditions` or `move_hooks`) |
| 2.4 | Greedy (`heuristics/score.py`), `observe`, `state_features`: rule-aware category, numbers, immunities, defense, Spikes |
| 2.5 | Versioned sweep: `RARECANDY_RULE_SET` in `bridge/rule_sweep.py` (`eligible_fields` excludes R1–R8 under v1) |
| 2.6 | Tests per rule: crafted battles where the rule changes the outcome (category swap, damage numbers, immunity, SpD in sand, HP 60, Knock Off ×1.5, weather ends after 5 turns, Spikes scaling); Greedy agrees with the engine; v1 draws unchanged; vector length unchanged |
| 2.7 | Engine sanity per rule (each rule forced on, fixed otherwise): the adaptive bot vs Greedy and MaxDamage, 100 pairs each; no crashes; strength similar to plain Gen 3 |
| 2.8 | Façade sanity: one 4-pair Kakuna smoke run under v2 (protocol unaffected) |

### Phase 1 schedule

| When | Work |
|---|---|
| Day 1 | code T1 (1.3–1.9) and T2 (2.1–2.6), run all tests |
| Night 1 | 1.2 base runs (400 pairs k0 + kall, about 2 h), then 1.10 screens (5 × 200 pairs, about 3 h) |
| Day 2 | 2.7 engine sanity; fixes |
| Night 2 | 1.11 random-rules checks of the positive levers; first v2 benchmark runs (Phase 2 T2, step 1) |

**Exit criteria:** the screens are read, the winners chosen, R1–R8 pass their tests and sanity checks, and the outcome
logs are being written.

---

## 6. Phase 2: combine, value network, new benchmark

### T1: combine and confirm

| Step | What |
|---|---|
| 2A.1 | Combine the Phase 1 winners into one spec |
| 2A.2 | Confirm: mirrored, **400 pairs**, k0 and kall, paired against the Phase 1 bases |
| 2A.3 | If a combination underperforms its parts, check interactions (L2 with L3 cost, L4 with V) |

### T1b: V2, the opponent-aware value network (step 6, the RL component)

| Step | What |
|---|---|
| 2B.1 | **Data:** L7 logs from every façade run (about 800 Kakuna games per night) plus engine games of the adaptive bot vs the population (stand-in, styles, heuristics) plus self-play; join outcomes |
| 2B.2 | **Model:** the state features (`encode_state`) plus a belief summary (type weights, agreement flags) plus the rule vector → win probability; initialised from V100k where shapes match |
| 2B.3 | **Training:** binary cross-entropy on outcomes; held-out Kakuna games for log-loss and calibration |
| 2B.4 | **Integration:** `v2_path` in the search; the leaf scorer for human-type worlds (V100k stays for Greedy worlds) |
| 2B.5 | **Screens:** stand-in (engine), then Kakuna k0 and kall, 200 → 400 pairs |
| 2B.6 | **Expert iteration:** if V2 helps, generate search-value targets with the V2 bot, retrain, rescreen (1–2 rounds) |

### T2: the new benchmark (Gen 3 + later-generation rules, "v2")

| Step | What |
|---|---|
| 2C.1 | v2 random-rules block (`RARECANDY_RULE_SET=v2`, kall), mirrored, 200 pairs: Kakuna vs Greedy, the original bot and the adaptive bot |
| 2C.2 | Compare with the v1 block: does Kakuna lose more under v2? Does our bot hold? (`scripts/rule_gain.py` per rule) |
| 2C.3 | Own-team variant on v2 (team model plus the rule-blind repair) |
| 2C.4 | If our learned parts suffer under the new rules: retrain with an extended rule vector (`in_vector=True`, v2 checkpoints) |
| 2C.5 | Optional: more later-generation rules if the v2 gap is promising (see section 10) |

---

## 7. Phase 3: decision point

| Situation | Action |
|---|---|
| T-C ≥ 40% and T-D ≥ 50% on 400-pair confirmations | freeze the bot → Phase 4 |
| Not met | **L9:** distil a non-Kakuna Metamon agent's critic into V2 (probe its value per decision through the façade, join to engine states via the decision logs). **L10:** a policy prior distilled from the search (AlphaZero-style). Each screened as in Phase 1. |
| Time gate | freeze by **about Nov 10** if the workshop deadline (about Nov 20) is to be met; otherwise continue toward the January version |

---

## 8. Phase 4: final evaluation (fresh seeds, shards)

**Step 4.0, prerequisite: façade fidelity.** Confirm and record the real-Showdown vs façade comparison in
`runs/metamon/calibration/` with `python -m bridge.calib_compare` (each format passes if p > 0.01 in the
win/loss/tie chi-square test), including the Kakuna run. This is the paper's evidence that the façade doesn't
handicap Metamon's agents. It needs no shard time and can be done any time before Phase 4. (The older
Kakuna-vs-heuristics probe, `scripts/kakuna_calibration.sh` / `~/calib`, is superseded by step 3's data and is
closed.)

Seeds: rules 9,100,000; battles 9,200,000; house 9,250,000. Nothing tuned on these.

| Group | Runs | Pairs |
|---|---|---|
| Kakuna, mirrored: original bot vs final bot | fixed, v1 random, v2 random | 400 |
| Kakuna, own teams: full system vs control (random team) | fixed, v1 random | 400 |
| Held-out MediumIL and Alakazam, own teams | fixed, v1 random | 200 |
| Engine: Greedy and MaxDamage, original vs final bot | fixed, v1 random (+ v2) | 200 |

- About 12–16 hours: 2–3 overnight batches; one resumable script with the paper's tables printed at the end.
- Reported: per condition, the score ± 95% interval, paired differences, as-is vs repaired team splits, and thinking
  time.

---

## 9. Phase 5: paper (after results settle)

| Venue | Deadline | Notes |
|---|---|---|
| AAAI-27 workshop + arXiv | about Nov 20, 2026 | non-archival |
| IJCAI 2027 | about mid-January 2027 | main version: adds V2/RL and the v2 rules |
| IEEE CoG 2027 | about March 2027 | fallback |

**Core claims:**
1. A rule-generalisation benchmark, including later-generation rules.
2. Opponent-assumption diagnosis and adaptive modelling.
3. Rule-aware team building.
4. Negative results: modelling accuracy, set inference, metagame selection, search width.
5. Methodology: paired designs and noise calibration.

---

## 10. Deferred and not planned

| Item | Status |
|---|---|
| Full Gen 4 support | deferred (weeks to months; confirm Kakuna supports Gen 4 first) |
| Gen 9 support | not planned (months; Kakuna's Gen 9 support uncertain) |
| R9: Terastallization-like type change | deferred (protocol and fairness risk) |
| R10: new moves or items (Stealth Rock, Life Orb, Choice Scarf…) | deferred (Metamon parser risk) |
| Later-generation rule candidates for Phase 2 | e.g. Gen 5+ sleep counter on switching, Sturdy as a Focus Sash, modern multi-hit odds |
| Set inference retrained on real teams | deferred |
| Team model retrained with other pilots (C4b) | deferred |
| More opponent data or new model versions | not planned (no gain from v4/v5) |

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| Kakuna noise hides small gains | 400-pair bases and confirmations, pairing, pooling |
| A new rule is implemented wrongly | per-rule tests; Greedy agrees with the engine; engine sanity runs; values cross-checked with Showdown's current data |
| v1 benchmark drift | test that v1 rule draws are unchanged; versioned sweep |
| Learned parts blind to the new rules | the search simulates them anyway; retrain with an extended vector if needed (2C.4) |
| Memory pressure in shard runs | `--shards auto`; no parallel heavy engine jobs |
| Not enough time | Phase 3 time gate; the paper's claims don't depend on reaching T-C |

---

## 12. Reference

**Checkpoints:**
- `~/probe/models/opp_v2.pt` (opponent model in use)
- `opp_v4.pt`, `opp_v5.pt` (not used)
- `checkpoints/vq100k.pt`, `team_v1.pt`, `infer_v1.pt`

**Data:**
- `~/probe/step3/rec/`, `~/probe/step3/dataset.npz`
- `data/raw/moves_current.json` (Showdown's current move data)

**Results:**
- `~/bench/kakuna_vs_b_<name>_k<k>.jsonl`
- `runs/round2/`, `runs/step4/`, `runs/step5*`

**Key scripts:**
- `scripts/kakuna_shards.py`, `scripts/paired_compare.py`, `scripts/opp_mode_check.py`
- `scripts/check_model_team.py`, `scripts/split_by_opp_team.py`, `scripts/rule_gain.py`
- `scripts/train_opp_model.py`, `scripts/profile_bot.py`

**Environment switches:**
- Teams: `RARECANDY_OPP_TEAM_SET=competitive_rc`, `RARECANDY_OPP_TEAM_SIDE=0`, `RARECANDY_MODEL_TEAM=1`,
  `RARECANDY_MODEL_TEAM_SIDE=1`
- Rules: `RARECANDY_RULE_SET=v1|v2` (Phase 1)
- Logging: `RARECANDY_BELIEF_LOG=<path>`, plus the L7 outcome log switch (Phase 1)

**Standard runs:**
- Kakuna, mirrored, shards:
  `python scripts/kakuna_shards.py --spec "$SPEC" --name NAME --k 0|all --pairs 200|400 --shards auto`
- Own teams: the same command with the four team switches exported.
- Paired comparison: `python scripts/paired_compare.py A.jsonl B.jsonl`
