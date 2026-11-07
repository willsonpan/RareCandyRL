# Metamon bridge

> **Note (Oct 31, 2026).** The Gen 3 OU scores, the Elo table and the 68%-to-32% split below come from an earlier configuration of the bot. They support the qualitative finding but are not current. For the current results, see the battle bot research summary in the top-level README.

Compares RareCandy with [Metamon](https://github.com/UT-Austin-RPL/metamon)'s pretrained agents on equal terms by
letting Metamon play **in our engine, unchanged**.

## How it works

The bridge is a **façade**: a server that speaks Pokémon Showdown's websocket protocol while every battle runs in our
engine. Metamon connects as it would to a local Showdown server (`localhost:8000`). Our bot plays inside the server
as a *house player*: a lobby user that accepts every challenge and reads its side of each battle straight from the
engine, through the same policy our own head-to-head evaluations use.

| Part | Role |
|---|---|
| `server.py` | Lobby, challenges, ladder, rooms, requests, errors, Showdown's turn limit, results log |
| `protocol.py` | Showdown messages for one side; never reveals what that side couldn't see |
| `engine_battle.py` | Engine backend: Showdown-shaped requests, hidden traps, battles built from clients' teams |
| `house.py` | Our bot as a lobby player; mirrored team pairs |
| `rule_sweep.py` | Random-rules backend: Gen 3 OU with *k* rules changed, in mirrored pairs |
| `runner.sh` | Shell functions for every run below |

## Calibration against real Showdown

Every check runs the same clients on real Showdown and on the façade, with the same teams.

**Coverage.** Our engine builds only teams whose species, moves, items and abilities it implements. Calibration and
all later runs use the covered subsets (`rc_teams.py`), on both sides:

| Team set | Gen 1 | Gen 2 | Gen 3 |
|---|---|---|---|
| `competitive` (Kakuna's eval set) | 28/28 | 17/18 | 17/20 |
| `paper_replays` (validated human teams) | 1484/2101 | 789/1144 | 1146/1637 |

**Battle mechanics: GymLeader vs Grunt**, two Metamon heuristics, 5,000 games per format:

| Format | Real Showdown W/L/T % | Façade W/L/T % | Δ win (95% CI) | p (χ², 2 df) |
|---|---|---|---|---|
| Gen 1 OU | 42.3 / 51.6 / 6.1 | 42.0 / 51.7 / 6.2 | −0.2 ± 1.9 | 0.95 |
| Gen 2 OU | 50.9 / 41.4 / 7.7 | 51.2 / 40.6 / 8.2 | +0.3 ± 2.0 | 0.51 |
| Gen 3 OU | 46.8 / 49.8 / 3.5 | 47.4 / 49.6 / 3.0 | +0.6 ± 2.0 | 0.34 |

**Observations: Kakuna** (300 battles per generation against Metamon's six heuristics):

| Format | Real Showdown: not won | Façade: not won | Valid actions |
|---|---|---|---|
| Gen 1 OU | about 6 | about 7 | 0.998–1.000 on both |
| Gen 2 OU | 7 | about 6 | 0.997–1.000 on both |
| Gen 3 OU | 10 | 14 | 0.997–1.000 / 0.996–1.000 |

**Protocol tests** (`tests/test_bridge_*.py`, 37 tests): no hidden information leaks; `poke_env` reconstructs every
position; requests have the recorded shape; engine stats match Showdown's for 12 recorded Pokémon; Metamon's own
parser accepts every line, in standard and random-rules games.

## RareCandy vs Kakuna in Gen 1–3 OU

Our bot is `sharp` + V100k (0.2–0.3 s per decision). *Mirrored*: 400 pairs of human-built teams, each pair played
twice with the teams swapped, so team strength cancels. *Own teams*: our team model's team vs Metamon's set.

| Format | RareCandy, mirrored (400 pairs) | RareCandy, own teams (400 games) |
|---|---|---|
| Gen 1 OU | 13.1% ± 2.3 | 11.2% ± 3.1 |
| Gen 2 OU | 17.5% ± 2.7 | 20.4% ± 3.9 |
| Gen 3 OU | 21.7% ± 2.7 | 23.9% ± 4.2 |

Kakuna is clearly stronger in every generation. The two team setups give the same picture, so the gap comes from
play, not team building.

## Random-rules sweep

Gen 3 OU with *k* of 51 rules changed per pair (`all`: every rule drawn at random, about 27 changed on average).
Fixed: the Pokémon pool and tier (so the format Metamon is told stays true), team size 6 (Metamon refuses other
sizes), team preview, open information and bag items (not expressible in Showdown's protocol), and the turn limit.
Metamon is not told the changed rules. Teams are random usage-based teams from our engine. All three matchups play
exactly the same 200 mirrored pairs at each *k*.

| *k* | Greedy vs Kakuna | RareCandy vs Greedy | RareCandy vs Kakuna |
|---|---|---|---|
| 0 | 17.0 ± 3.5 | 88.5 ± 3.0 | 23.8 ± 3.9 |
| 1 | 19.6 ± 4.0 | 86.4 ± 3.2 | 26.2 ± 4.1 |
| 2 | 16.8 ± 3.6 | 89.1 ± 2.9 | 24.2 ± 4.0 |
| 4 | 22.0 ± 3.8 | 84.8 ± 3.6 | 28.2 ± 4.0 |
| all | 31.1 ± 4.2 | 85.4 ± 3.3 | 32.2 ± 4.5 |

Scores of the first-named side, %, by mirrored pair.

* **Changed rules hurt Kakuna.** Greedy, which reads the rules, nearly doubles its score against Kakuna from 0 to
  `all` (+14.1 ± 5.5 points); RareCandy's rises +8.4 ± 6.0.
* **RareCandy is robust to rule changes.** It beats Greedy 85–89% at every *k* (0 vs `all`: −3.1 ± 4.5).
* **Kakuna still wins under random rules**, 68% to 32% at `all`.
* **RareCandy's strength doesn't transfer to Kakuna.** In ratings (Elo scale):

| | *k* = 0 | `all` |
|---|---|---|
| RareCandy over Greedy | +355 | +306 |
| Kakuna over Greedy | +275 | +138 |
| RareCandy vs Kakuna, predicted from the two rows above | +80 | +168 |
| RareCandy vs Kakuna, observed | −202 | −130 |

  About 280–300 points of RareCandy's edge over Greedy vanish against Kakuna, at every *k*. Hypothesis: the search
  models the opponent as Greedy (`base_mode='greedy'`), which pays off against Greedy and much less against an
  opponent that plays differently.

### Which rule changes hurt Kakuna

`python -m bridge.rule_effects runs/metamon/rules/*.jsonl` fits each rule's effect over the 1,000 mirrored pairs of the sweep.
Fitted scores with no rule changed: Greedy vs Kakuna 18.2 ± 2.1, RareCandy vs Greedy 87.4 ± 1.7, RareCandy vs Kakuna 25.3 ± 2.2.
Each cell is the change, in points, in the first-named side's score when that rule is changed (the number of pairs with the
rule changed is in the second column). Only rules whose 95% interval excludes zero are shown:

| Rule changed | Pairs | Greedy vs Kakuna | RareCandy vs Greedy | RareCandy vs Kakuna |
|---|---|---|---|---|
| `special_stat` | 55 | +12.3 ± 10.0 * | +1.0 ± 8.2 | +9.7 ± 11.7 |
| `item_clause` | 78 | +9.7 ± 7.2 * | −6.5 ± 7.0 | +1.1 ± 8.8 |
| `evasion_moves_clause` | 117 | −8.2 ± 6.6 * | +5.0 ± 5.2 | −0.1 ± 7.7 |
| `one_baton_pass_clause` | 127 | +0.3 ± 7.4 | −6.6 ± 6.2 * | +3.1 ± 7.5 |
| `no_flinch_sleeping_frozen` | 124 | −3.8 ± 6.9 | +5.6 ± 5.2 * | +1.3 ± 7.1 |
| `sleep_clause` | 129 | −1.4 ± 6.0 | −1.3 ± 5.4 | −7.9 ± 6.8 * |
| `stat_formula` | 134 | −7.4 ± 7.8 | +0.5 ± 5.7 | −7.9 ± 7.4 * |

The rules that move Kakuna's score against Greedy (`special_stat`, `item_clause`, `evasion_moves_clause`) are not the ones that
move RareCandy against Kakuna, which only changes significantly under `sleep_clause` and `stat_formula`. No single rule
explains the gap. The other rules are within their intervals.

### Opponent-model experiment (October 2026)

Hypothesis: the search models the opponent as Greedy, so it pays off against Greedy and less against Kakuna. Tests are on the fixed
k0 block (Gen 3 OU, no rules changed, mirrored pairs). Kakuna scores are for RareCandy's side. The drivers of these
variant runs were removed in the cleanup; each row's spec is listed, and `rules_facade rarecandy K I` with
`HOUSE_SPEC=<spec>` replays one (I = the sweep's seed index for K). The runs used 100 pairs (C1: 200).

**Kakuna, paired Δ against the baseline on the same pairs:**

| Variant | Pairs | Score vs Kakuna | Δ vs baseline |
|---|---|---|---|
| `sharp` + V100k (baseline, k0 block) | 200 | 23.8 ± 3.9 | — |
| `candidates=10` (wider candidate set) | 100 | 19.0 ± 5.4 | −7.0 ± 6.8 (baseline 26.0 on these 100 pairs) |
| `opp_eps=0.25` (ε-Greedy opponent model) | 100 | 25.5 ± 6.0 | −0.5 ± 7.7 (baseline 26.0) |
| HP rule, no V (`sharp`) | 100 | 28.0 ± 6.0 | +2.0 ± 7.5 (baseline 26.0) |
| C1: student opponent model, original block | 201 | 30.0 ± 4.1 | +6.4 ± 5.8 |
| C1, fresh seeds 7,811,000 / 7,861,000 (baseline 24.5 ± 3.9) | 200 | 27.9 ± 4.1 | +3.4 ± 5.3 |

The C1 file records one more pair than the others; the report counts it as recorded. Pooling both C1 blocks gives about +4.9
points (95% CI about −2.8 to +12.6, computed from the two paired results): a possible small gain, not significant. A
`rollouts=16` variant was stopped partway and is not reported. The C1 original-block timing (1.54 s per decision) was inflated
by CPU contention with other runs; the fresh block gives 0.36 s vs 0.32 s for the baseline.

**Engine (no Showdown server), `bridge.rule_sweep local`**, 200 mirrored pairs (400 games) per row, rule seed 7,770,000:

| Bot | vs Greedy | vs MaxDamage | vs Eps25 |
|---|---|---|---|
| `sharp` + V100k | 88.5 ± 3.1 | 69.2 ± 4.5 | 91.5 ± 2.7 |
| C1 (student opponent model) | 63.0 ± 4.7 | 83.2 ± 3.7 | 83.9 ± 9.2 (stopped at 62 games) |

C1 gives up 25.5 points against Greedy to gain 14.0 against MaxDamage. The Eps25 row for C1 is too short to use.

**Engine proxy tests for the three A changes** (driver removed in the cleanup; 60 mirrored pairs = 120 games, intervals about ±6–9):

| Bot | vs Greedy | vs MaxDamage | vs Eps25 | vs baseline |
|---|---|---|---|---|
| `sharp` + V100k (baseline) | 82.9 ± 6.0 | 66.7 ± 7.6 | 87.5 ± 6.0 | — |
| A1: all legal actions as candidates | 80.4 ± 6.6 | 62.1 ± 8.5 | 91.2 ± 5.3 | 45.8 ± 8.2 |
| A2: `opp_eps=0.25` in the rollouts | 82.5 ± 6.5 | 72.1 ± 7.1 | 90.8 ± 4.9 | — |
| A3: HP rule, no V | 82.5 ± 6.5 | 80.4 ± 7.2 | 86.2 ± 6.1 | 47.5 ± 7.5 |

None of the three differs from the baseline beyond its interval. A3's gain over the baseline against MaxDamage (80.4 vs 66.7)
is about 1.3 standard errors and is the largest difference here; it needs a larger sample before it means anything.

**Learned opponent model (Phase 2).** A small network trained on Kakuna's decisions (see "Learning Kakuna's choices") is the
student used by C1. Learnability of Kakuna's choices is established only with enough games:

| Training data | Games (fit / val / held-out) | Gate passes |
|---|---|---|
| `learn_seed0`–`4` | 180 / 45 / 75 | 2 of 5 seeds |
| `learn_v3` | 540 / 135 / 225 | 5 of 5 (top-move gain 6.5–9.9 points) |
| `learn_v4` (the C1 student, seed 4 by lowest validation loss) | 900 / 225 / 375 | 5 of 5 (top-move gain 12.0–14.7 points) |

For `learn_v4` the held-out top-move agreement with Kakuna is 37.0% for the student against 24.7% for the frequency baseline (Kakuna's own top choice matches what it sends 88.6% of the time), and the KL divergence from Kakuna's distribution falls from 1.50 to 1.32. A `learn_h3` run (its configuration is not recorded in its output) also passes on seeds 0, 2 and 4.

### Façade fidelity: does the façade change Metamon's results?

Metamon's GymLeader vs Grunt baseline, paper teams, played on real Showdown (reference) and through the façade, 5,000 games
per format. Checked with `python -m bridge.calib_compare calibration_rc_ref.log calibration_rc_facade.log --games 5000`
(a format passes if the win/loss/tie chi-square test gives p > 0.01):

| Format | Showdown W / L / T % | Façade W / L / T % | Δ win (95% CI) | p |
|---|---|---|---|---|
| Gen 1 OU | 42.3 / 51.6 / 6.1 | 42.0 / 51.7 / 6.2 | −0.2 ± 1.9 | 0.946 |
| Gen 2 OU | 50.9 / 41.4 / 7.7 | 51.2 / 40.6 / 8.2 | +0.3 ± 2.0 | 0.512 |
| Gen 3 OU | 46.8 / 49.8 / 3.5 | 47.4 / 49.6 / 3.0 | +0.6 ± 2.0 | 0.340 |

All three formats pass. The matchups are close to 50%, so a handicap would show. Open caveat: the real-Showdown log
(`calibration_rc_ref.log`) also contains a `FileNotFoundError` for one gen 2 team file and a "no gen3ou team files found"
message under `paper_replays_rc`. The gen 2 and gen 3 reference lines are present, but which team set those runs used is
not yet verified.

Kakuna against six heuristic baselines (Gen 3 OU, Metamon's evaluation summaries, win rates, real Showdown vs façade):

| Opponent | Showdown | Façade | Δ |
|---|---|---|---|
| EmeraldKaizo | 97.7% | 95.2% | −2.5 |
| Gen1BossAI | 100% | 97.9% | −2.1 |
| Grunt | 94.3% | 96.2% | +1.9 |
| GymLeader | 96.6% | 94.6% | −1.9 |
| PokeEnvHeuristic | 92.0% | 88.2% | −3.8 |
| RandomBaseline | 100% | 100% | 0 |
| Mean | 96.8% | 95.4% | −1.4 |

No clear difference, but this test is weak. Kakuna wins 88–100% (a ceiling effect), and the logs do not record the number of
games per opponent. The win rates are exact fractions with small denominators (for example 43/44 against EmeraldKaizo on real
Showdown, 40/42 on the façade). Their candidate counts sit near 50 per opponent, which suggests about 300 battles per platform.
This count is a reconstruction from those fractions, not a recorded number. Using it, the pooled win rate is 290/300 (96.7%) on
real Showdown and 286/300 (95.3%) on the façade: Δ −1.3 ± 3.1 points, p ≈ 0.40. The test is inconclusive: a drop of about
3 points cannot be ruled out. If the observed gap stayed the same, p would reach about 0.24 at 600 games per platform and about
0.01 only at about 3,000. Kakuna's own fidelity needs the head-to-head test (plan Step 4.0c), and the battle count should be
recorded for any future run.

The Kakuna-vs-heuristics probe (`scripts/kakuna_calibration.sh`, October 16) is closed. Its decisions are superseded by the
70,024 Kakuna decisions in the opponent-model data (`report_opp_data.py`): Kakuna matches Greedy 38% of the time and MaxDamage 35%.

### Engine check of the opponent-type signal (Phase A)

Driver removed in the cleanup; 40 games per opponent, Greedy on our side. An opponent's agreement with our Greedy's and
MaxDamage's choices:

| Opponent | Matches Greedy | Matches MaxDamage |
|---|---|---|
| Greedy | 100.0% | 62.1% |
| MaxDamage | 38.6% | 100.0% |
| Eps25 | 76.8% | 45.1% |

## Limitations

* **Coverage:** results hold for teams our engine builds; Metamon cannot bring uncovered teams.
* **Protocol shortcuts:** cause tags (`[from] item: Leftovers`), in-turn event order, `[from] Baton Pass` and Heal
  Bell's team cure are simplified. The façade fidelity check found no detectable effect on Metamon's baselines, but its power is limited (see above).
* **One Metamon agent** (Kakuna). Larger agents may be stronger.
* **Random rules are partial:** the sweep varies mechanics and clauses only. Metamon plays them blind (zero-shot).
* **Power:** the baseline checks would miss subtle handicaps (ceiling effect for Kakuna). The head-to-head fidelity test (plan Step 4.0c) is the one that can detect them.

## Reproducing

```bash
source bridge/runner.sh                      # stop real Showdown first: the façade takes port 8000
python -m pytest -q tests/test_bridge_*.py   # protocol, server, Metamon parser, random rules
metamon_run mirror 3 800 3                   # Kakuna vs RareCandy, Gen 3 OU, 400 mirrored pairs
metamon_run own 3 400 13                     # own teams
rules_resume                                 # the random-rules sweep (resumable)
python -m bridge.sweep_report ~/rules/*.jsonl
python -m bridge.calib_compare REF.log FACADE.log --games 5000   # calibration check
```

Sharded Kakuna runs (`scripts/kakuna_shards.py`; the Phase 1 stages are in `scripts/phase1_kakuna.sh`):

```bash
python scripts/kakuna_shards.py --spec "$SPEC" --name NAME --k 0|all --pairs 400 --shards auto
    --start 200            # pairs 200..399 only: the same rules, teams and seeds as those pairs of a longer run
    --rule-set v2          # RARECANDY_RULE_SET: the random-rules list (v1, default: the original block; v2 adds R1-R8)
    --decision-log DIR     # RARECANDY_DECISION_LOG: the L7 decision records, joined to the results by scripts/l7_join.py
```

The façade passes each game's `(room, pair, swap, k, changed rules)` to the house bot (`bridge/house.py:attach_context`),
which an `AdaptiveBot` writes into its decision records. v1 rule draws are protected by `tests/test_rules_v1_golden.py`:
`RARECANDY_RULE_SET` unset or `v1` reproduces the original block byte for byte; v2 uses its own draws (a `-v2` suffix in
the pair's random seed), so the two blocks never share a pair.

## Seed blocks

| Seeds | Use |
|---|---|
| 7,700,000 + i | façade calibration games (each run restarts at 7,700,000) |
| 7,710,000 + 1000·run | Step 4 façade battles |
| 7,750,000 + 1000·run | Step 4: our bot's decisions |
| 7,760,000 | mirrored team pairs |
| 7,770,000 | sweep rules and teams (shared by every matchup and variant) |
| 7,790,000 | sweep engine-only battles; 7,799,000 timing positions |
| 7,800,000 + 1000·i | sweep façade battles (i = 1–5 RareCandy, 21–25 Greedy; variants reuse 1 and 5) |
| 7,850,000 + 1000·i | sweep: our bot's decisions |

## Data

`runs/metamon/`: `calibration/` (reference and façade results), `step4/` (one JSON line per game, plus summaries),
`rules/` (the sweep), `teams/` (teams dropped from each covered set, and why).