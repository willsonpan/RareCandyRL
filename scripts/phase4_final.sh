#!/usr/bin/env bash
# Phase 4 final evaluation (the research summary in README.md): the paper's tables, on fresh seeds that nothing was tuned on.
#   rules 9,100,000; battles 9,200,000; house 9,250,000
#
#   bash scripts/phase4_final.sh GROUP     GROUP: mirror_fixed | mirror_v1 | mirror_v2 | own_fixed | own_v1 | heldout | engine | all
#   bash scripts/phase4_final.sh report    prints every comparison from runs/bench and runs/phase4 (run after the fetch)
#
# Kakuna groups use scripts/kakuna_shards.py (resumable: a finished run is skipped). Engine runs use battle_bot.h2h
# and are skipped when their JSON exists. Each group is one PACE array task (pace/phase4_final.slurm).
#
# Environment:
#   FINAL_SPEC     our final bot (default: the frozen spec, section 2). Change it only after the Phase 3 freeze decision.
#   ORIGINAL_SPEC  the original bot (default: search:sharp with the V100k leaf, as in p2v2_original_kall)
#   PAIRS          pairs per Kakuna run (default 400; held-out runs use 200)
#   SHARDS         shard count (default auto)
#   RC_PORT_BASE   first port of the shard runs (default 7100; each array task uses its own block)
#   H2H_WORKERS    worker processes for the engine runs (default 4)
#
# Own-team runs set the four team switches (section 9): Kakuna's competitive team for its side; for the full system our team
# comes from the team model (RARECANDY_MODEL_TEAM=1). The control has no model team (RARECANDY_MODEL_TEAM=0), so our side
# plays a random team from the generator. Held-out runs use the Metamon agents MediumIL and Alakazam in place of Kakuna.
# Not in this script: Kakuna's own-team runs at the ORIGINAL bot.
set -euo pipefail

: "${RC_PY:?source scripts/env.sh (PACE) or scripts/env_mac.sh (Mac) first}"
cd "${RC_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="$RC_PY"

FINAL_SPEC=${FINAL_SPEC:-"adaptive@model=checkpoints/opp_v2.pt,v2_path=checkpoints/v2_p2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"}
ORIGINAL_SPEC=${ORIGINAL_SPEC:-"search:sharp:checkpoints/vq100k.pt"}
PAIRS=${PAIRS:-400}
HELD_PAIRS=200
SHARDS=${SHARDS:-auto}
PORT=${RC_PORT_BASE:-7100}
H2H_WORKERS=${H2H_WORKERS:-4}
RULES_SEED=9100000
BATTLE_SEED=9200000
HOUSE_SEED=9250000
OUT=runs/phase4
BENCH=runs/bench
mkdir -p "$OUT"

# kakuna NAME SPEC K RULE_SET [AGENT] [PAIRS]: one Kakuna (or held-out agent) run, mirrored or with the own-team env
kakuna() {
  local name=$1 spec=$2 k=$3 rs=$4 agent=${5:-Kakuna} pairs=${6:-$PAIRS}
  echo "== kakuna $name  k=$k rules=$rs agent=$agent pairs=$pairs  team_model=${RARECANDY_MODEL_TEAM:-0}  $(date)"
  "$PY" scripts/kakuna_shards.py --spec "$spec" --name "$name" --k "$k" --rule-set "$rs" --start 0 --pairs "$pairs" \
      --shards "$SHARDS" --rules-seed $RULES_SEED --battle-seed-base $BATTLE_SEED --house-seed-base $HOUSE_SEED \
      --port-base "$PORT" --agent "$agent"
}

# own_team FLAG: the four team switches; FLAG 1 = full system (model team), 0 = random-team control
own_team() {
  export RARECANDY_OPP_TEAM_SET=competitive_rc RARECANDY_OPP_TEAM_SIDE=0 RARECANDY_MODEL_TEAM=$1 RARECANDY_MODEL_TEAM_SIDE=1
}

# engine NAME SPEC BOT RULES: one engine head-to-head, 200 pairs, skipped if its JSON exists.
# RULES = fixed (Gen 3 OU) | v1 (random, original rule list) | v2 (random, also R1-R8)
engine() {
  local name=$1 spec=$2 bot=$3 rules=$4 share=1.0
  local json="$OUT/engine_${name}_${bot}_${rules}.json"
  if [ -f "$json" ]; then echo "skip $json (done)"; return; fi
  echo "== engine $name vs $bot, $rules rules, pairs=$HELD_PAIRS  $(date)"
  if [ "$rules" = fixed ]; then
    share=0
    "$PY" -m battle_bot.h2h --a "$spec" --b "$bot" --pairs "$HELD_PAIRS" --random-rules-share "$share" \
        --seed $BATTLE_SEED --workers "$H2H_WORKERS" --json "$json"
  elif [ "$rules" = v2 ]; then
    "$PY" -m battle_bot.h2h --a "$spec" --b "$bot" --pairs "$HELD_PAIRS" --random-rules-share "$share" \
        --rule-set v2 --seed $BATTLE_SEED --workers "$H2H_WORKERS" --json "$json"
  else
    "$PY" -m battle_bot.h2h --a "$spec" --b "$bot" --pairs "$HELD_PAIRS" --random-rules-share "$share" \
        --seed $BATTLE_SEED --workers "$H2H_WORKERS" --json "$json"
  fi
}

group_mirror_fixed() {
  kakuna fin_fixed_orig "$ORIGINAL_SPEC" 0 v1
  kakuna fin_fixed_final "$FINAL_SPEC" 0 v1
}
group_mirror_v1() {
  kakuna fin_v1_orig "$ORIGINAL_SPEC" all v1
  kakuna fin_v1_final "$FINAL_SPEC" all v1
}
group_mirror_v2() {
  kakuna fin_v2_orig "$ORIGINAL_SPEC" all v2
  kakuna fin_v2_final "$FINAL_SPEC" all v2
}
group_own_fixed() {
  ( own_team 1; kakuna fin_own_fixed_full "$FINAL_SPEC" 0 v1 )
  ( own_team 0; kakuna fin_own_fixed_ctl "$FINAL_SPEC" 0 v1 )
}
group_own_v1() {
  ( own_team 1; kakuna fin_own_v1_full "$FINAL_SPEC" all v1 )
  ( own_team 0; kakuna fin_own_v1_ctl "$FINAL_SPEC" all v1 )
}
group_heldout() {
  for agent in MediumIL Alakazam; do
    tag=$(echo "$agent" | tr '[:upper:]' '[:lower:]')
    ( own_team 1; kakuna "fin_ho_${tag}_fixed" "$FINAL_SPEC" 0 v1 "$agent" "$HELD_PAIRS" )
    ( own_team 1; kakuna "fin_ho_${tag}_v1" "$FINAL_SPEC" all v1 "$agent" "$HELD_PAIRS" )
  done
}
group_engine() {
  for bot in greedy maxdamage; do
    for rules in fixed v1 v2; do
      engine final "$FINAL_SPEC" "$bot" "$rules"
      engine orig "$ORIGINAL_SPEC" "$bot" "$rules"
    done
  done
}

report() {
  "$PY" scripts/phase4_report.py --bench "$BENCH" --phase4 "$OUT"
}

case "${1:-}" in
  mirror_fixed) group_mirror_fixed ;;
  mirror_v1)    group_mirror_v1 ;;
  mirror_v2)    group_mirror_v2 ;;
  own_fixed)    group_own_fixed ;;
  own_v1)       group_own_v1 ;;
  heldout)      group_heldout ;;
  engine)       group_engine ;;
  all)
    group_mirror_fixed; group_mirror_v1; group_mirror_v2
    group_own_fixed; group_own_v1; group_heldout; group_engine ;;
  report)       report ;;
  *) echo "usage: bash scripts/phase4_final.sh {mirror_fixed|mirror_v1|mirror_v2|own_fixed|own_v1|heldout|engine|all|report}" >&2; exit 2 ;;
esac
echo "== $(date)  done: ${1}"
