#!/usr/bin/env bash
# Phase 1 Kakuna runs (RESEARCH_PLAN.md section 5), in WSL. Every stage is resumable: a finished run is skipped.
#
#   scripts/phase1_kakuna.sh base            # night 1-2: base k0 and kall, 400 pairs, L7 logging on
#   scripts/phase1_kakuna.sh screens [LEVER..] # nights 3-5: levers l2 l3 l4 l5 l1 (default all), k0, pairs 0-199
#   scripts/phase1_kakuna.sh read            # paired comparisons of every finished screen against the base
#   scripts/phase1_kakuna.sh confirm LEVER.. # pairs 200-399 of k0 for "maybe" levers, then the pooled comparison
#   scripts/phase1_kakuna.sh random LEVER..  # positive levers on kall, pairs 0-199 (paired against the kall base)
#   scripts/phase1_kakuna.sh smoke           # façade smoke under the v2 rule list (4 pairs; after T2 is merged)
#
# Run `bash scripts/phase1_kakuna.sh check` first: it prints the specs and runs the engine-only wiring checks.
# BENCH (default ~/bench): results; L7 (default $BENCH/l7): decision logs, one directory per run.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
BENCH=${BENCH:-$HOME/bench}
L7=${L7:-$BENCH/l7}
SHARDS=${SHARDS:-auto}

# The frozen bot plus a lever fragment, e.g. spec ",own_top=2".
spec() { echo "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced$1:checkpoints/vq100k.pt"; }

lever_opts() {
  case "$1" in
    l2) echo ",own_top=2" ;;
    l3) echo ",reply_k=2" ;;
    l4) echo ",endgame=2" ;;
    l5) echo ",min_gap=0.01" ;;
    l1) echo ",infer_path=checkpoints/infer_v1.pt" ;;
    *) echo "unknown lever '$1' (l1 l2 l3 l4 l5)" >&2; exit 2 ;;
  esac
}

# run NAME K PAIRS SPEC [extra kakuna_shards args]
run() {
  local name=$1 k=$2 pairs=$3 s=$4; shift 4
  $PY scripts/kakuna_shards.py --spec "$s" --name "$name" --k "$k" --pairs "$pairs" --shards "$SHARDS" \
      --decision-log "$L7/${name}_k${k}" "$@"
}

res() { echo "$BENCH/kakuna_vs_b_$1_k$2.jsonl"; }

compare() { # NEW OLD
  $PY scripts/paired_compare.py "$1" "$2"
}

case "${1:-}" in
  check)
    echo "base spec: $(spec '')"
    for l in l2 l3 l4 l5 l1; do echo "$l spec:   $(spec "$(lever_opts $l)")"; done
    # engine-only: each lever plays 3 pairs against Greedy, with the decision log on, and the log is joined
    rm -rf /tmp/p1_check && mkdir -p /tmp/p1_check
    for l in l2 l3 l4 l5 l1; do
      RARECANDY_DECISION_LOG=/tmp/p1_check/$l $PY -m bridge.rule_sweep local --flips 0 --pairs 3 --workers 3 \
          --a "$(spec "$(lever_opts $l)")" --b greedy --names RareCandy,Greedy --out /tmp/p1_check/$l.jsonl
      $PY scripts/l7_join.py --decisions /tmp/p1_check/$l --results /tmp/p1_check/$l.jsonl --out /tmp/p1_check/$l.npz
    done
    ;;
  base)
    run p1_base 0 400 "$(spec '')"
    run p1_base all 400 "$(spec '')"
    ;;
  screens)
    shift
    levers=${*:-l2 l3 l4 l5 l1}
    for l in $levers; do
      run "p1_$l" 0 200 "$(spec "$(lever_opts "$l")")"
    done
    ;;
  read)
    for l in l2 l3 l4 l5 l1; do
      f=$(res "p1_$l" 0)
      [ -f "$f" ] && { echo "== $l (screen, pairs 0-199)"; compare "$f" "$(res p1_base 0)"; }
    done
    ;;
  confirm)
    shift
    for l in "$@"; do
      run "p1c_$l" 0 200 "$(spec "$(lever_opts "$l")")" --start 200
      cat "$(res "p1_$l" 0)" "$(res "p1c_$l" 0)" > "$(res "p1pool_$l" 0)"
      echo "== $l confirmation (pairs 200-399)"; compare "$(res "p1c_$l" 0)" "$(res p1_base 0)"
      echo "== $l pooled (pairs 0-399)";        compare "$(res "p1pool_$l" 0)" "$(res p1_base 0)"
    done
    ;;
  random)
    shift
    for l in "$@"; do
      run "p1r_$l" all 200 "$(spec "$(lever_opts "$l")")"
      echo "== $l on random rules (pairs 0-199)"; compare "$(res "p1r_$l" all)" "$(res p1_base all)"
    done
    ;;
  smoke)
    run p1_v2smoke all 4 "$(spec '')" --rule-set v2 --shards 1 --force
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 2
    ;;
esac
