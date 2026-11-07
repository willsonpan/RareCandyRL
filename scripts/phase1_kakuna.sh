#!/usr/bin/env bash
# Phase 1 Kakuna runs (the research summary in README.md). Every stage is resumable: a finished run is skipped.
# On the Mac or PACE: `source scripts/env.sh` first (sets RC_PY, the rarecandy Python, which this script uses by default).
#
#   scripts/phase1_kakuna.sh status                # every result file and its game count (complete = 2 games per pair)
#   scripts/phase1_kakuna.sh check                 # specs, then engine-only wiring checks (3 pairs per lever)
#   scripts/phase1_kakuna.sh base                  # base k0 and kall, 400 pairs each, L7 logging on
#   scripts/phase1_kakuna.sh screens [LEVER..]     # levers l2 l3 l4 l5 l1 (default all), k0, pairs 0-199
#   scripts/phase1_kakuna.sh read                  # paired comparisons of every finished screen against the base, and the comparators
#   scripts/phase1_kakuna.sh confirm LEVER..       # pairs 200-399 of k0 for "maybe" levers, then the pooled comparison
#   scripts/phase1_kakuna.sh random LEVER..        # positive levers on kall, pairs 0-199 (against the kall base)
#   scripts/phase1_kakuna.sh comparators [NAME..]  # Mac reruns of the WSL comparators, 200 pairs on kall (see below)
#   scripts/phase1_kakuna.sh smoke                 # façade smoke under the v2 rule list (4 pairs)
#
# Comparators: v2_adaptive, v2_greedy, v2_original (step 2C.1, the v2 block) and v1_greedy, v1_original (the v1 block,
# for the same-platform comparison). The original bot is the slow one (several hours on one shard).
#
# Run `bash scripts/phase1_kakuna.sh check` first: it prints the specs and runs the engine-only wiring checks.
# BENCH (default runs/bench): results; L7 (default $BENCH/l7): decision logs, one directory per run.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-${RC_PY:-python}}
BENCH=${BENCH:-${RC_ROOT:-$PWD}/runs/bench}
L7=${L7:-$BENCH/l7}
SHARDS=${SHARDS:-auto}
ORIG="search:sharp:checkpoints/vq100k.pt"

die() { echo "$*" >&2; exit 2; }

# The frozen bot plus a lever fragment, e.g. spec ",own_top=2".
spec() { echo "adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced$1:checkpoints/vq100k.pt"; }

lever_opts() {
  case "$1" in
    l2) echo ",own_top=2" ;;
    l3) echo ",reply_k=2" ;;
    l4) echo ",endgame=2" ;;
    l5) echo ",min_gap=0.01" ;;
    l1) echo ",infer_path=checkpoints/infer_v1.pt" ;;
    *) echo "unknown lever '$1' (l1 l2 l3 l4 l5)" >&2; return 1 ;;
  esac
}

# run NAME K PAIRS SPEC [extra kakuna_shards args]
run() {
  local name=$1 k=$2 pairs=$3 s=$4; shift 4
  $PY scripts/kakuna_shards.py --spec "$s" --name "$name" --k "$k" --pairs "$pairs" --shards "$SHARDS" \
      --decision-log "$L7/${name}_k${k}" "$@"
}

res() { echo "$BENCH/kakuna_vs_b_$1_k$2.jsonl"; }

# rows FILE: game rows in a results file (0 if missing). complete FILE GAMES: the run has all its games.
# A run stopped by Ctrl-C still writes a partial merged file, so existence alone is not enough.
rows() { if [ -f "$1" ]; then wc -l < "$1" | tr -d ' '; else echo 0; fi; }
complete() { [ "$(rows "$1")" -ge "$2" ]; }

compare() { # NEW OLD: our score is seat p2 (RareCandy in every Kakuna run)
  $PY scripts/paired_compare.py "$1" "$2" || echo "  (no common complete pairs yet)"
}

# comparator NAME: one comparator run (200 pairs, kall)
comparator() {
  case "$1" in
    v2_adaptive) run p2v2_adaptive all 200 "$(spec '')" --rule-set v2 ;;
    v2_greedy)   run p2v2_greedy all 200 greedy --rule-set v2 ;;
    v2_original) run p2v2_original all 200 "$ORIG" --rule-set v2 ;;
    v1_greedy)   run p2v1_greedy all 200 greedy ;;
    v1_original) run p2v1_original all 200 "$ORIG" ;;
    *) die "unknown comparator '$1' (v2_adaptive v2_greedy v2_original v1_greedy v1_original)" ;;
  esac
}

case "${1:-}" in
  status)
    shopt -s nullglob
    for f in "$BENCH"/kakuna_vs_b_*.jsonl; do
      printf "%-42s %5s games\n" "$(basename "$f")" "$(rows "$f")"
    done
    ;;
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
    for l in ${*:-l2 l3 l4 l5 l1}; do
      opts=$(lever_opts "$l") || exit 2
      run "p1_$l" 0 200 "$(spec "$opts")"
    done
    ;;
  read)
    echo "== base k0: $(rows "$(res p1_base 0)") of 800 games"
    for l in l2 l3 l4 l5 l1; do
      f=$(res "p1_$l" 0)
      if complete "$f" 400; then echo "== $l (screen, pairs 0-199)"; compare "$f" "$(res p1_base 0)"
      elif [ -f "$f" ]; then echo "== $l: unfinished ($(rows "$f")/400 games)"; fi
    done
    if complete "$(res p1_base all)" 800; then
      f2a=$(res p2v2_adaptive all); f2g=$(res p2v2_greedy all); f2o=$(res p2v2_original all)
      if complete "$f2a" 400 && complete "$f2g" 400; then
        echo "== v2 block: our adaptive bot vs our Greedy bot (kall, 200 pairs)"; compare "$f2a" "$f2g"
      fi
      if complete "$f2a" 400 && complete "$f2o" 400; then
        echo "== v2 block: our adaptive bot vs the original bot (kall, 200 pairs)"; compare "$f2a" "$f2o"
      fi
      if complete "$(res p2v1_greedy all)" 400; then
        echo "== v1 block: adaptive vs Greedy (kall, pairs 0-199)"; compare "$(res p1_base all)" "$(res p2v1_greedy all)"
      fi
      if complete "$(res p2v1_original all)" 400; then
        echo "== v1 block: adaptive vs original (kall, pairs 0-199)"; compare "$(res p1_base all)" "$(res p2v1_original all)"
      fi
    else
      echo "== comparators: base kall not complete yet"
    fi
    ;;
  confirm)
    shift
    complete "$(res p1_base 0)" 800 || die "base k0 is not complete (run 'base' first)"
    for l in "$@"; do
      opts=$(lever_opts "$l") || exit 2
      complete "$(res "p1_$l" 0)" 400 || die "screen $l is not complete (run 'screens $l' first)"
      run "p1c_$l" 0 200 "$(spec "$opts")" --start 200
      cat "$(res "p1_$l" 0)" "$(res "p1c_$l" 0)" > "$(res "p1pool_$l" 0)"
      echo "== $l confirmation (pairs 200-399)"; compare "$(res "p1c_$l" 0)" "$(res p1_base 0)"
      echo "== $l pooled (pairs 0-399)";        compare "$(res "p1pool_$l" 0)" "$(res p1_base 0)"
    done
    ;;
  random)
    shift
    complete "$(res p1_base all)" 800 || die "base kall is not complete (run 'base' first)"
    for l in "$@"; do
      opts=$(lever_opts "$l") || exit 2
      run "p1r_$l" all 200 "$(spec "$opts")"
      echo "== $l on random rules (pairs 0-199)"; compare "$(res "p1r_$l" all)" "$(res p1_base all)"
    done
    ;;
  comparators)
    shift
    for n in ${*:-v2_adaptive v2_greedy v2_original v1_greedy v1_original}; do
      comparator "$n"
    done
    ;;
  smoke)
    run p1_v2smoke all 4 "$(spec '')" --rule-set v2 --shards 1 --force
    ;;
  *)
    sed -n '2,17p' "$0"
    exit 2
    ;;
esac
