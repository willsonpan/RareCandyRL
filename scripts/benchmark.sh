#!/usr/bin/env bash
# Phase B benchmark: the same fixed seed blocks for every bot, so numbers are comparable across changes.
#   Blocks: k0 = standard Gen 3 OU (no rules changed); kall = every eligible rule randomised per pair.
#   Seeds: RULES_SEED 7770000 (the Kakuna sweep's own block; k0 here is the 200-pair baseline of 23.8%).
#
#   tr -d '\r' < scripts/benchmark.sh | bash -s -- engine "<bot spec>"   # Greedy, MaxDamage, Eps25 (engine, fast)
#   tr -d '\r' < scripts/benchmark.sh | bash -s -- kakuna "<bot spec>"  # Kakuna on k0 and kall (Showdown, ~45 min each)
#   tr -d '\r' < scripts/benchmark.sh | bash -s -- report              # table of every result in $BENCH
#
# The bot spec is an h2h spec, e.g. "search:sharp:checkpoints/vq100k.pt" (the current bot) or "search:sharp".
# Name the run with BENCH_NAME (default: the spec with non-alphanumerics replaced) so results do not overwrite.
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
MODE="${1:-}"
SPEC="${2:-search:sharp:checkpoints/vq100k.pt}"
BENCH="${BENCH:-$HOME/bench}"
ENGINE_PAIRS="${ENGINE_PAIRS:-200}"
KAKUNA_PAIRS="${KAKUNA_PAIRS:-200}"
RULES_SEED=7770000
WORKERS="${WORKERS:-12}"
NAME="${BENCH_NAME:-$(echo "$SPEC" | tr -c 'A-Za-z0-9' '_' | sed 's/_*$//')}"
mkdir -p "$BENCH"

engine () {   # engine SPEC: SPEC vs Greedy, MaxDamage and Eps25 on the k0 block, straight in the engine
  local opp
  for opp in greedy maxdamage eps25; do
    local out="$BENCH/engine_${NAME}_vs_${opp}_k0.jsonl"
    python -m bridge.rule_sweep local --flips 0 --pairs "$ENGINE_PAIRS" --seed "$RULES_SEED" \
        --a "$opp" --b "$SPEC" --names "$opp,Bot" --workers "$WORKERS" --out "$out" \
        > "$out.log" 2>&1 || { echo "engine $opp failed:"; tail -5 "$out.log"; continue; }
    python -m bridge.eval_metamon "$out" --house Bot | tail -n 1 | sed "s/^/vs $opp: /"
  done
}

kakuna () {   # kakuna SPEC: Kakuna vs SPEC on k0 and kall (Showdown façade + Metamon Kakuna)
  source <(tr -d '\r' < bridge/runner.sh)
  VARIANT_DIR="$BENCH" VARIANT_PAIRS="$KAKUNA_PAIRS" VPAR="${VPAR:-3}"
  local k
  for k in 0 all; do
    variant_run "b_${NAME}" "$SPEC" "$k"   # the seed block is set by k (same as the Kakuna sweep)
  done
}

report () {   # every result in $BENCH: Kakuna rows with CIs against the baselines, then the engine rows
  python -m bridge.variant_report --baseline "$HOME/rules/kakuna_vs_rarecandy_k0.jsonl" \
      "$HOME/rules/kakuna_vs_rarecandy_kall.jsonl" --variants "$BENCH"/kakuna_vs_*.jsonl
  for f in "$BENCH"/engine_*.jsonl; do
    [ -f "$f" ] && python -m bridge.eval_metamon "$f" --house Bot | tail -n 1 | sed "s|^|$(basename "$f"): |"
  done
}

case "$MODE" in
  engine) engine ;;
  kakuna) kakuna ;;
  report) report ;;
  *) echo "usage: benchmark.sh engine|kakuna|report [bot spec]"; exit 2 ;;
esac
