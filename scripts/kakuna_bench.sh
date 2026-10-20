#!/usr/bin/env bash
# Kakuna benchmark on chosen rule settings (benchmark.sh's kakuna mode always runs both k0 and kall).
#   tr -d '\r' < scripts/kakuna_bench.sh | bash -s -- "<bot spec>" "0"         # fixed rules only
#   tr -d '\r' < scripts/kakuna_bench.sh | bash -s -- "<bot spec>" "all"       # random rules only
#   tr -d '\r' < scripts/kakuna_bench.sh | bash -s -- "<bot spec>" "0 all"     # both
# Env: BENCH_NAME (run name; results $BENCH/kakuna_vs_b_<name>_k<k>.jsonl), KAKUNA_PAIRS (200), VPAR (3),
# BENCH (~/bench). Same seed blocks as benchmark.sh; `benchmark.sh report` shows the results.
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
SPEC="${1:?bot spec}"
KS="${2:-0}"
BENCH="${BENCH:-$HOME/bench}"
KAKUNA_PAIRS="${KAKUNA_PAIRS:-200}"
NAME="${BENCH_NAME:-$(echo "$SPEC" | tr -c 'A-Za-z0-9' '_' | sed 's/_*$//')}"
mkdir -p "$BENCH"

run () {   # in a function, like benchmark.sh, so runner.sh sees no positional arguments
  source <(tr -d '\r' < bridge/runner.sh)
  VARIANT_DIR="$BENCH" VARIANT_PAIRS="$KAKUNA_PAIRS" VPAR="${VPAR:-3}"
  local k
  for k in $KS; do
    variant_run "b_${NAME}" "$SPEC" "$k"
  done
}
run
