#!/usr/bin/env bash
# Phase A calibration against Kakuna: the façade logs, for each decision of KakunaMM1, Greedy's and MaxDamage's option
# in the same state (bridge/server.py --decision-log). 300 pairs of games are played with 3 Metamon clients, so
# KakunaMM1 plays about 100 of them. Needs port 8000 free. Output: $VARIANT_DIR/calib.facade.jsonl.
#   tr -d '\r' < scripts/kakuna_calibration.sh | bash -s
set -u
# Paths: RC_ROOT is the repo, RC_PY the Python of the rarecandy env (both set by scripts/env.sh).
: "${RC_ROOT:?source scripts/env.sh first}"
if [ -n "${RC_PY:-}" ]; then export PATH="$(dirname "$RC_PY"):$PATH"; fi
export METAMON_CACHE_DIR="${METAMON_CACHE_DIR:-$HOME/metamon_cache}"
cd "${RC_ROOT:?source scripts/env.sh first}" || exit 1
source <(tr -d '\r' < bridge/runner.sh)
DIR=$HOME/calib
PAR=3
mkdir -p "$DIR"
rm -f "$DIR/calib.facade.jsonl"   # the decision log appends; start empty

_house_match "$DIR" "calib" 3 300 "$HOUSE" \
    --backend random-rules --flips 0 --rules-seed "$RULES_SEED" \
    --house-spec "search:sharp:checkpoints/vq100k.pt" \
    --seed 7820000 --house-seed 7870000 \
    --decision-log "$DIR/calib.facade.jsonl" --decision-user KakunaMM1
echo "calibration run finished"
