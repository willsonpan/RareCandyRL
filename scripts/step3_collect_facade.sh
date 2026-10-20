#!/usr/bin/env bash
# Step 3, façade side: a Metamon agent plays the recording house; every decision of the agent is recorded.
#   tr -d '\r' < scripts/step3_collect_facade.sh | bash -s -- AGENT SOURCE FLIPS GAMES SEED
#   e.g. ... -- Kakuna kakuna 0 800 8300000
# AGENT: Metamon agent (Kakuna, Minikazam, MediumIL, ...). SOURCE: name in the data (prefix heldout_ = test only).
# FLIPS: 0 (Gen 3 OU) or all (random rules). SEED: rules seed of this run (each run its own; never 7770000).
# Env: HOUSE_SPEC (default greedy; e.g. search_fast), OUT (default ~/probe/step3).
# Port 8000 is used by the façade: nothing else may hold it (this script stops any running bridge.server).
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
AGENT="${1:?agent}"; SOURCE="${2:?source}"; FLIPS="${3:-0}"; GAMES="${4:-100}"; SEED="${5:?seed}"
HOUSE_SPEC="${HOUSE_SPEC:-greedy}"
OUT="${OUT:-$HOME/probe/step3}"
DIR="$OUT/facade/${SOURCE}_k${FLIPS}_s${SEED}"
mkdir -p "$DIR" "$OUT/rec"
export RARECANDY_OPP_LOG="$OUT/rec"
SPEC="record@source=$SOURCE:$HOUSE_SPEC"
echo "== $SOURCE: $AGENT vs house '$HOUSE_SPEC', k=$FLIPS, $GAMES games, seed $SEED -> $DIR"
pkill -f bridge.server; sleep 2
setsid -f bash -c "python -m bridge.server --backend engine --results '$DIR/games.jsonl' --formats gen3ou --house House --house-workers 1 --backend random-rules --flips $FLIPS --rules-seed $SEED --house-spec '$SPEC' --seed $((SEED + 1)) --house-seed $((SEED + 2))" > "$DIR/facade.log" 2>&1 < /dev/null
sleep 30
if ! ss -ltn | grep -q ':8000 '; then echo "façade did not start"; tail -5 "$DIR/facade.log"; exit 1; fi
start=$(date +%s)
python scripts/probe_kakuna_probs.py "$DIR/client.jsonl" --agent "$AGENT" --eval_type challenge --role challenger \
    --username "${AGENT}Probe" --opponent_username House --gens 3 --formats ou --total_battles "$GAMES" \
    --team_set competitive_rc > "$DIR/probe.log" 2>&1
code=$?
pkill -f bridge.server; sleep 2
secs=$(( $(date +%s) - start ))
games=$(wc -l < "$DIR/games.jsonl" 2>/dev/null || echo 0)
echo "== $SOURCE: client exit $code, $games games in $((secs / 60)) min ($(( secs / (games > 0 ? games : 1) )) s/game)"
grep -c "record $SOURCE" "$DIR/facade.log" | xargs -I{} echo "   recorder errors in facade.log: {}"