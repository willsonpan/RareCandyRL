#!/usr/bin/env bash
# Step 4.0c (part 1, runnable): two Metamon baselines play on real Showdown (the reference) and through the façade
# (engine backend), same teams and battle count. bridge.calib_compare checks the win/loss/tie counts (chi-square, p > 0.01).
#
#   bash scripts/fidelity_4_0c.sh [PLAYER=GymLeader] [OPPONENT=Grunt] [BATTLES=200]   # 200 battles = 1,000 games per side
#
# PLAYER and OPPONENT must be Metamon baseline names (see get_all_baseline_names() in vendor/metamon/metamon/baselines).
# Kakuna is not a baseline, and our bot cannot play on real Showdown: bridge/house.py plays only inside the façade,
# with no Showdown client. The stand-in and Greedy matchups of step 4.0c need a real-Showdown client for our bot
# first (not built yet).
# Smoke-tested Oct 30 (2 battles, Mac: both sides on paper_replays_rc, no façade errors). Run the 2-battle smoke
# first when the code changes: `bash scripts/fidelity_4_0c.sh GymLeader Grunt 2`.
# Each client run stops after FID_TIMEOUT seconds (default 3600), or when the façade exits.
# Port 8000 is used by real Showdown and by the façade, so nothing else may hold it.
# Output: $FID/<PLAYER>_vs_<OPPONENT>/{showdown,ref,facade_server,facade,calib}.log
set -euo pipefail
: "${RC_ROOT:?source scripts/env.sh first}"
cd "$RC_ROOT"
PY=${PY:-${RC_PY:-python}}
PLAYER=${1:-GymLeader}
OPP=${2:-Grunt}
N=${3:-200}
FID=${FID:-$RC_ROOT/runs/fidelity}
OUT="$FID/${PLAYER}_vs_${OPP}"
SHOW="$RC_ROOT/vendor/metamon/server/pokemon-showdown"
mkdir -p "$OUT"

port_busy() { nc -z 127.0.0.1 8000 >/dev/null 2>&1; }
wait_port() {
  for _ in $(seq 60); do port_busy && return 0; sleep 1; done
  echo "nothing is listening on port 8000" >&2; return 1
}
stop_pid() { kill "$1" 2>/dev/null || true; wait "$1" 2>/dev/null || true; sleep 2; }
alive() {  # a zombie (exited, not yet reaped) counts as dead
  local st; st=$(ps -o stat= -p "$1" 2>/dev/null || true)
  [ -n "$st" ] && [[ "$st" != Z* ]]
}
# run_guarded WATCH_PID SECONDS cmd...: run cmd, but stop it after SECONDS, or as soon as WATCH_PID (the server)
# exits. A client whose server dies waits forever for battles that never start, so this is what stops the hang.
run_guarded() {
  local watch=$1 secs=$2 pid t=0; shift 2
  "$@" & pid=$!
  while alive "$pid"; do
    sleep 2; t=$((t + 2))
    if [ "$t" -ge "$secs" ]; then
      echo "stopped after ${secs}s (FID_TIMEOUT); the client was still waiting" >&2
      kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; return 124
    fi
    if [ -n "$watch" ] && ! alive "$watch"; then
      echo "the server exited while the client was running; stopped the client" >&2
      kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; return 125
    fi
  done
  wait "$pid"
}
TIMEOUT=${FID_TIMEOUT:-3600}      # seconds per client run; the validator's first pass over 1,146 teams takes a few minutes

port_busy && { echo "port 8000 is busy: stop Showdown or the façade first" >&2; exit 2; }

# 1. reference: real Showdown, both players Metamon agents, valid paper teams (compete_ref checks them)
(cd "$SHOW" && exec node pokemon-showdown start --no-security) > "$OUT/showdown.log" 2>&1 &
SHOW_PID=$!
wait_port || { stop_pid "$SHOW_PID"; exit 1; }
run_guarded "$SHOW_PID" "$TIMEOUT" "$PY" bridge/compete_ref.py --set paper_replays_rc --battle_format gen3ou \
    --player "$PLAYER" --opponent "$OPP" --battles "$N" > "$OUT/ref.log" 2>&1 \
  || echo "reference run exited with an error (see $OUT/ref.log)"
stop_pid "$SHOW_PID"

# 2. the façade (no house: both players are Metamon agents, the same teams as the reference)
"$PY" -m bridge.server --backend engine --port 8000 --formats gen3ou --results "$OUT/facade.jsonl" \
    > "$OUT/facade_server.log" 2>&1 &
FAC_PID=$!
wait_port || { stop_pid "$FAC_PID"; exit 1; }
run_guarded "$FAC_PID" "$TIMEOUT" "$PY" bridge/compete_ref.py --set paper_replays_rc --battle_format gen3ou \
    --player "$PLAYER" --opponent "$OPP" --battles "$N" > "$OUT/facade.log" 2>&1 \
  || echo "façade run exited with an error (see $OUT/facade.log and $OUT/facade_server.log)"
stop_pid "$FAC_PID"

# 3. the check: calib_compare reads the 'Wins / Loses / Ties' lines; each battle is 5 games (see its docstring)
"$PY" -m bridge.calib_compare "$OUT/ref.log" "$OUT/facade.log" --games $((5 * N)) | tee "$OUT/calib.log"
