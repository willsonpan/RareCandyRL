#!/usr/bin/env bash
# Item A (README section 16): the frozen bot on a real Pokemon Showdown server (the Mac's node server, port 8000).
#   1. frozen bot vs Greedy: both are our bots (bridge/bot_client.py --opp-spec greedy), N battles.
#   2. frozen bot vs Kakuna: Kakuna is a Metamon agent that challenges our bot (--accept), N battles.
# Both use one fixed pair of paper teams (paper_replays_rc, gen 3 OU), so the matchups are not paired with each other.
# Run the fidelity check first (bridge.bot_check, see the notes in the reply). Nothing else may hold port 8000.
#
#   bash scripts/realserver_matchups.sh [N=100] [OUT=runs/realserver]
#   bash scripts/realserver_matchups.sh 2 /tmp/rs_test          # 2-battle smoke test first
#
# Output: $OUT/frozen_vs_greedy.json, $OUT/frozen_vs_kakuna.json (our won/lost counts), logs next to them, and a
# summary with 95% Wilson intervals on our win rate (ties count as half).
#
# Third argument: the server. "showdown" (default) is the real Showdown server; "facade" is our engine behind the same
# protocol (bridge.server --backend engine), for the like-for-like check against the real server with the same teams:
#   bash scripts/realserver_matchups.sh 200 runs/facade facade
# Compare the two with: python scripts/platform_compare.py runs/realserver runs/facade
set -euo pipefail
: "${RC_ROOT:?source scripts/env.sh first}"
cd "$RC_ROOT"
PY=${RC_PY:-python}
N=${1:-100}
OUT=${2:-runs/realserver}
mkdir -p "$OUT"

T="metamon_cache/teams_valid/paper_replays_rc/gen3ou"
OWN="$T/00000_00000_team_0.gen3ou_team"
OPP="$T/00001_00001_team_1.gen3ou_team"
FROZEN="adaptive@model=checkpoints/opp_v2.pt:sharp@rollout_switches=forced:checkpoints/vq100k.pt"
SHOW="$RC_ROOT/vendor/metamon/server/pokemon-showdown"
SERVER="ws://localhost:8000/showdown/websocket"
KAKUNA_USER="KakunaRS"
OUR_USER="RareCandyRS"

KIND=${3:-showdown}
if nc -z 127.0.0.1 8000 2>/dev/null; then echo "port 8000 is busy: stop the façade or Showdown first" >&2; exit 2; fi

# exec: the server process itself is $!, so it can be stopped cleanly
if [ "$KIND" = facade ]; then
  (cd "$RC_ROOT" && exec "$PY" -m bridge.server --backend engine --port 8000 --formats gen3ou) > "$OUT/server.log" 2>&1 &
else
  (cd "$SHOW" && exec node pokemon-showdown start --no-security) > "$OUT/server.log" 2>&1 &
fi
SHOWDOWN=$!
cleanup() { kill "$SHOWDOWN" 2>/dev/null || true; wait "$SHOWDOWN" 2>/dev/null || true; }
trap cleanup EXIT
for _ in $(seq 120); do nc -z 127.0.0.1 8000 2>/dev/null && break; sleep 1; done
nc -z 127.0.0.1 8000 2>/dev/null || { echo "$KIND server did not start; see $OUT/server.log" >&2; exit 1; }
echo "== $KIND server up (pid $SHOWDOWN), $N battles per matchup"

echo "== 1. frozen bot vs Greedy"
"$PY" -m bridge.bot_client --server "$SERVER" --team "$OWN" --opp-team "$OPP" --battles "$N" \
    --spec "$FROZEN" --opp-spec greedy > "$OUT/frozen_vs_greedy.json" 2> "$OUT/frozen_vs_greedy.log"
tail -n 1 "$OUT/frozen_vs_greedy.json"

echo "== 2. frozen bot vs Kakuna"
"$PY" -m bridge.bot_client --server "$SERVER" --team "$OWN" --opp-team "$OPP" --battles "$N" \
    --spec "$FROZEN" --accept "$KAKUNA_USER" --username "$OUR_USER" > "$OUT/frozen_vs_kakuna.json" 2> "$OUT/frozen_vs_kakuna.log" &
BOT=$!
sleep 20                              # our bot is ready to accept before Kakuna challenges
"$PY" scripts/metamon_client.py --port 8000 -- --agent Kakuna --eval_type challenge --role challenger \
    --username "$KAKUNA_USER" --opponent_username "$OUR_USER" --gens 3 --formats ou \
    --total_battles "$N" --team_set paper_replays_rc > "$OUT/kakuna_client.log" 2>&1 || true
wait "$BOT" || true
tail -n 1 "$OUT/frozen_vs_kakuna.json"

echo "== summary (our win rate, ties as half, 95% Wilson interval)"
"$PY" - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path
out = Path(sys.argv[1])
def wilson(s, n, z=1.96):
    if n == 0: return float("nan"), float("nan")
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
for name in ("frozen_vs_greedy", "frozen_vs_kakuna"):
    path = out / f"{name}.json"
    try:
        r = json.loads(path.read_text().strip().splitlines()[-1])
    except Exception as e:
        print(f"{name}: no result ({e})"); continue
    n = r["battles"]; w = r["won"]; l = r["lost"]; t = n - w - l
    s = w + 0.5 * t
    lo, hi = wilson(s, n)
    print(f"{name}: {100 * s / max(n, 1):.1f}% over {n} battles (W {w} / L {l} / T {t}), 95% CI {100 * lo:.1f}-{100 * hi:.1f}%")
PY
echo "== done: $OUT"
