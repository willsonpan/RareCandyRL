# Façade runs against Metamon agents, and the random-rules sweep.
#
#   cd "<repo>"; source bridge/runner.sh
#   metamon_smoke                         # 20 Gen 3 games with mirrored teams, timed
#   metamon_run MODE GEN GAMES RUN_ID     # standard formats; MODE mirror|own; RUN_ID picks the seed block
#   rules_smoke                           # 3 pairs at k = 2 for every sweep matchup, into ~/rules_smoke
#   rules_sweep                           # the full sweep over $KS, then the report
#   rules_facade MATCH K I                # one façade matchup at k: MATCH rarecandy|greedy, I = seed index
#   rules_local K                         # RareCandy vs Greedy at k, straight in the engine
#
# Real Showdown must be stopped: the façade takes port 8000.
# Variables: AGENT (Kakuna), HOUSE (RareCandy), HOUSE_SPEC, PAR (1), MIRROR_SET (paper_replays_rc),
#            RULES_DIR (~/rules), RULES_SEED (7770000), RULES_PAIRS (200), KS ("0 1 2 4 all"), WORKERS (4).

AGENT="${AGENT:-Kakuna}"
HOUSE="${HOUSE:-RareCandy}"
HOUSE_SPEC="${HOUSE_SPEC:-search:sharp:checkpoints/vq100k.pt}"
MIRROR_SET="${MIRROR_SET:-paper_replays_rc}"
RUNS="$HOME/step4"
RULES_DIR="${RULES_DIR:-$HOME/rules}"
RULES_SEED="${RULES_SEED:-7770000}"
RULES_PAIRS="${RULES_PAIRS:-200}"
WORKERS="${WORKERS:-4}"

start_facade () {   # start_facade LOGFILE RESULTS.jsonl [more server arguments]
  local log="$1" results="$2"; shift 2
  if ss -ltn | grep -q ':8000 '; then echo "port 8000 is busy: stop Showdown first"; return 1; fi
  rm -f "$results"
  python -m bridge.server --backend engine --results "$results" "$@" > "$log" 2>&1 &
  FACADE=$!
  for i in $(seq 120); do
    ss -ltn | grep -q ':8000 ' && kill -0 $FACADE 2>/dev/null && return 0
    kill -0 $FACADE 2>/dev/null || break
    sleep 1
  done
  echo "façade did not start:"; tail -5 "$log"; return 1
}

stop_facade () {
  kill $FACADE 2>/dev/null
  wait $FACADE 2>/dev/null
  sleep 1
}

_house_match () {   # _house_match DIR TAG GEN GAMES HOUSE [server arguments...]
  local dir="$1" tag="$2" gen="$3" games="$4" house="$5"; shift 5
  local par="${PAR:-1}"
  mkdir -p "$dir"
  start_facade "$dir/$tag.facade.log" "$dir/$tag.jsonl" --formats "gen${gen}ou" --house "$house" \
      --house-workers "$par" "$@" || return 1
  if ! grep -q "house player $house is in the lobby" "$dir/$tag.facade.log"; then
    echo "the façade started without $house in its lobby; see $dir/$tag.facade.log"
    stop_facade; return 1
  fi
  local t0=$SECONDS per=$(( (games + par - 1) / par )) pids=() k
  for k in $(seq 1 "$par"); do
    python -m metamon.rl.evaluate --agent "$AGENT" --eval_type challenge --role challenger \
        --username "${AGENT}MM${k}" --opponent_username "$house" --gens "$gen" --formats ou \
        --total_battles "$per" --team_set competitive_rc > "$dir/$tag.metamon$k.log" 2>&1 &
    pids+=($!)
  done
  for k in "${!pids[@]}"; do
    wait "${pids[$k]}" || echo "Metamon client $((k + 1)) exited with an error"
  done
  local secs=$((SECONDS - t0))
  stop_facade
  local n=0
  [ -f "$dir/$tag.jsonl" ] && n=$(wc -l < "$dir/$tag.jsonl")
  echo "== $tag: $n games in ${secs} s, $par client(s)"
  if [ "$n" -eq 0 ]; then
    echo "no game was played. End of each Metamon log:"
    for k in $(seq 1 "$par"); do echo "--- client $k"; tail -15 "$dir/$tag.metamon$k.log"; done
    echo "--- façade log"; grep -vE "connection (open|closed)" "$dir/$tag.facade.log" | tail -10
    return 1
  fi
  echo "   $(( secs / n )) s per game"
  python -m bridge.eval_metamon "$dir/$tag.jsonl" --house "$house"
  echo "façade errors: $(grep -cE 'ERROR|Traceback' "$dir/$tag.facade.log")," \
       "Metamon parser errors: $(cat "$dir/$tag".metamon*.log | grep -c 'Unhandled exception')"
}

_complete () {   # _complete FILE N: FILE exists and holds at least N results
  [ -f "$1" ] && [ "$(wc -l < "$1")" -ge "$2" ]
}

rules_resume () {   # rules_sweep, skipping matchups that already finished (e.g. after a restart)
  local i=0 k n=$((2 * RULES_PAIRS))
  for k in ${KS:-0 1 2 4 all}; do
    i=$((i + 1))
    _complete "$RULES_DIR/${AGENT,,}_vs_rarecandy_k$k.jsonl" "$n" || rules_facade rarecandy "$k" "$i"
    _complete "$RULES_DIR/${AGENT,,}_vs_greedy_k$k.jsonl" "$n" || rules_facade greedy "$k" $((i + 20))
    _complete "$RULES_DIR/rarecandy_vs_greedy_k$k.jsonl" "$n" || rules_local "$k"
  done
  python -m bridge.sweep_report "$RULES_DIR"/*.jsonl
}

metamon_run () {   # metamon_run MODE GEN GAMES RUN_ID
  local mode="$1" gen="$2" games="$3" run="$4"
  _house_match "$RUNS" "${AGENT,,}_${mode}_gen${gen}_r${run}" "$gen" "$games" "$HOUSE" \
      --house-spec "$HOUSE_SPEC" --teams "$mode" --team-set "$MIRROR_SET" \
      --seed $((7710000 + 1000 * run)) --house-seed $((7750000 + 1000 * run))
}

metamon_smoke () { metamon_run mirror 3 20 0; }

rules_facade () {   # rules_facade MATCH K I    MATCH: rarecandy | greedy; I: seed index (1-49)
  local match="$1" k="$2" i="$3" house spec
  case "$match" in
    rarecandy) house="$HOUSE"; spec="$HOUSE_SPEC" ;;
    greedy)    house="Greedy"; spec="greedy" ;;
    *) echo "rules_facade: MATCH must be rarecandy or greedy"; return 1 ;;
  esac
  _house_match "$RULES_DIR" "${AGENT,,}_vs_${match}_k${k}" 3 $((2 * RULES_PAIRS)) "$house" \
      --backend random-rules --flips "$k" --rules-seed "$RULES_SEED" --house-spec "$spec" \
      --seed $((7800000 + 1000 * i)) --house-seed $((7850000 + 1000 * i))
}

rules_local () {   # rules_local K: RareCandy vs Greedy on the same pairs, straight in the engine
  local k="$1" tag="rarecandy_vs_greedy_k$1" t0=$SECONDS
  mkdir -p "$RULES_DIR"
  if ! python -m bridge.rule_sweep local --flips "$k" --pairs "$RULES_PAIRS" --seed "$RULES_SEED" \
      --a greedy --b "$HOUSE_SPEC" --names "Greedy,$HOUSE" --workers "$WORKERS" \
      --out "$RULES_DIR/$tag.jsonl" > "$RULES_DIR/$tag.log" 2>&1; then
    echo "local run $tag failed:"; tail -5 "$RULES_DIR/$tag.log"; return 1
  fi
  echo "== $tag: $(wc -l < "$RULES_DIR/$tag.jsonl") games in $((SECONDS - t0)) s (engine only)"
  python -m bridge.eval_metamon "$RULES_DIR/$tag.jsonl" --house "$HOUSE"
}

rules_sweep () {   # for every k in $KS: Kakuna vs RareCandy, Kakuna vs Greedy (façade), RareCandy vs Greedy
  local i=0 k
  for k in ${KS:-0 1 2 4 all}; do
    i=$((i + 1))
    rules_facade rarecandy "$k" "$i"
    rules_facade greedy "$k" $((i + 20))
    rules_local "$k"
  done
  python -m bridge.sweep_report "$RULES_DIR"/*.jsonl
}

rules_smoke () { ( RULES_DIR="$HOME/rules_smoke"; RULES_PAIRS=3; KS="2"; rules_sweep ); }

# ---------------------------------------------------------------- opponent-model experiment
VARIANT_DIR="${VARIANT_DIR:-$HOME/variants}"
VARIANT_PAIRS="${VARIANT_PAIRS:-100}"
VARIANTS=(   # r16 (rollouts=16) and d3 (depth 3) were dropped for speed; add them back to test again
  "c10   search:sharp@candidates=10:checkpoints/vq100k.pt"
  "e25   search:sharp@opp_eps=0.25:checkpoints/vq100k.pt"
  "e50   search:sharp@opp_eps=0.5:checkpoints/vq100k.pt"
  "e25t3 search:sharp@opp_eps=0.25,opp_top=3:checkpoints/vq100k.pt"
  "e50t3 search:sharp@opp_eps=0.5,opp_top=3:checkpoints/vq100k.pt"
)
_sweep_index () {   # the seed index rules_sweep gave Kakuna vs RareCandy at k: variants replay the same games
  case "$1" in 0) echo 1 ;; 1) echo 2 ;; 2) echo 3 ;; 4) echo 4 ;; all) echo 5 ;; *) echo 9 ;; esac
}

variant_run () {   # variant_run NAME SPEC K: Kakuna vs RareCandy-with-SPEC on the sweep's first $VARIANT_PAIRS pairs
  local name="$1" spec="$2" k="$3" i
  local PAR="${VPAR:-3}"   # Metamon clients (and façade house workers) per variant run
  i=$(_sweep_index "$k")
  _house_match "$VARIANT_DIR" "${AGENT,,}_vs_${name}_k${k}" 3 $((2 * VARIANT_PAIRS)) "$HOUSE" \
      --backend random-rules --flips "$k" --rules-seed "$RULES_SEED" --house-spec "$spec" \
      --seed $((7800000 + 1000 * i)) --house-seed $((7850000 + 1000 * i))
}

variants_resume () {   # every variant in $VARIANTS at k = ${VK:-0}, skipping finished ones; then the report
  local v name spec k="${VK:-0}"
  for v in "${VARIANTS[@]}"; do
    read -r name spec <<< "$v"
    _complete "$VARIANT_DIR/${AGENT,,}_vs_${name}_k${k}.jsonl" $((2 * VARIANT_PAIRS)) || variant_run "$name" "$spec" "$k"
  done
  python -m bridge.variant_report --baseline "$RULES_DIR/${AGENT,,}_vs_rarecandy_k0.jsonl" \
      "$RULES_DIR/${AGENT,,}_vs_rarecandy_kall.jsonl" --variants "$VARIANT_DIR"/*.jsonl
}

variants_local () {   # every variant vs Greedy, straight in the engine, on the sweep's first pairs at k = ${VK:-0}
  local v name spec k="${VK:-0}" dir="$VARIANT_DIR/local"
  mkdir -p "$dir"
  for v in "${VARIANTS[@]}"; do
    read -r name spec <<< "$v"
    _complete "$dir/${name}_vs_greedy_k${k}.jsonl" $((2 * VARIANT_PAIRS)) && continue
    python -m bridge.rule_sweep local --flips "$k" --pairs "$VARIANT_PAIRS" --seed "$RULES_SEED" \
        --a greedy --b "$spec" --names "Greedy,$HOUSE" --workers "$WORKERS" \
        --out "$dir/${name}_vs_greedy_k${k}.jsonl" > "$dir/${name}_vs_greedy_k${k}.log" 2>&1 \
      || { echo "local run $name failed:"; tail -5 "$dir/${name}_vs_greedy_k${k}.log"; }
  done
  python -m bridge.variant_report --baseline "$RULES_DIR/rarecandy_vs_greedy_k0.jsonl" \
      "$RULES_DIR/rarecandy_vs_greedy_kall.jsonl" --variants "$dir"/*.jsonl
}