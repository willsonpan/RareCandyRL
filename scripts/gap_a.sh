#!/usr/bin/env bash
# Phase A of the Kakuna-gap plan, on engine proxies (fast; Kakuna itself is Phase B).
#   bash scripts/gap_a.sh base    # current bot (sharp + V100k) vs Greedy, MaxDamage, Eps25
#   bash scripts/gap_a.sh A1      # candidates = every legal action (vs the base's top 6), vs the 3 opponents + direct
#   bash scripts/gap_a.sh A2      # opponent model in the rollouts (opp_eps=0.25), vs the 3 opponents
#   bash scripts/gap_a.sh A3      # leaf: HP rule instead of V100k, vs the 3 opponents + direct
# Results: $OUT/<cell>.json and $OUT/<cell>.txt. PAIRS / W override the sample size and worker count.
# Run from WSL with CRLF stripped:  tr -d '\r' < scripts/gap_a.sh | bash -s -- base
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
OUT=${OUT:-/home/huyic/probe/gap}
PAIRS=${PAIRS:-60}
W=${W:-12}
SEED=7691000
BASE="search:sharp:checkpoints/vq100k.pt"
OPPS="greedy maxdamage eps25"
mkdir -p "$OUT"

cell() {  # cell <name> <botA> <botB>
  echo "== $1: $2 vs $3"
  python -m battle_bot.h2h --a "$2" --b "$3" --pairs "$PAIRS" --workers "$W" --seed "$SEED" \
    --json "$OUT/$1.json" 2>&1 | tail -n 2 | tee "$OUT/$1.txt"
}

case "${1:-}" in
  base)
    for o in $OPPS; do cell "base_vs_$o" "$BASE" "$o"; done ;;
  A1)
    for o in $OPPS; do cell "A1_cand0_vs_$o" "search:sharp@candidates=0:checkpoints/vq100k.pt" "$o"; done
    cell "A1_cand0_vs_base" "search:sharp@candidates=0:checkpoints/vq100k.pt" "$BASE" ;;
  A2)
    for o in $OPPS; do cell "A2_optuned_vs_$o" "search:sharp@opp_eps=0.25:checkpoints/vq100k.pt" "$o"; done ;;
  A3)
    for o in $OPPS; do cell "A3_hp_vs_$o" "search:sharp" "$o"; done
    cell "A3_hp_vs_base" "search:sharp" "$BASE" ;;
  *)
    echo "usage: gap_a.sh base|A1|A2|A3"; exit 2 ;;
esac
