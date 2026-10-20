#!/usr/bin/env bash
# Phase C1 against Kakuna: the modelled opponent in the search samples from the retrained student
# (learn_v4_seed4: chosen by lowest validation loss, 1500 games; own_history 0) instead of Greedy.
# The same 200 k0 pairs as the 23.8% baseline (kakuna_vs_rarecandy_k0.jsonl). Needs port 8000 free.
#   tr -d '\r' < scripts/kakuna_c1.sh | bash -s
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
source <(tr -d '\r' < bridge/runner.sh)
VARIANT_DIR=$HOME/variants
VARIANT_PAIRS=200
VPAR=3
RULES_DIR=$HOME/rules
STUDENT=/home/huyic/probe/phase2/learn_v4_seed4/student_v1.pt

variant_run c1_v4s4 "search:sharp@opp_model=$STUDENT:checkpoints/vq100k.pt" 0

python -m bridge.variant_report --baseline "$RULES_DIR/kakuna_vs_rarecandy_k0.jsonl" \
    --variants "$VARIANT_DIR/kakuna_vs_c1_v4s4_k0.jsonl"
echo "C1 Kakuna run finished"
