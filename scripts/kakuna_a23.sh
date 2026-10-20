#!/usr/bin/env bash
# Phase A against Kakuna (Showdown façade + Metamon client), on the k = 0 seed block of the existing baseline.
#   tr -d '\r' < scripts/kakuna_a23.sh | bash -s            (from WSL; needs port 8000 free)
# A2: opp_eps=0.25 variant (the earlier run was cut at 54 of 100 pairs, so it is re-run whole).
# A3: HP rule instead of V100k as the leaf (search:sharp).
# Results: $VARIANT_DIR/kakuna_vs_<name>_k0.jsonl; the report compares each with the baseline on the same pairs.
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
source <(tr -d '\r' < bridge/runner.sh)
VARIANT_DIR=$HOME/variants
VARIANT_PAIRS=100
VPAR=3
RULES_DIR=$HOME/rules

variant_run e25 "search:sharp@opp_eps=0.25:checkpoints/vq100k.pt" 0
variant_run hp "search:sharp" 0

python -m bridge.variant_report --baseline "$RULES_DIR/kakuna_vs_rarecandy_k0.jsonl" \
    --variants "$VARIANT_DIR/kakuna_vs_e25_k0.jsonl" "$VARIANT_DIR/kakuna_vs_hp_k0.jsonl"
echo "A2/A3 Kakuna runs finished"
