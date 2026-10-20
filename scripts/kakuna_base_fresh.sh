#!/usr/bin/env bash
# Paired baseline for the C1 fresh-block confirmation: the current bot (sharp + V100k, no opponent model) vs Kakuna,
# 200 pairs at k = 0 on seeds 7811000 / 7861000 (the same block as kakuna_c1_fresh.sh). Needs port 8000 free.
#   tr -d '\r' < scripts/kakuna_base_fresh.sh | bash -s
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
source <(tr -d '\r' < bridge/runner.sh)
VARIANT_DIR=$HOME/variants
VPAR=3
SPEC="search:sharp:checkpoints/vq100k.pt"

_house_match "$VARIANT_DIR" "kakuna_vs_base_fresh_k0" 3 400 "$HOUSE" \
    --backend random-rules --flips 0 --rules-seed "$RULES_SEED" --house-spec "$SPEC" \
    --seed 7811000 --house-seed 7861000
echo "baseline fresh-block run finished"
