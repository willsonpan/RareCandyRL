#!/usr/bin/env bash
# C1 confirmation on a fresh seed block: the C1 bot (student opponent model, learn_v4_seed4) vs Kakuna, 200 pairs at
# k = 0 on seeds 7811000 / 7861000, which no earlier run used. The baseline (23.8 on 200 pairs) is on other seeds, so
# the comparison is unpaired. Needs port 8000 free.
#   tr -d '\r' < scripts/kakuna_c1_fresh.sh | bash -s
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
source <(tr -d '\r' < bridge/runner.sh)
VARIANT_DIR=$HOME/variants
VPAR=3
STUDENT=/home/huyic/probe/phase2/learn_v4_seed4/student_v1.pt
SPEC="search:sharp@opp_model=$STUDENT:checkpoints/vq100k.pt"

_house_match "$VARIANT_DIR" "kakuna_vs_c1_fresh_k0" 3 400 "$HOUSE" \
    --backend random-rules --flips 0 --rules-seed "$RULES_SEED" --house-spec "$SPEC" \
    --seed 7811000 --house-seed 7861000
echo "C1 fresh-block run finished"
