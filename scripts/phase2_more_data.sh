#!/usr/bin/env bash
# Phase 2, more data (student retrain before the C1 test): Kakuna's move probabilities vs Greedy (400 games) and vs
# RareCandy (200 games) on new seed blocks, each gated by phase2_check.py; then the 5-seed learnability sweep over all
# six runs. Results: $P/greedy3, $P/rc3 (client.jsonl, facade.jsonl, games.jsonl) and $P/learn_v4_seed{0..4}.
#   tr -d '\r' < scripts/phase2_more_data.sh | bash -s
# Port 8000 is used by the façade: nothing else may hold it. Seeds: greedy2 7910000/7960000, rc2 7920000/7970000
# (existing); greedy3 7930000/7980000, rc3 7940000/7990000 (new).
set -u
export PATH=/home/huyic/miniconda3/envs/metamon/bin:/usr/local/bin:/usr/bin:/bin
export METAMON_CACHE_DIR=$HOME/metamon_cache
cd "/mnt/c/Users/huyic/Desktop/Python Documents/GT research/RareCandyRL" || exit 1
P=$HOME/probe/phase2
mkdir -p "$P"

collect () {   # collect NAME HOUSE SPEC GAMES SEED HOUSE_SEED
  local name="$1" house="$2" spec="$3" games="$4" seed="$5" hseed="$6"
  local dir="$P/$name"
  mkdir -p "$dir"
  pkill -f bridge.server; sleep 2
  setsid -f bash -c "python -m bridge.server --backend engine --results $dir/games.jsonl --decision-log $dir/facade.jsonl --decision-user KakunaProbe --formats gen3ou --house $house --house-workers 1 --backend random-rules --flips 0 --rules-seed 7770000 --house-spec '$spec' --seed $seed --house-seed $hseed" > "$dir/facade.log" 2>&1 < /dev/null
  sleep 30
  if ! ss -ltn | grep -q ':8000 '; then echo "$name: façade did not start"; tail -5 "$dir/facade.log"; return 1; fi
  python scripts/probe_kakuna_probs.py "$dir/client.jsonl" --agent Kakuna --eval_type challenge --role challenger \
      --username KakunaProbe --opponent_username "$house" --gens 3 --formats ou --total_battles "$games" \
      --team_set competitive_rc > "$dir/probe.log" 2>&1
  echo "== $name: probe exit $?"
  python scripts/phase2_check.py --client "$dir/client.jsonl" --facade "$dir/facade.jsonl" 2>&1 | tail -n 12
  pkill -f bridge.server; sleep 2
}

collect greedy3 Greedy greedy 400 7930000 7980000
collect rc3 RareCandy search:sharp:checkpoints/vq100k.pt 200 7940000 7990000

for s in 0 1 2 3 4; do
  python scripts/phase2_learn.py --seed "$s" \
    --run greedy=$P/greedy/client.jsonl:$P/greedy/facade.jsonl \
    --run rc=$P/rc/client.jsonl:$P/rc/facade.jsonl \
    --run greedy2=$P/greedy2/client.jsonl:$P/greedy2/facade.jsonl \
    --run rc2=$P/rc2/client.jsonl:$P/rc2/facade.jsonl \
    --run greedy3=$P/greedy3/client.jsonl:$P/greedy3/facade.jsonl \
    --run rc3=$P/rc3/client.jsonl:$P/rc3/facade.jsonl \
    --out "$P/learn_v4_seed$s" 2>&1 | grep -E 'rows|early|^student |gain|KL change|GATE'
done
echo "phase2 more-data run finished"
