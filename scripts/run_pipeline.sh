#!/usr/bin/env bash
# One command for the whole pipeline on Linux / macOS / over ssh.
#   scripts/run_pipeline.sh --profile quick
#   DETACH=1 scripts/run_pipeline.sh --profile full --name main        # keeps running after you log out
#   ssh me@box 'cd RareCandyRL && DETACH=1 scripts/run_pipeline.sh --profile full'
# Stop it any time and run the same command again: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 KMP_DUPLICATE_LIB_OK=TRUE
NAME=main
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[$i]}" == "--name" ]]; then NAME="${args[$((i + 1))]}"; fi
done
mkdir -p "runs/$NAME"
if [[ "${DETACH:-0}" == "1" ]]; then
  nohup python -u -m battle_bot.pipeline "$@" >> "runs/$NAME/console.log" 2>&1 &
  echo "started (pid $!)"
  echo "follow it: tail -f runs/$NAME/console.log"
else
  python -u -m battle_bot.pipeline "$@" 2>&1 | tee -a "runs/$NAME/console.log"
fi
