#!/usr/bin/env bash
# Run the Showdown parity tooling inside Docker. Nothing executes on the host except docker itself:
# the repository is mounted read-only at /work, results go to runs/parity/ (mounted at /out).
#
#   scripts/parity_docker.sh build                 # image: Node 22, Python venv + pytest, pinned Showdown
#   scripts/parity_docker.sh test [pytest args]    # engine + Showdown parity pytest subset
#   scripts/parity_docker.sh diff [run.py args]    # differential harness, e.g. --count 1000 --out /out/gen3.jsonl
#   scripts/parity_docker.sh run <cmd...>          # any command in the container
#   scripts/parity_docker.sh shell
#
# SHOWDOWN_COMMIT=<sha> selects another Showdown build (its own image tag); PARITY_IMAGE overrides the tag.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIN="$(sed -n 's/^COMMIT="\${SHOWDOWN_COMMIT:-\([0-9a-f]*\)}"$/\1/p' "$ROOT/tests/showdown_differential/setup.sh")"
COMMIT="${SHOWDOWN_COMMIT:-$PIN}"            # the pinned commit lives in setup.sh
TAG="${COMMIT:0:12}"
IMAGE="${PARITY_IMAGE:-rarecandy-parity:${TAG:0:12}}"
OUT="$ROOT/runs/parity"

PARITY_TESTS=(
  tests/test_showdown_parity.py
  tests/test_showdown_parity_regressions.py
  tests/test_showdown_parity_gen12.py
  tests/test_mechanics.py
  tests/test_gen12.py
  tests/test_turn_order.py
  tests/test_hidden_power_happiness.py
  tests/test_battle_golden.py
  tests/test_fuzz.py
  tests/test_showdown_traces.py
  tests/test_showdown_live.py
)

in_container() {
  mkdir -p "$OUT"
  local tty=()
  [ -t 0 ] && [ -t 1 ] && tty=(-t)
  # PYTHONHASHSEED: the heuristic policies iterate over sets of strings, so a fixed hash seed makes every run (and
  # every --replay of one of its cases) choose the same actions
  docker run --rm -i "${tty[@]}" \
    --user "$(id -u):$(id -g)" \
    -e PYTHONHASHSEED=0 \
    -v "$ROOT":/work:ro \
    -v "$OUT":/out \
    "$IMAGE" "$@"
}

cmd="${1:-}"
[ $# -gt 0 ] && shift
case "$cmd" in
  build)
    docker build --build-arg SHOWDOWN_COMMIT="$COMMIT" \
      -t "$IMAGE" "$ROOT/tests/showdown_differential" ;;
  test)
    if [ $# -eq 0 ]; then set -- "${PARITY_TESTS[@]}"; fi
    in_container python -m pytest -p no:cacheprovider "$@" ;;
  diff)
    in_container python tests/showdown_differential/run.py "$@" ;;
  run)
    in_container "$@" ;;
  shell)
    in_container bash ;;
  *)
    sed -n '2,12p' "$0"; exit 2 ;;
esac
