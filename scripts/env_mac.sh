# Mac environment for RareCandyRL. Run from the repo root, then:  source scripts/env_mac.sh
# Needs: conda env "rarecandy" (Python 3.10), Homebrew git, Node >= 22.
export PATH="/opt/homebrew/bin:$PATH"
export RC_ROOT="$PWD"
# results and probe data live in the repo (runs/ and data/ are gitignored)
export BENCH="$RC_ROOT/runs/bench"
export PROBE="$RC_ROOT/data/probe"
export METAMON_CACHE_DIR="$RC_ROOT/metamon_cache"
# flash-attn 2 does not build on macOS; the repo's pure-PyTorch stand-in is used instead
export PYTHONPATH="$RC_ROOT/bridge/flash_attn_shim"
# metamon/amago torch.compile fails on MPS with this torch build; run eagerly
export TORCHDYNAMO_DISABLE=1
export RC_PY=/opt/homebrew/Caskroom/miniforge/base/envs/rarecandy/bin/python
