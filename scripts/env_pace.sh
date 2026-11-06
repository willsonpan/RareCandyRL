# PACE (Linux) environment for RareCandyRL. Run from the repo root, then:  source scripts/env_pace.sh
# Needs: the conda env in $RC_ENV (Python 3.10, built as in the setup notes; Node 22 is inside it for Showdown).
# The env, its conda installation (pace/conda) and the caches (pace/cache) live under pace/; scratch keeps links to envs and conda.
# Home has a 20 GB quota on PACE, so the env, caches, results and the repo itself live on scratch.
SCRATCH=${SCRATCH:-/storage/scratch1/6/yhu684}
export RC_ROOT="$PWD"
export RC_ENV="${RC_ENV:-$RC_ROOT/pace/envs/rarecandy}"   # moved into pace/ (gitignored); $SCRATCH/envs links here
export RC_PY="$RC_ENV/bin/python"
export PATH="$RC_ENV/bin:$PATH"
export METAMON_CACHE_DIR="$RC_ROOT/metamon_cache"
# flash-attn 2 is not built here; the repo's pure-PyTorch stand-in is used (same numbers as the Mac and WSL runs)
export PYTHONPATH="$RC_ROOT/bridge/flash_attn_shim"
# metamon/amago torch.compile is not used; run eagerly
export TORCHDYNAMO_DISABLE=1
export PYTHONNOUSERSITE=1
# results and logs (scripts default to $HOME, which is too small on PACE)
export BENCH="$RC_ROOT/runs/bench"
export PROBE="$RC_ROOT/data/probe"
export FID="$RC_ROOT/pace/fidelity"        # kept in the repo folder (pace/ is gitignored), not loose in scratch
export TMPDIR="$RC_ROOT/pace/tmp"              # under pace/: sourcing this file creates it, so it must not be at scratch root
export XDG_CACHE_HOME="$RC_ROOT/pace/cache"
export PIP_CACHE_DIR="$RC_ROOT/pace/cache/pip"
export HF_HOME="$RC_ROOT/pace/cache/huggingface"
export WANDB_DIR="$RC_ROOT/pace/wandb"            # under pace/ for the same reason
mkdir -p "$BENCH" "$FID" "$TMPDIR" "$XDG_CACHE_HOME" "$WANDB_DIR"
