#!/bin/bash
# Submit one llm_pack.sbatch job (1 GPU, several runs) for a spec file. Run from the repository root.
# Usage: code/submit_pack.sh <spec> [extra sbatch args, e.g. --account=... --partition=...]
# Math hint game specs: SCRIPT=code/hint_game.py code/submit_pack.sh specs/hint_v3kl_comp_s0.txt
set -e
SPEC=$(readlink -f "$1"); shift
mkdir -p logs/slurm logs/runs
SPEC_FILE="$SPEC" sbatch --parsable --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=${TIME:-5:00:00} \
  --job-name=lemas-$(basename "$SPEC" .txt) "$@" code/llm_pack.sbatch
