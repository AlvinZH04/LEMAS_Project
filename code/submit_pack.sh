#!/bin/bash
# Submit one llm_pack.sbatch job (1 GPU, several runs) for a spec file. Usage: submit_pack.sh <spec> [extra sbatch args]
SPEC=$(readlink -f "$1"); shift
EXCL=gh115,gh119,gh202,gh203,gh204,gh205,ga130,ga135,ga136,ga138,ga140,ga142,gl105,gl106,gl107,gl109
ulimit -u 65536 2>/dev/null || true
UNSET=$(env | grep -E '^(SLURM_|SBATCH_|SRUN_|CLAUDE|VSCODE_)' | cut -d= -f1 | sed 's/^/-u /' | tr '\n' ' ')
env $UNSET SPEC_FILE="$SPEC" sbatch --parsable -A ${ACCT:-dkhasha1_a100} --partition=${PARTS:-a100,h100,h200,l40s} \
  --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=${TIME:-5:00:00} --time-min=${TIME_MIN:-2:30:00} \
  --exclude=$EXCL --job-name=lemas-$(basename "$SPEC" .txt) "$@" /weka/projects/dkhasha1/bzhang90/lemas_project/code/llm_pack.sbatch 2>&1 | grep -v -E 'BILLING|rates.lua'
