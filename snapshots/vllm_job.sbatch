#!/bin/bash
# One vLLM job (1 GPU): runs code/hint_workings.py with the given arguments.
#SBATCH --job-name=lemas-vllm
#SBATCH --nodes=1
#SBATCH --comment=accept_cost
#SBATCH --output=/weka/projects/dkhasha1/bzhang90/lemas_project/logs/slurm/%x.%j.out
set -uo pipefail
for v in $(env | grep -E '^(CLAUDE|VSCODE_)' | cut -d= -f1); do unset "$v"; done
PROJECT=/weka/projects/dkhasha1/bzhang90/lemas_project
PY=/weka/projects/dkhasha1/bzhang90/envs/vllm_arc3/bin/python
[[ -d "$PROJECT/code" && -x "$PY" ]] || { echo "FATAL: project or vLLM env missing on $(hostname)" >&2; exit 3; }
ulimit -u 65536 2>/dev/null || true
source "$PROJECT/code/env_vllm.sh"
export TMPDIR=/tmp/$USER.$SLURM_JOB_ID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date '+%F %T') args=$*"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
$PY code/hint_workings.py "$@"
echo "end=$(date '+%F %T') rc=$?"
