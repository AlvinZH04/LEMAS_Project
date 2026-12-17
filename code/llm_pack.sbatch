#!/bin/bash
# Runs several llm.py jobs concurrently on ONE GPU (Qwen3-0.6B LoRA runs are small).
# Each line of $SPEC_FILE (env var) is the argument string for one $SCRIPT call (default code/llm.py); a line WAIT waits
# for all runs launched so far; a line `WAITFILE <path>` waits (up to 2 h) until <path> exists.
#SBATCH --job-name=lemas-llm
#SBATCH --nodes=1
#SBATCH --comment=accept_cost
#SBATCH --output=/weka/projects/dkhasha1/bzhang90/lemas_project/logs/slurm/%x.%j.out

set -uo pipefail
for v in $(env | grep -E '^(CLAUDE|VSCODE_)' | cut -d= -f1); do unset "$v"; done
PROJECT=/weka/projects/dkhasha1/bzhang90/lemas_project
ENVD=/weka/projects/dkhasha1/bzhang90/envs/composablecl
fail=0
[[ -d "$PROJECT/code" ]] || { echo "FATAL: $PROJECT not visible on $(hostname)" >&2; fail=1; }
[[ -x "$ENVD/bin/python" ]] || { echo "FATAL: $ENVD/bin/python missing on $(hostname)" >&2; fail=1; }
[[ -f "${SPEC_FILE:-/nonexistent}" ]] || { echo "FATAL: SPEC_FILE=${SPEC_FILE:-unset} missing" >&2; fail=1; }
(( fail )) && exit 3
ulimit -u 65536 2>/dev/null || true
source "$PROJECT/code/env_gpu.sh"
export TMPDIR=/tmp/$USER.$SLURM_JOB_ID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
echo "host=$(hostname) job=$SLURM_JOB_ID spec=$SPEC_FILE start=$(date '+%F %T')"
# fail fast on a GPU that CUDA cannot open (gh119, 12-16), before any WAITFILE sleep hides it
$PY -c "import torch; torch.ones(1, device='cuda')" || { echo "FATAL: CUDA unusable on $(hostname)" >&2; exit 5; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
i=0
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  if [[ "$line" == "WAIT" ]]; then echo "[$(date '+%T')] waiting for earlier runs"; wait; continue; fi
  if [[ "$line" == WAITFILE* ]]; then
    f=${line#WAITFILE }; echo "[$(date '+%T')] waiting for file $f"
    for k in $(seq 1 ${WAIT_TRIES:-480}); do [[ -e "$f" ]] && break; sleep 15; done
    [[ -e "$f" ]] || { echo "FATAL: $f never appeared"; exit 4; }
    continue
  fi
  tag=$(echo "$line" | sed -n 's/.*--out \([^ ]*\).*/\1/p' | tr '/' '_')
  echo "[$(date '+%T')] launch: $line"
  $PY ${SCRIPT:-code/llm.py} $line < /dev/null > "$PROJECT/logs/runs/${tag}.log" 2>&1 &
  i=$((i+1))
done < "$SPEC_FILE"
wait
echo "all done $(date '+%F %T')"
