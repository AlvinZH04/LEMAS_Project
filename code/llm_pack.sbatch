#!/bin/bash
# Runs several jobs concurrently on ONE GPU (the Qwen3 LoRA runs are small).
# Each line of $SPEC_FILE (env var) is the argument string for one $SCRIPT call (default code/llm.py); a line WAIT waits
# for all runs launched so far; a line `WAITFILE <path>` waits (up to 2 h) until <path> exists.
# Submit from the repository root with code/submit_pack.sh; logs go to logs/slurm/ and logs/runs/.
#SBATCH --job-name=lemas-llm
#SBATCH --nodes=1
#SBATCH --output=logs/slurm/%x.%j.out

set -uo pipefail
PROJECT=${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}
[[ -d "$PROJECT/code" ]] || { echo "FATAL: $PROJECT is not the repository root" >&2; exit 3; }
[[ -f "${SPEC_FILE:-/nonexistent}" ]] || { echo "FATAL: SPEC_FILE=${SPEC_FILE:-unset} missing" >&2; exit 3; }
source "$PROJECT/code/env_gpu.sh"
mkdir -p "$PROJECT/logs/runs"
export TMPDIR=/tmp/$USER.$SLURM_JOB_ID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
echo "host=$(hostname) job=$SLURM_JOB_ID spec=$SPEC_FILE start=$(date '+%F %T')"
# fail fast on a GPU that CUDA cannot open, before any WAITFILE sleep hides it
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
