#!/bin/bash
# Run a command as an overlap step inside the A100 VS Code job (owner OK 12-16), with this shell's
# SLURM_* variables removed so the step does not inherit another job's CPU/memory requests.
# Usage: a100_srun.sh <gpu_index> <command...>   (never kill the resulting srun; stop work via its own exit)
JOB=${A100_JOB:-2744829}
GPU=$1; shift
UNSET=$(env | grep -E '^(SLURM_|SLURMD_|SBATCH_|SRUN_)' | cut -d= -f1 | sed 's/^/-u /' | tr '\n' ' ')
exec env $UNSET srun --jobid=$JOB --overlap -N1 -n1 -c ${CPUS:-12} --mem=${MEM:-48G} --immediate=60 \
  bash -c "export CUDA_VISIBLE_DEVICES=$GPU; $*"
