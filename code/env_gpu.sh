# Environment for the GPU runs (sourced by code/llm_pack.sbatch).
# PY: a Python with torch 2.11, transformers 5.6 and peft 0.19 (default: python3 on PATH).
export PY=${PY:-python3}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "${BASH_SOURCE[0]}")/.."
