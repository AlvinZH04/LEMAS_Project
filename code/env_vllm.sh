# Environment for code/hint_workings.py. PY: a Python with vLLM installed (default: python3 on PATH).
export PY=${PY:-python3}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export GLOO_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
