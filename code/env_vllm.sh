E=/weka/projects/dkhasha1/bzhang90/envs/vllm_arc3
[ -f $E/lib/libstdc++.so.6 ] && export LD_PRELOAD=$E/lib/libstdc++.so.6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_CACHE_ROOT=/weka/projects/dkhasha1/bzhang90/lemas_project/logs/vllm_cache
export GLOO_SOCKET_IFNAME=lo VLLM_HOST_IP=127.0.0.1
cd /weka/projects/dkhasha1/bzhang90/lemas_project
