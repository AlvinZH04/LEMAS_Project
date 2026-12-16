export PY=/weka/projects/dkhasha1/bzhang90/envs/composablecl/bin/python
[ -f /weka/projects/dkhasha1/bzhang90/envs/composablecl/lib/libstdc++.so.6 ] && export LD_PRELOAD=/weka/projects/dkhasha1/bzhang90/envs/composablecl/lib/libstdc++.so.6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export HF_HOME=/weka/projects/dkhasha1/bzhang90/hf_cache
cd /weka/projects/dkhasha1/bzhang90/lemas_project
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
