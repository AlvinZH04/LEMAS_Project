#!/bin/bash
# Aggregate LLM results: copy shared bases for seed pairing, then evaluate, summarize, plot.
# Usage: code/llm_eval_all.sh [runs/llm_v2]   (lineage names: <prefix>raw, <prefix>gs, <prefix>gsppo)
set -u
cd /weka/projects/dkhasha1/bzhang90/lemas_project
R=${1:-runs/llm_v2}
if [[ $R == runs/llm_v1 ]]; then RAW=q06raw_exact GS=q06gs_exact PPO=q06gs_ppo; else RAW=q06raw GS=q06gs PPO=q06gsppo; fi
# raw lineage: one untrained base, shared by every seed
if [[ -f $R/$RAW/base/s0.npz ]]; then
  for s in 1 2 10; do cp -n $R/$RAW/base/s0.npz $R/$RAW/base/s$s.npz; done
fi
# PPO lineage fine-tunes from the exact-trained GS bases
mkdir -p $R/$PPO/base
for s in 0 1; do [[ -f $R/$GS/base/s$s.npz ]] && cp -n $R/$GS/base/s$s.npz $R/$PPO/base/s$s.npz; done
python3 code/evaluate.py --root $R --out $R/_eval --eval_seeds 0-2 --partner_seeds 10 --pool_lineage $PPO:$GS
/weka/projects/dkhasha1/bzhang90/envs/hf-review-cpu/bin/python code/analysis.py --eval $R/_eval > /dev/null
v=$(basename $R | sed 's/llm_//')
for li in $RAW $GS $PPO; do
  .venv-analysis/bin/python code/plots.py --eval $R/_eval --lineage $li --out figs/llm_${v}_$li --title "Qwen3-0.6B ($v, $li)"
done
echo "summary: $R/_eval/summary.md"
