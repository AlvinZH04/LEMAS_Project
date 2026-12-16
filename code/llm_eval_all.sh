#!/bin/bash
# Aggregate LLM results: copy shared bases for seed pairing, then evaluate, summarize, plot.
set -u
cd /weka/projects/dkhasha1/bzhang90/lemas_project
R=runs/llm_v1
# raw lineage: one untrained base, shared by every seed
if [[ -f $R/q06raw_exact/base/s0.npz ]]; then
  for s in 1 2 10; do cp -n $R/q06raw_exact/base/s0.npz $R/q06raw_exact/base/s$s.npz; done
fi
# PPO lineage fine-tunes from the exact-trained GS bases
mkdir -p $R/q06gs_ppo/base
for s in 0 1; do [[ -f $R/q06gs_exact/base/s$s.npz ]] && cp -n $R/q06gs_exact/base/s$s.npz $R/q06gs_ppo/base/s$s.npz; done
python3 code/evaluate.py --root $R --out $R/_eval --eval_seeds 0-2 --partner_seeds 10 \
   --pool_lineage q06gs_ppo:q06gs_exact
/weka/projects/dkhasha1/bzhang90/envs/hf-review-cpu/bin/python code/analysis.py --eval $R/_eval > /dev/null
for li in q06raw_exact q06gs_exact q06gs_ppo; do
  .venv-analysis/bin/python code/plots.py --eval $R/_eval --lineage $li --out figs/llm_$li --title "Qwen3-0.6B ($li)"
done
echo "summary: $R/_eval/summary.md"
