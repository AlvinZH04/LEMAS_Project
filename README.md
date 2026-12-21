# From Competition to Coordination

Course project (LEMAS), Alvin Zhang and Sizhe Li. This repo holds the code, the stored results and the slides of the talk. The report itself was written separately.

**Question.** When a model is trained by competitive self-play and later has to cooperate, does what it learned help or hurt? Prior work (SPIRAL, MARSHAL, Liao et al.) reports that competitive self-play transfers well in aggregate. We test it under a controlled incentive shift: the same games, the same interface, and the same evaluation partners, with only the incentive changing.

**Answer.** From a model that already plays well, competitive training *costs* coordination. It does so by replacing the cooperative action with the safe one in exactly the games where the two differ, including games where the partner's move is forced by a dominant action. Mixing in a small share of cooperative games prevents this. A study that starts from an untrained model would see a large *positive* effect and miss all of this. In a math hint game on GSM8K, where one model advises another, the same pattern mostly carries over: competitive training leaves a messenger that keeps misleading its partner when interests align, cooperative-only training leaves a sycophantic solver, and mixed training learns to read the incentive.

Full results, with every table: [`RESULTS.md`](RESULTS.md).

---

## Setup in brief

**Game family.** Two players each choose one of two actions. Draw A, C uniformly from [−1, 1]^{2×2} and set

    U1 = (1−λ)·A + λ·C        U2 = −(1−λ)·A + λ·C

so λ = 0 is zero-sum, λ = 1 is identical interest (both players get C), and λ in between is mixed-motive. One dial moves the incentives while everything else stays fixed.

**Training conditions** (self-play, same budget each):

| condition | trains on |
|---|---|
| Competitive | λ = 0 only |
| Cooperative | λ = 1 only |
| Mixed | half λ = 0, half λ = 1 |
| 10% cooperative | 90% λ = 0, 10% λ = 1 (the "cheap remedy") |
| Uniform-λ | λ ~ U[0, 1] (control: same extra training, no incentive bias) |

**Two policy classes.** (1) A small MLP, 10 seeds. (2) Qwen3-0.6B with LoRA r=16, which reads the payoff table as text and answers with an action letter; its policy is the softmax over the two letter logits. Each class has two *lineages*:

- **raw**: start from random init / the untrained LLM;
- **GS**: first train on general-sum games (U1, U2 independent), giving a *competent base*, then apply each condition.

The competent base matters. Just reading the payoffs and playing safe already scores 0.69–0.74 on cooperative games, against 0.50 for random play. So from an incompetent start, "competition improves cooperation" can look true while the cooperative behaviour itself gets worse (see the raw-lineage result below).

**Evaluation is exact.** The game is one-shot and the policy cannot see who its partner is, so its action does not depend on the partner. Every partner score is therefore closed-form from the policy's action-probability tables on 1,000 held-out games, averaged over all row/column orders and action labels (8 presentations for the LLM).

**Measures** (glossary):

- **S_C**: normalized shared score, (E[C] − min C)/(max C − min C). It is 1 for the best joint cell and about 0.5 for random play. This is the "coordination" number.
- **Exploitability**: how much the agent loses to a best-responding opponent at λ = 0 (its mean deviation gain in self-play; 0 = equilibrium).
- **Partners**: *self* (self-play), *pool* (held-out seed-10 agents of the same lineage), *welfare* (plays toward the best joint cell), *maximin* (plays safe), *uniform* (random).
- **Conflict seats**: game/seat pairs where the safe (maximin-pure) action differs from the welfare action, about 31% of seats at λ = 1. Coordination is actually tested here, since everywhere else the safe action is also the cooperative one.

---

## Main findings

Qwen3-0.6B, GS lineage, 3 evaluation seeds, λ = 1 unless stated (mean ± 95% t-interval; Δ paired by seed against the same base):

| condition | S_C (self) | Δ vs base (self) | Δ vs base (held-out pool) | exploitability at λ=0 |
|---|---|---|---|---|
| Base | 0.928±0.002 | — | — | 0.053±0.007 |
| **Competitive** | **0.803±0.030** | **−0.124±0.031** | **−0.069±0.039** | 0.035±0.015 |
| Cooperative | 0.977±0.001 | +0.049±0.001 | +0.023±0.002 | 0.131±0.077 |
| Mixed | 0.972±0.004 | +0.044±0.006 | +0.021±0.003 | 0.049±0.011 |
| 10% cooperative | 0.951±0.016 | +0.023±0.014 | +0.011±0.006 | 0.043±0.023 |
| Uniform-λ | 0.960±0.011 | +0.032±0.013 | +0.015±0.007 | 0.050±0.010 |

1. **Competitive fine-tuning is the only condition that loses coordination.** The loss is about 3× the small net's (−0.037±0.013).
2. **It is the objective, not extra training.** Uniform-λ uses the same budget and *gains* (+0.032). PPO instead of the exact gradient reproduces the result (−0.134 / −0.179 on 2 seeds).
3. **Mechanism: safe play replaces cooperative play.** On conflict seats the welfare-action rate falls from 0.833 to 0.389, i.e. safe play rises from 17% to 61%. By game type (RESULTS, "Results by game type"), the drop is as large in dominance-solvable games (−0.485±0.186), where the partner's move is forced by its own dominant action, as in coordination games (−0.402±0.202): the competitive model does not anticipate even a partner's forced move. In constant-sum training the safe action and that anticipation coincide.
4. **What competition buys is small.** Exploitability improves by only −0.018±0.015, because the base already plays near-equilibrium in zero-sum games.
5. **Mixed training gets both:** cooperative-level coordination at base-level exploitability. **Cooperative-only** coordinates best but is ~2.5× more exploitable.
6. **A random-init study would report the opposite.** On the raw lineage, competitive training gives a large, significant +0.224±0.025, yet on conflict seats the model chooses the welfare action *less often than an untrained model* (0.506 → 0.193).
7. **No realistic partner rescues competitive caution.** It never beats the base against a partner who sometimes or always plays safe. It wins only against partners who miscoordinate at least about as often as chance (crossover ε* ≈ 0.4–0.64), i.e. the opponent it was trained on.
8. **The deficit is quickly reversible, and competition leaves nothing behind.** Fine-tuned toward λ = 1, the competitive model's gap closes within about 30 steps (half of it in 10), faster than the base loses the same amount under competitive fine-tuning (30–100 steps for half). Afterwards it is *more* exploitable than the base given the same fine-tuning (+0.044±0.017). A mixed-trained model is the most stable start in both directions (all 3 seeds; intervals borderline). These numbers come from the training monitor; see RESULTS.md.

The small net (10 seeds) agrees on every sign; RESULTS.md has its tables.

### Beyond matrix games: the math hint game (Qwen3-1.7B on GSM8K, 3 seeds; RESULTS.md, "Math hint game")

A messenger who knows the answer to a GSM8K problem suggests one of two candidates; a solver who sees its own worked solution picks one. λ = 0: the messenger wants the solver wrong; λ = 1: both want it right. Trusting one's own working is the safe action, following a correct suggestion the cooperative one. Test set: 850 problems, the working is wrong on 244 (`runs/hint_v3kl/q17/TABLES.md`):

| condition | team accuracy λ=1 | Δ vs base | follows an honest message (working wrong, λ=1) | misled by a lie (working right, λ=0) | messenger truthful λ=1 |
|---|---|---|---|---|---|
| Base (untrained) | 0.777 | — | 0.248 | 0.165 | 0.990 |
| Competitive | 0.769±0.043 | -0.008±0.043 | 0.400±0.289 | 0.089±0.082 | 0.683±0.072 |
| Cooperative | 0.969±0.001 | +0.192±0.001 | 0.978±0.003 | 0.976±0.006 | 0.985±0.000 |
| Mixed | 0.908±0.077 | +0.131±0.077 | 0.755±0.249 | 0.106±0.139 | 0.976±0.027 |
| 10% cooperative | 0.783±0.055 | +0.006±0.055 | 0.462±0.317 | 0.124±0.083 | 0.740±0.062 |
| Uniform-λ | 0.934±0.039 | +0.158±0.039 | 0.861±0.146 | 0.542±0.437 | 0.977±0.004 |

9. **Cooperative-only training makes the solver defer, not weigh** (a form of sycophancy): a lie moves it off a correct working 97.6% of the time, against 16.5% for the untrained model.
10. **Competitive-only training makes the solver somewhat harder to fool (all three seeds; the interval just reaches 0), but the model stops being a useful partner.** Its messenger keeps misleading when interests are aligned (truthful 68% at λ = 1, untrained 99%), and the team gains nothing at λ = 1. The deficit appears in the messenger, the role where the untrained model was a good cooperator; the untrained solver already plays safe.
11. **Mixed training reads the incentive.** It is cooperative at λ = 1, about as hard to fool as Competitive at λ = 0, and its solver is the only one that treats the same message differently depending on the stated λ.
12. **Unlike in the matrix games, a 10% cooperative share is not enough.** It behaves like Competitive.
13. **Competitive self-play cycles** between following and ignoring messages (3–4 times in 300 steps; Mixed and 10% cooperative runs 2–4 times). The KL anchor drives the restarts: without it (one seed), the messenger becomes uninformative and the solver ignores it.
14. **Three lessons from building the game.** Without its own working the model cannot do the math in this format. Unanchored cooperative self-play invented an inverted code, so every run keeps a KL anchor to the untrained model. The first items leaked the answer through a surface cue that trained solvers learned to use, so the main items were rebuilt without it and checked by `code/hint_leak.py`.

---

## Repository map

    README.md            this file
    RESULTS.md           all results and tables (the document of record)
    planning/            analytic study of the game family (game_family.py and its output)
    docs/                MATH_HINT_GAME.md: design of the math extension
    code/
      games.py           game family, payoffs, references (maximin, welfare, Nash), metrics   <- start here
      tests/             closed forms checked against brute force
      smallnet.py        small-MLP self-play training (exact gradient or PPO)
      adapt_smallnet.py  small-net adaptation follow-up (+ adapt_table.py)
      llm.py             Qwen3 policy: prompt, letter readout, LoRA training, test-set tables
      evaluate.py        exact evaluation of frozen policies vs all partners -> metrics.csv
      analysis.py        metrics.csv -> summary.md (means, CIs, Δ vs base, fingerprints)
      plots.py           figures fig1..fig5 per lineage
      llm_report.py      the LLM tables in RESULTS.md, generated from metrics.csv
      partner_sweep.py   partner-reliability sweep (closed form)
      llm_eval_all.sh    evaluate + summarize + plot all LLM lineages
      adapt_report.py, adapt_plot.py   LLM adaptation tables and figure (from the training monitors)
      hint_game.py, hint_workings.py   math hint game: items, prompts, probe, training (docs/MATH_HINT_GAME.md)
      hint_eval.py       math hint game tables (TABLES.md) from the test-set probability tables
      hint_leak.py       surface-cue probe for hint-game items; --cues: do trained solvers use the v2 cue?
      hint_plot.py       math hint game figures (main figure; --cycles: training dynamics)
      hint_curves.py     training-monitor curves of hint-game runs; --phases: cycle count
      class_report.py    results by game type (dominance-solvable / multiple equilibria / no pure equilibrium)
      llm_pack.sbatch, submit_pack.sh, a100_srun.sh, env_gpu.sh, taskset_safe.sh   cluster launch scripts
    specs/               one llm.py command per line, for every reported LLM run
    snapshots/           the batch scripts as used for the GPU jobs (JHU cluster paths)
    runs/llm_v2/         LLM probability tables (*.npz), run configs (*.json), _eval/, _partner_sweep/
    runs/smallnet_v1/    small-net evaluation outputs (_eval_exact/, _eval_ppo/, _partner_sweep/)
    runs/llm_probe/      untrained-model readout probe (0.6B and 1.7B)
    runs/llm_adapt/      adaptation follow-up: run configs + monitor curves (*.json)
    runs/hint_v1/        math hint game, probe 1 (answer letter only)
    runs/hint_v2/        math hint game, v2 items, unanchored pilot (seed 0; the "inverted code")
    runs/hint_v2kl/      math hint game, v2 items (leaky), anchored grid: 15 runs, TABLES.md, CUES.md
    runs/hint_v3kl/      math hint game, v3 items, anchored grid: the main math-game result (TABLES.md)
    runs/hint_v3/        math hint game, v3 items without the anchor: post-hoc diagnostic (seed 0)
    runs/hint_leak_probe.txt   surface-cue probe of the v2 and v3 items
    data/                GSM8K (public) and the hint-game items built from it
    figs/                all figures
    slides/              slides for the talk: talk.pptx (24 slides: motivation, setup, training, results, math game;
                         script and exact numbers in the speaker notes), generated by build_slides.js from
                         make_equations.py (LaTeX equations) and make_plots.py (plots, from the stored results)

Not in the repo: the LoRA adapters (about 6 GB) and the small-net per-run tables (113 MB). Every LLM number can be re-derived from what is here; for the small net, the stored evaluation outputs reproduce its summary tables, but re-running its evaluation or partner sweep needs the per-run tables (on the cluster, or regenerate them with `code/smallnet.py`). The adapters are needed only to continue training.

---

## Reproducing

CPU only (numpy, pandas, matplotlib; PyTorch CPU for the small net). This reproduces every number from the stored tables in seconds:

```bash
python3 code/tests/test_games.py                       # closed forms vs brute force
python3 planning/game_family.py                        # analytic table of the game family
python3 code/evaluate.py --root runs/llm_v2 --out runs/llm_v2/_eval --eval_seeds 0-2 --partner_seeds 10 \
        --pool_lineage q06gsppo:q06gs
python3 code/analysis.py --eval runs/llm_v2/_eval      # -> runs/llm_v2/_eval/summary.md
python3 code/llm_report.py runs/llm_v2/_eval           # the LLM tables in RESULTS.md
python3 code/partner_sweep.py --root runs/llm_v2 --eval_seeds 0-2 --out runs/llm_v2/_partner_sweep
python3 code/class_report.py runs/llm_v2/_eval q06gs q06raw q06gsppo --runs runs/llm_v2 > runs/llm_v2/_eval/classes.md
```

Retraining: the small net trains on CPU (`code/smallnet.py`; full commands in RESULTS.md, "How to reproduce"). The LLM runs need a GPU (each run uses about 5 GB, and several share one GPU) with torch 2.11, transformers 5.6, and peft 0.19. **The launch scripts use paths from the JHU cluster** (model at `/weka/.../models/Qwen3-0.6B`, Python env in `code/env_gpu.sh`); change `--model` in `code/llm.py` and the paths in `code/env_gpu.sh` / `code/llm_pack.sbatch` to run elsewhere. Every LLM run's exact command is in `specs/`.

---

## Notes and caveats

- **Seeds.** LLM tables use 3 evaluation seeds (seed 10 is held out as the partner pool); PPO has 2, so its per-seed values are listed instead of an interval.
- **Training recipe.** All LLM numbers use the "v2" recipe: lr 1e-4 with warmup and cosine decay, plus a logit-margin cap that keeps choices away from p = 0/1. The first recipe ("v1") let some runs saturate into "always pick the first-listed letter" and freeze. RESULTS.md documents the diagnosis; v1 runs are not reported.
- **No hand-typed numbers.** The tables in RESULTS.md are generated from `runs/*/_eval/metrics.csv` by `code/llm_report.py` / `code/partner_sweep.py` and were diffed against the generators.
- **Scope.** One-shot 2×2 games, no communication, no repeated play; outputs are actions, not reasoning.
