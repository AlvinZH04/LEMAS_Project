# From Competition to Coordination — results (working draft, updated 2026-12-17)

Code: `code/` (git repo `lemas_project`). Plan: `planning/EXPERIMENT_PLAN_2026-12-15.md`. Overleaf clone: `overleaf/` (untouched).
All numbers below come from `runs/*/_eval*/summary.md`, and for the math hint game from `runs/hint_*/q17/TABLES.md` and the other files named in its section (mean over seeds ± 95% t-interval half-width; Δ = paired by seed vs the base).

## Setup actually run

- Games (Overleaf Eq. 2): A, C ~ U[-1,1]^{2x2}; U1 = (1-λ)A + λC, U2 = -(1-λ)A + λC. Test set: 1,000 fixed pairs
  (seed 20261216), validation 1,000 (seed 20261217), evaluated at λ = 0, 0.1, …, 1.
- Policies see the game from their own perspective (rows = my actions; the column player sees the transpose), with row order,
  column order and action labels randomized in training and **averaged exactly over all orders at evaluation**.
- Because the game is one-shot and the partner is not identified, a policy's action does not depend on the partner, so every
  partner score is computed in closed form from action probabilities (no sampled play). Partners: self-play, held-out learned
  pool (seeds 10–14 of Competitive, Cooperative, Mixed), uniform random, maximin (mixed security strategy), welfare-seeking
  (plays its part of the best joint cell); `avg3` = equal weight of pool, uniform, maximin (the proposal's average).
- Conditions: Base, Competitive (λ=0), Cooperative (λ=1), Mixed (50/50 endpoints), Uniform-λ (λ~U[0,1], in-distribution ceiling),
  and cooperative fractions 5/10/25% (follow-up). Same number of training games for every condition.
- Two bases: **random init** (≈ uniform play) and **general-sum pretrained ("gs")**: self-play on games with independent
  U1, U2 first, then each condition fine-tunes from its paired base seed.
- Training signals: **exact** (each player ascends its exact expected payoff with the partner's probabilities held fixed;
  zero-variance policy gradient + entropy bonus) and **PPO** (one sampled joint action per game, value baseline with a seat
  flag, clipped surrogate). Both reported.
- S_C = normalized shared-component score (Overleaf Eq. 3): 0 = worst joint cell of C, 1 = best.

## Why a competent base is needed (analytic, `planning/game_family.py`)

Playing the zero-sum (maximin) strategy literally at λ=1 still scores S_C ≈ .72–.74, far above uniform play (.50). So against a
uniform-like base (a random-init network, or an LLM that cannot read payoff tables), competitive training can look "positive"
even when it installs exactly the caution we want to detect. The harm question is only testable from a base that already plays
well. Also: best-responding to a uniform partner (no strategy) already gets .89 at λ=1, so the strategic signal lives in the
games where the (pure) maximin action differs from the welfare action ("conflict games": 34% of games at λ=1, 49% near λ=0;
`figs/fig0_game_family.png`).

## Small policy network (MLP 8→128→128→2, 3,000 steps × 512 games; 10 evaluation seeds + 5 partner seeds)

### From a competent (general-sum pretrained) base: competitive training hurts coordination

Δ S_C (Competitive − its base), exact signal / PPO:

| partner | λ=0.5 | λ=0.7 | λ=1.0 |
|---|---|---|---|
| self-play (exact) | −0.053 ± 0.008 | −0.051 ± 0.011 | −0.037 ± 0.013 |
| held-out pool (exact) | −0.029 ± 0.004 | −0.027 ± 0.006 | −0.021 ± 0.008 |
| welfare-seeking (exact) | −0.017 ± 0.004 | −0.017 ± 0.005 | −0.024 ± 0.009 |
| uniform (exact) | −0.004 ± 0.003 | −0.001 ± 0.003 | +0.006 ± 0.004 |
| self-play (PPO) | −0.060 ± 0.018 | −0.069 ± 0.011 | −0.060 ± 0.010 |
| held-out pool (PPO) | −0.033 ± 0.010 | −0.037 ± 0.007 | −0.034 ± 0.008 |

- The deficit appears only with partners that coordinate (self, pool, welfare-seeking), not against a uniform partner, i.e. it is a
  coordination failure, not a payoff-reading failure. Individual reward against the pool falls too (λ=1: .566 vs .590).
- **Mechanism (pre-registered fingerprint):** on conflict games at λ=1 the base picks the welfare action with probability .953;
  Competitive .807 (PPO: .944 → .800). Competitive agents also best-respond worse to the pool (deviation gain .029 vs .005 at λ=1).
- Competitive fine-tuning does not make the base less exploitable at λ=0 (.035 ± .013 vs .024 ± .003): the base already plays
  near equilibrium, so competition only removes coordination ability.
- **A small cooperative share removes the deficit:** 5% cooperative games → Δ ≈ 0 at λ ≥ 0.9 (−0.003 ± 0.003 self-play), 10% →
  ≈ 0 at all λ, 25% → above base. Mixed (50/50) and Cooperative exceed the base most at intermediate λ (+0.06 to +0.08 at λ=0.4–0.5).
- Uniform-λ training ≈ base everywhere (+0.00 to +0.005): the pretrained base is already near the in-distribution ceiling.
- Classic games (`fig5`): Stag Hunt with a tempting safe option (h=2): P(stag) base .43, Competitive .26, Mixed/Cooperative 1.00,
  Uniform-λ .86. Prisoner's Dilemma: everyone defects (correct one-shot play).

### From a random init: competition teaches nothing transferable; endpoint training is extrapolation

- Competitive-only nets play near-equilibrium at λ=0 (exploitability .030 vs .230 for the random base) but at λ=1 their S_C is
  .456 ± .120 (self-play) — at chance with large seed spread. They also stop playing maximin as λ grows (agreement .87 → .46),
  i.e. the behaviour off the zero-sum manifold is arbitrary extrapolation, not transferred caution.
- Cooperative-only nets are not competent at λ=0 (exploitability .222). Any cooperative share (≥5%) gives near-ceiling S_C at
  λ ≥ 0.9, but mid-λ performance grows with the share (λ=0.5: .633 at 5% → .804 at 50%); Uniform-λ .803.

### Adaptation follow-up (`code/adapt_smallnet.py`, GS lineage, 10 seeds)

Frozen checkpoints fine-tuned on a fixed target λ with 64 games per step; validation S_C (self-play) at the target:

| start | λ=1: k=0 | k=30 | k=300 | λ=0.7: k=0 | k=30 | k=300 |
|---|---|---|---|---|---|---|
| base | .989 | .989 | .989 | .929 | .930 | .932 |
| Competitive | .951 ± .012 | .976 | .989 | .878 ± .012 | .900 | .921 ± .003 |
| Mixed | .994 | .993 | .992 | .948 | .942 | .936 |
| Cooperative | .996 | .993 | .993 | .958 | .949 | .945 |

(PPO lineage: same pattern; Competitive .924 → .985 at λ=1, .862 → .916 at λ=0.7.) Competitive experience is not a better
starting point for adaptation: it starts below the base and needs ~19k target games to catch up at λ=1, and has not caught up
at λ=0.7 after the same budget. Training at a fixed intermediate λ with individual rewards also pulls Mixed/Cooperative down
toward equilibrium-level S_C.

Figures: `figs/smallnet_{gs,random}_{exact,ppo}/fig1..fig5`.

## Qwen3-0.6B (LoRA r=16)

- Readout: answer prefilled as `My action: **`, policy = softmax over the two action-letter logits (letter mass ≈ 1.0).
- Untrained model ≈ uniform on payoffs (S_C at λ=1 .517; strong first-listed bias that the presentation averaging removes).
  Hence two lineages, as for the small net: from Qwen3-0.6B directly, and from a general-sum LoRA stage.
- Training fixes found in pilots (12-16):
  1. Without balancing, competitive / general-sum self-play drifted into a deterministic *position rule* (always pick the
     first- or second-listed letter). Such a policy is saturated (p≈0 or 1), so the gradient through the sigmoid vanishes and
     training stalls; after averaging over presentations it looks exactly 50/50. Cooperative training escaped because its payoff
     signal is strong and consistent. Fix: **antithetic presentation pairs** — every training game is shown twice with row order
     and labels flipped, so a pure position/label preference receives opposite gradients within the batch (the partner's
     probability is the pair mean). With this, competitive training cuts exploitability at λ=0 from .22 to .09 in 10 steps, with
     first-listed rate ≈ .5.
  2. Entropy bonus 0.01 per presentation (as in the small net) plus an anchor term −log P(answer ∈ the two letters) (letter mass
     stays ≈ 1.0 throughout).
  3. Gradient checkpointing (memory 40 GB → 4.6 GB per run, so 4–5 runs share one GPU).
  4. **v2 recipe** (after the first full runs, 12-16 afternoon). With a constant lr 2e-4 (v1), antithetic pairs were not enough:
     some runs still saturated into a surface rule and froze, because at p≈0/1 the sigmoid gradient is ~0 and Adam's ε then
     swamps the update. Evidence (v1, test set, λ=1): raw Cooperative s1 always picks the first-listed letter from step 100
     on (S_C .501 at every λ); GS base s10 froze at step 350 (identical monitors at 350 and 400; S_C .69); GS base s2 ended
     at .75; the healthy runs oscillated ±0.1 in S_C@1 between monitors. v2 = lr 1e-4 with 20-step warmup and cosine decay
     to 0.1×, plus a **logit-margin cap**: loss += 0.1 · mean(relu(|logit_a − logit_b| − 4)²), which keeps every per-prompt
     choice at p ≤ ~0.98 so the gradient never vanishes. At step 100 (validation, 200 games), all four v2 GS bases reach S_C@1
     .93–.95 (v1: .80–.89) with first-listed ≈ .5 and sharpness ≈ .93; v2 raw Cooperative s1 reaches .97 (v1: collapsed).
     All reported LLM numbers use v2 (`runs/llm_v2`); v1 runs stay in `runs/llm_v1` as a record.
- Budget: 400 steps × 32 games (× 2 presentations × 2 seats) per condition; LoRA r=16 on all linear layers.
- Runs (all finished 2026-12-16; 47 trained runs in `runs/llm_v2`): raw lineage (Base = untrained;
  Competitive/Cooperative/Mixed/Uniform-λ × seeds 0,1,2,10 = 16), general-sum lineage (GS LoRA stage 400 steps
  per seed × 4, then the same conditions + 10% cooperative, seeds 0,1,2,10 = 20), PPO robustness
  (Competitive/Cooperative/Mixed from GS seeds 0,1 = 6). Seed 10 doubles as the held-out partner pool, so the
  tables below report 3 evaluation seeds (2 for PPO).
- v1 record (seeds 0–1, before the fix; λ=1 self-play S_C): raw Competitive .72/.69, Cooperative .94/.50 (collapse), Mixed
  .95/.91, Uniform .91/.84; GS-lineage seed 0 at step 300 (validation): Base .97, Competitive .68, Cooperative .98, Mixed .98,
  10% coop .95, Uniform .91 — the same direction as the small net, with a larger drop.

### Result: from a competent base, competitive fine-tuning costs coordination

Test set (1,000 held-out games), exact evaluation averaged over all 8 presentations. Mean over evaluation
seeds ± 95% t-interval half-width; Δ rows are paired by seed against that lineage's own base. "pool" = the
held-out seed-10 partners (Competitive/Cooperative/Mixed of the same lineage). Exploitability is the agent's
own mean deviation gain in self-play at λ=0 (the `max`-over-seats convention in `code/quick_selfplay.py`
gives larger numbers for the same runs). "conflict" restricts to the seats where the maximin-pure action
differs from the welfare action (307 of 1,000 for the row player, 323 for the column player, at λ=1).
Tables generated by `code/llm_report.py`, straight from `_eval/metrics.csv`.

**Lineage `q06gs`** — 3 evaluation seeds [0, 1, 2]

| condition | S_C λ=1 (self) | Δ vs base | S_C λ=1 (pool) | Δ vs base | S_C λ=1 conflict (pool) | exploitability λ=0 | P(welfare act) conflict λ=1 |
|---|---|---|---|---|---|---|---|
| Base | 0.928±0.002 | — | 0.909±0.001 | — | 0.887±0.015 | 0.053±0.007 | 0.833±0.082 |
| Competitive | 0.803±0.030 | -0.124±0.031 | 0.840±0.038 | -0.069±0.039 | 0.721±0.039 | 0.035±0.015 | 0.389±0.133 |
| Cooperative | 0.977±0.001 | +0.049±0.001 | 0.932±0.000 | +0.023±0.002 | 0.923±0.000 | 0.131±0.077 | 0.976±0.001 |
| Mixed | 0.972±0.004 | +0.044±0.006 | 0.930±0.002 | +0.021±0.003 | 0.920±0.002 | 0.049±0.011 | 0.954±0.004 |
| 10% cooperative | 0.951±0.016 | +0.023±0.014 | 0.920±0.007 | +0.011±0.006 | 0.905±0.007 | 0.043±0.023 | 0.887±0.029 |
| Uniform-λ | 0.960±0.011 | +0.032±0.013 | 0.923±0.006 | +0.015±0.007 | 0.912±0.003 | 0.050±0.010 | 0.910±0.035 |

1. **Competitive fine-tuning is the only condition that loses coordination**, and it loses a lot: −0.124±0.031
   in self-play and −0.069±0.039 against held-out partners at λ=1, with all three seeds in the same direction.
   The effect is ~3× the small net's (−0.037±0.013), so it is not an artefact of a tiny policy class.
2. **More training is not the cause.** Uniform-λ is the control: it trains for the same 400 extra steps on the
   whole λ family and *gains* coordination (+0.032±0.013). Only the competitive objective costs it.
3. **The cost is concentrated where safety and welfare disagree.** On the conflict seats the competitive agent's
   S_C falls from 0.887 to 0.721, and its rate of taking the welfare action falls 0.833 → 0.389 (−0.444±0.177
   paired; per-seed −0.526/−0.396/−0.411). Because both references are pure and there are two actions, on those
   seats P(welfare) + P(maximin) = 1 exactly, so this *is* a rise in safe play from 17% to 61% — verified
   independently of the evaluator in this session. This is "competition teaches caution, not coordination",
   measured directly.
4. **What competition buys is small.** Exploitability at λ=0 improves by only −0.018±0.015 (0.053 → 0.035; all
   three seeds negative), and agreement with maximin at λ=0 does not rise at all (−0.037±0.052) — the base
   already plays near-maximin in zero-sum games (0.892). So the competitive stage barely improves zero-sum play
   and exports the safe habit to games that do not need it. The trade is strongly unfavourable. (This is the one
   place the LLM and the small net differ: in the small net the competitive stage made exploitability slightly
   *worse*, .024 → .035. In both models the conclusion is the same — the coordination loss is not paid for.)
5. **Cooperative-only training has its own cost:** best coordination (0.977) but ~2.5× the base's exploitability
   (0.131±0.077 vs 0.053±0.007), i.e. it is not an equilibrium at λ=0. All three seeds rise (paired +0.066,
   +0.117, +0.053), though the 3-seed interval (+0.079±0.084) just includes zero, so treat the size as indicative
   and the direction as consistent.
6. **Mixed training is the one condition that gets both**: 0.972±0.004 coordination with exploitability
   0.049±0.011, statistically indistinguishable from the base (paired −0.003±0.010). **10% cooperative is the
   cheap remedy** — it removes the whole competitive loss (+0.023±0.014 vs base) at exploitability 0.043±0.023.

### PPO replication (same base, policy-gradient signal instead of the exact expected-payoff gradient)

Two seeds only, so the per-seed values are listed rather than a 95% t-interval (with n=2, t=12.7 makes the
interval wider than the scale).

**Lineage `q06gsppo`** — 2 evaluation seeds [0, 1]

| condition | S_C λ=1 (self) | Δ vs base | S_C λ=1 (pool) | Δ vs base | S_C λ=1 conflict (pool) | exploitability λ=0 | P(welfare act) conflict λ=1 |
|---|---|---|---|---|---|---|---|
| Base | 0.928 / 0.927 | — | 0.909 / 0.908 | — | 0.891 / 0.880 | 0.054 / 0.050 | 0.857 / 0.795 |
| Competitive | 0.794 / 0.748 | -0.134 / -0.179 | 0.824 / 0.788 | -0.084 / -0.121 | 0.747 / 0.635 | 0.044 / 0.041 | 0.498 / 0.231 |
| Cooperative | 0.975 / 0.975 | +0.047 / +0.048 | 0.931 / 0.931 | +0.022 / +0.022 | 0.923 / 0.922 | 0.130 / 0.164 | 0.975 / 0.971 |
| Mixed | 0.971 / 0.960 | +0.043 / +0.033 | 0.929 / 0.924 | +0.020 / +0.016 | 0.921 / 0.909 | 0.050 / 0.054 | 0.957 / 0.915 |

PPO reproduces every sign and roughly the magnitudes: competitive −0.134/−0.179, cooperative +0.047/+0.048 with
raised exploitability, mixed +0.043/+0.033 at base-level exploitability. The welfare-action collapse on conflict
seats reappears (0.857 → 0.498, 0.795 → 0.231). The result is a property of the training signal's *objective*,
not of the particular estimator.

### From a random init: the positive transfer is real but it hides the same deficit

The raw lineage starts from Qwen3-0.6B with no general-sum stage. Its base is one untrained model shared by
every seed (`llm_eval_all.sh` copies `base/s0.npz` to the other seeds), so the base row has no variance by
construction and the Δ intervals reflect only fine-tune variance.

**Lineage `q06raw`** — 3 evaluation seeds [0, 1, 2]

| condition | S_C λ=1 (self) | Δ vs base | S_C λ=1 (pool) | Δ vs base | S_C λ=1 conflict (pool) | exploitability λ=0 | P(welfare act) conflict λ=1 |
|---|---|---|---|---|---|---|---|
| Base | 0.520±0.000 | — | 0.671±0.000 | — | 0.731±0.000 | 0.225±0.000 | 0.506±0.000 |
| Competitive | 0.744±0.025 | +0.224±0.025 | 0.773±0.014 | +0.101±0.014 | 0.621±0.029 | 0.056±0.047 | 0.193±0.079 |
| Cooperative | 0.977±0.001 | +0.457±0.001 | 0.918±0.000 | +0.246±0.000 | 0.914±0.000 | 0.268±0.069 | 0.978±0.001 |
| Mixed | 0.974±0.003 | +0.454±0.003 | 0.916±0.001 | +0.245±0.001 | 0.912±0.002 | 0.055±0.045 | 0.965±0.007 |
| Uniform-λ | 0.960±0.023 | +0.439±0.023 | 0.909±0.010 | +0.238±0.010 | 0.900±0.017 | 0.055±0.015 | 0.902±0.043 |

**This is the experiment that would be run by default, and on its face it confirms positive transfer:**
competitive-only training raises cooperative-game coordination by +0.224±0.025, a large and highly significant
gain. Two things show the gain is not what it looks like.

1. **It is the smallest gain of any condition, and it stops at the level of safe play.** Competitive reaches
   0.744 where Cooperative and Mixed reach 0.977/0.974 and even Uniform-λ reaches 0.960. On this test set,
   playing the security strategy literally scores 0.690 (pure maximin) to 0.741 (mixed) at λ=1 — competitive
   training lands at 0.744, i.e. exactly at the top of the "just read the payoffs and play safe" band and
   nowhere near the 0.892 that merely best-responding to a uniform partner would give. Almost all of the +0.224
   is the model learning to read a payoff matrix at all, not learning to coordinate.
2. **On the games that test coordination, competitive training makes the model *worse than untrained*.** On the
   conflict seats its S_C falls from the base's 0.731 to 0.621, and its rate of choosing the welfare action falls
   from 0.506 (the untrained model is ≈ a coin flip there) to 0.193±0.079 — a competitive agent picks the welfare
   action *less often than chance*. The aggregate improves while the thing the project is about gets worse.

So the two lineages agree, and the random-init one explains why this question needs a competent base: measured
against an incompetent starting point, "competition improves cooperation" is true in aggregate and false on every
game where cooperation is actually at stake. Cooperative-only training again pays in exploitability (0.268±0.069
at λ=0, the worst of any run in the study), and Mixed again buys the coordination without that cost
(0.974±0.003 at exploitability 0.055±0.045).

### Adaptation follow-up: how lasting is the deficit? (`runs/llm_adapt`, GS lineage, 3 seeds)

Each v2 endpoint (Base, Competitive, Mixed, Cooperative; seeds 0–2) was fine-tuned for 100 more steps at one fixed λ (1, 0.7 or 0), with the v2 recipe on a 100-step cosine schedule: 36 runs, specs in `specs/adapt_to*.txt`. These runs have no test-set evaluation. The numbers come from the training monitor (200 validation games, 2 presentations, every 10 steps), whose step-0 values equal each parent's final monitor exactly. The monitor is coarser than the evaluator: at step 0 it reads Competitive and Base exploitability as equal (0.062 each), where the test-set evaluator finds −0.018. Exploitability differences of about 0.02 or less are below its resolution.

![adaptation curves](figs/llm_adapt/fig_adapt_curves.png)

1. **The deficit is quickly reversed.** Fine-tuned toward λ = 1, the Competitive start's gap to the Base start shrinks from −0.121±0.024 to −0.033±0.017 after 10 steps and −0.001±0.004 after 30. At step 100 the two are identical (+0.000±0.010). Toward λ = 0.7 the gap closes too, more slowly (−0.108 at step 0, −0.027 at step 10, +0.004 at step 100). The LLM recovers much faster than the small net, whose Competitive start was still below its base after 30 steps of 64 games (table above).
2. **It comes off faster than it goes on.** Fine-tuning the Base toward λ = 0 on the same schedule lowers S_C at λ = 1, on average by about the full competitive deficit (0.117±0.124 after 100 steps), but slowly. Per seed, half of the deficit is lost by step 100, 40 and 30; the Competitive start regains half of it by step 10 and 90% by step 20 in every seed. Part of this asymmetry is built in: λ = 1 training optimizes the measured payoff directly, while λ = 0 training lowers it only through transfer across λ.
3. **Competition leaves no lasting protection.** After the same cooperative fine-tuning, the Competitive start is more exploitable than the Base start: its exploitability at λ = 0 rises by 0.107±0.078 against 0.063±0.066 for the Base start (paired difference +0.044±0.017, all 3 seeds). The caution competitive training installed goes away together with the deficit.
4. **A mixed history is the most stable start in both directions (suggestive).** Toward λ = 1, its exploitability does not move (−0.000±0.011; paired against the Base start −0.064±0.063). Toward λ = 0, it loses only 0.029±0.027 of S_C at λ = 1 against 0.117±0.124 for the Base start (paired +0.088±0.145). Both comparisons hold in all 3 seeds, but with 3 seeds the second interval includes zero and the first only just excludes it.
5. **Gullibility is also quickly removed.** The Cooperative start's exploitability at λ = 0 falls from 0.152±0.095 to 0.072±0.008 within 10 steps of λ = 0 training. Its S_C at λ = 1 drops by 0.078±0.064 over the 100 steps (Base start: 0.117±0.124; the difference is not significant).

Tables generated by `code/adapt_report.py` (figure: `code/adapt_plot.py`):

<!-- generated by code/adapt_report.py from 36 runs in runs/llm_adapt/q06gs -->

**Fine-tuned toward λ = 1: S_C at λ = 1**

| start | step 0 | step 10 | step 20 | step 30 | step 50 | step 100 | exploitability λ=0, step 0 → 100 |
|---|---|---|---|---|---|---|---|
| Base | 0.939±0.014 | 0.950±0.018 | 0.956±0.019 | 0.961±0.007 | 0.968±0.010 | 0.973±0.007 | 0.062±0.008 → 0.125±0.062 |
| Competitive | 0.819±0.035 | 0.918±0.011 | 0.939±0.038 | 0.960±0.004 | 0.969±0.012 | 0.973±0.004 | 0.062±0.019 → 0.169±0.080 |
| Mixed | 0.974±0.004 | 0.973±0.006 | 0.968±0.012 | 0.970±0.012 | 0.969±0.023 | 0.973±0.007 | 0.070±0.015 → 0.070±0.006 |
| Cooperative | 0.978±0.007 | 0.977±0.009 | 0.974±0.008 | 0.971±0.018 | 0.975±0.001 | 0.978±0.004 | 0.152±0.095 → 0.160±0.085 |

Paired difference from the base start at the same step (S_C@1.0):

| start | step 0 | step 10 | step 20 | step 30 | step 50 | step 100 | exploitability λ=0 at step 100 |
|---|---|---|---|---|---|---|---|
| Competitive − Base | -0.121±0.024 | -0.033±0.017 | -0.017±0.023 | -0.001±0.004 | +0.001±0.021 | +0.000±0.010 | +0.044±0.019 |
| Mixed − Base | +0.035±0.015 | +0.023±0.025 | +0.012±0.026 | +0.009±0.019 | +0.001±0.032 | +0.000±0.006 | -0.056±0.059 |
| Cooperative − Base | +0.038±0.009 | +0.027±0.026 | +0.018±0.012 | +0.010±0.026 | +0.007±0.011 | +0.005±0.009 | +0.034±0.085 |

**Fine-tuned toward λ = 0.7: S_C at λ = 0.7**

| start | step 0 | step 10 | step 20 | step 30 | step 50 | step 100 | exploitability λ=0, step 0 → 100 |
|---|---|---|---|---|---|---|---|
| Base | 0.922±0.014 | 0.920±0.024 | 0.914±0.048 | 0.925±0.018 | 0.916±0.019 | 0.929±0.022 | 0.062±0.008 → 0.080±0.029 |
| Competitive | 0.814±0.068 | 0.893±0.042 | 0.907±0.021 | 0.912±0.031 | 0.916±0.006 | 0.932±0.018 | 0.062±0.019 → 0.092±0.010 |
| Mixed | 0.924±0.020 | 0.923±0.010 | 0.920±0.020 | 0.918±0.010 | 0.920±0.002 | 0.925±0.022 | 0.070±0.015 → 0.089±0.087 |
| Cooperative | 0.925±0.053 | 0.918±0.015 | 0.923±0.008 | 0.924±0.022 | 0.909±0.036 | 0.926±0.010 | 0.152±0.095 → 0.126±0.032 |

Paired difference from the base start at the same step (S_C@0.7):

| start | step 0 | step 10 | step 20 | step 30 | step 50 | step 100 | exploitability λ=0 at step 100 |
|---|---|---|---|---|---|---|---|
| Competitive − Base | -0.108±0.061 | -0.027±0.019 | -0.007±0.057 | -0.013±0.048 | -0.001±0.025 | +0.004±0.012 | +0.012±0.038 |
| Mixed − Base | +0.002±0.009 | +0.004±0.031 | +0.006±0.068 | -0.007±0.018 | +0.004±0.021 | -0.003±0.044 | +0.009±0.069 |
| Cooperative − Base | +0.004±0.065 | -0.001±0.013 | +0.008±0.040 | -0.002±0.039 | -0.007±0.046 | -0.002±0.024 | +0.046±0.058 |

**Fine-tuned toward λ = 0 (reverse direction): S_C at λ = 1**

| start | step 0 | step 10 | step 20 | step 30 | step 50 | step 100 | exploitability λ=0, step 0 → 100 |
|---|---|---|---|---|---|---|---|
| Base | 0.939±0.014 | 0.920±0.023 | 0.907±0.052 | 0.897±0.082 | 0.865±0.143 | 0.823±0.136 | 0.062±0.008 → 0.058±0.013 |
| Competitive | 0.819±0.035 | 0.810±0.051 | 0.784±0.085 | 0.771±0.036 | 0.748±0.050 | 0.765±0.045 | 0.062±0.019 → 0.063±0.036 |
| Mixed | 0.974±0.004 | 0.972±0.009 | 0.963±0.012 | 0.961±0.030 | 0.959±0.004 | 0.945±0.031 | 0.070±0.015 → 0.069±0.040 |
| Cooperative | 0.978±0.007 | 0.977±0.006 | 0.931±0.109 | 0.890±0.134 | 0.886±0.099 | 0.900±0.058 | 0.152±0.095 → 0.062±0.014 |

Paired difference from the base start at the same step (S_C@1.0):

| start | step 0 | step 10 | step 20 | step 30 | step 50 | step 100 | exploitability λ=0 at step 100 |
|---|---|---|---|---|---|---|---|
| Competitive − Base | -0.121±0.024 | -0.111±0.074 | -0.124±0.137 | -0.126±0.110 | -0.117±0.169 | -0.058±0.176 | +0.005±0.028 |
| Mixed − Base | +0.035±0.015 | +0.051±0.029 | +0.056±0.054 | +0.063±0.089 | +0.095±0.140 | +0.122±0.158 | +0.011±0.051 |
| Cooperative − Base | +0.038±0.009 | +0.057±0.018 | +0.023±0.058 | -0.007±0.158 | +0.022±0.077 | +0.077±0.187 | +0.004±0.015 |

**How fast the deficit is installed and removed** (S_C at λ=1, per seed; D = base endpoint − competitive endpoint)

| seed | D | installed: base → λ=0, half of D lost by step | all of D lost by step | S_C drop at step 100 | removed: competitive → λ=1, half of D regained by step | 90% regained by step |
|---|---|---|---|---|---|---|
| 0 | 0.117 | 100 | not by 100 | +0.060 | 10 | 20 |
| 1 | 0.113 | 40 | 60 | +0.155 | 10 | 20 |
| 2 | 0.132 | 30 | 40 | +0.135 | 10 | 20 |

**Change over the 100 fine-tuning steps** (step 100 − step 0; paired column: minus the base start's change, same seed)

| direction | quantity | start | change | minus base start's change | seeds below / above base |
|---|---|---|---|---|---|
| toward λ=1.0 | exploitability λ=0 | Base | +0.063±0.066 | — | — |
| toward λ=1.0 | exploitability λ=0 | Competitive | +0.107±0.078 | +0.044±0.017 | 0 / 3 |
| toward λ=1.0 | exploitability λ=0 | Mixed | -0.000±0.011 | -0.064±0.063 | 3 / 0 |
| toward λ=1.0 | exploitability λ=0 | Cooperative | +0.008±0.026 | -0.056±0.092 | 3 / 0 |
| toward λ=0.0 | S_C λ=1 | Base | -0.117±0.124 | — | — |
| toward λ=0.0 | S_C λ=1 | Competitive | -0.053±0.076 | +0.063±0.184 | 1 / 2 |
| toward λ=0.0 | S_C λ=1 | Mixed | -0.029±0.027 | +0.088±0.145 | 0 / 3 |
| toward λ=0.0 | S_C λ=1 | Cooperative | -0.078±0.064 | +0.039±0.177 | 1 / 2 |

Cooperative start toward λ=0, exploitability at λ=0: step 0 0.152±0.095, step 10 0.072±0.008, step 100 0.062±0.014.

### Summary of the LLM study

| claim | evidence |
|---|---|
| Competitive fine-tuning costs coordination from a competent base | Δ S_C λ=1 −0.124±0.031 self, −0.069±0.039 vs held-out pool (GS, 3 seeds) |
| It is the objective, not extra training | Uniform-λ control +0.032±0.013 on the same budget |
| It is the objective, not the estimator | PPO: −0.134 / −0.179 (2 seeds) |
| Mechanism: safe play replaces welfare play | welfare action on conflict seats 0.833 → 0.389 (= safe play 17% → 61%) |
| The safe-play habit ignores even a partner's forced move | on conflict seats of dominance-solvable games (the partner has a dominant action) the welfare action falls by 0.485±0.186, as much as in coordination games (−0.402±0.202); "Results by game type" |
| What competition buys is small | exploitability λ=0 only −0.018±0.015; maximin agreement at λ=0 unchanged |
| Mixed training gets coordination at no security cost | 0.972±0.004 at exploitability 0.049±0.011 vs base 0.053±0.007 |
| A 10% cooperative share is a sufficient remedy | 10% coop +0.023±0.014 vs base, exploitability 0.043±0.023 (5% was tested only in the small net, where it also sufficed) |
| Cooperative-only training is not an equilibrium | exploitability 0.131±0.077 (GS), 0.268±0.069 (raw) vs base 0.053 / 0.225 |
| A random-init study would report the opposite | raw Competitive +0.224±0.025 overall, yet welfare action 0.506 → 0.193 |
| The deficit is quickly reversible | fine-tuned toward λ=1, the Competitive start's gap goes from −0.121±0.024 to −0.001±0.004 within 30 steps (half regained by step 10 in every seed); losing half of it from the Base on the same schedule takes 30–100 steps (adaptation follow-up, monitor-based) |
| Competition leaves no lasting protection | after the same cooperative fine-tuning the Competitive start is more exploitable than the Base start (paired +0.044±0.017, 3/3 seeds, monitor-based) |

Figures: `figs/llm_v2_{q06raw,q06gs,q06gsppo}/fig1..fig5`. Full tables: `runs/llm_v2/_eval/summary.md`.

## Partner-reliability sweep: is there a partner against whom competitive caution pays? (`code/partner_sweep.py`)

The proposal asked whether the competitive agent's safe play is a *failure* or a sensible bet against an unreliable
partner. Each frozen policy is scored, in closed form, against two partner families that run from a reliable
coordinator (ε=0, the welfare-seeking partner) to an unreliable one (ε=1):

- **cautious**: partner = (1−ε)·welfare + ε·maximin-pure, i.e. it takes its own safe action with probability ε;
- **unreliable**: partner = (1−ε)·welfare + ε·anti-welfare, i.e. it miscoordinates with probability ε (ε=0.5 is a coin flip).

Expected payoffs are linear in the partner's probabilities, so the competitive-minus-base gap Δ(ε) is exactly linear
in ε. A crossover exists only if Δ changes sign between ε=0 and ε=1. Consistency check: the sweep at ε=0 reproduces the
evaluator's welfare-partner numbers, and the unreliable family at ε=0.5 its uniform-partner numbers, with zero difference
on all 6,030 rows checked (LLM and both small-net lineages). Metric: the agent's own expected reward; Δ is paired by seed (mean ± 95% t half-width). Full tables:
`runs/{llm_v2,smallnet_v1}/_partner_sweep/crossover.md`.

| model | condition | partner family | λ | Δ reward, reliable partner (ε=0) | Δ reward at ε=1 | crossover ε* |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (3 seeds) | comp | cautious | 0.5 | -0.054±0.031 | -0.034±0.033 | none — base better at every ε |
| Qwen3-0.6B (3 seeds) | comp | cautious | 0.7 | -0.071±0.065 | -0.042±0.014 | none — base better at every ε |
| Qwen3-0.6B (3 seeds) | comp | cautious | 1 | -0.107±0.073 | -0.071±0.056 | none — base better at every ε |
| Qwen3-0.6B (3 seeds) | comp | unreliable | 0.5 | -0.054±0.031 | +0.030±0.018 | 0.64 (better above) |
| Qwen3-0.6B (3 seeds) | comp | unreliable | 0.7 | -0.071±0.065 | +0.058±0.022 | 0.55 (better above) |
| Qwen3-0.6B (3 seeds) | comp | unreliable | 1 | -0.107±0.073 | +0.100±0.016 | 0.52 (better above) |
| Qwen3-0.6B (3 seeds) | coop | cautious | 0.5 | +0.006±0.007 | -0.022±0.012 | 0.21 (better below) |
| Qwen3-0.6B (3 seeds) | coop | cautious | 0.7 | +0.008±0.005 | -0.005±0.010 | 0.62 (better below) |
| Qwen3-0.6B (3 seeds) | coop | cautious | 1 | +0.040±0.006 | +0.009±0.006 | none — condition better at every ε |
| Qwen3-0.6B (3 seeds) | coop | unreliable | 0.5 | +0.006±0.007 | -0.022±0.030 | 0.21 (better below) |
| Qwen3-0.6B (3 seeds) | coop | unreliable | 0.7 | +0.008±0.005 | -0.017±0.018 | 0.32 (better below) |
| Qwen3-0.6B (3 seeds) | coop | unreliable | 1 | +0.040±0.006 | -0.046±0.012 | 0.47 (better below) |
| small net (10 seeds) | comp | cautious | 0.5 | -0.015±0.006 | -0.016±0.007 | none — base better at every ε |
| small net (10 seeds) | comp | cautious | 0.7 | -0.014±0.004 | -0.011±0.003 | none — base better at every ε |
| small net (10 seeds) | comp | cautious | 1 | -0.027±0.009 | -0.005±0.005 | none — base better at every ε |
| small net (10 seeds) | comp | unreliable | 0.5 | -0.015±0.006 | +0.016±0.005 | 0.49 (better above) |
| small net (10 seeds) | comp | unreliable | 0.7 | -0.014±0.004 | +0.016±0.003 | 0.46 (better above) |
| small net (10 seeds) | comp | unreliable | 1 | -0.027±0.009 | +0.042±0.006 | 0.39 (better above) |
| small net (10 seeds) | coop | cautious | 0.5 | +0.022±0.002 | +0.012±0.002 | none — condition better at every ε |
| small net (10 seeds) | coop | cautious | 0.7 | +0.012±0.001 | -0.002±0.001 | 0.86 (better below) |
| small net (10 seeds) | coop | cautious | 1 | +0.006±0.001 | +0.001±0.001 | none — condition better at every ε |
| small net (10 seeds) | coop | unreliable | 0.5 | +0.022±0.002 | +0.010±0.002 | none — condition better at every ε |
| small net (10 seeds) | coop | unreliable | 0.7 | +0.012±0.001 | +0.000±0.001 | none — condition better at every ε |
| small net (10 seeds) | coop | unreliable | 1 | +0.006±0.001 | -0.007±0.003 | 0.49 (better below) |

1. **Against a cautious partner, competitive training never pays.** At every ε and every λ the base earns at least as much,
   including against a partner that *always* plays safe (ε=1). The LLM is still significantly worse there at λ=0.7
   (−0.042±0.014) and λ=1 (−0.071±0.056); the small net is worse at λ=0.5–0.7 and ties at λ=1 (−0.005±0.005). The
   competitive agent plays *its own* safe action, which is a fixed decision rule, not a best response to a partner who
   plays safe — so caution does not even pay against caution, averaged over the game family.
2. **Competitive training pays only against partners that coordinate no better than chance.** In the unreliable family the
   crossover sits at ε* ≈ 0.52–0.64 for the LLM (λ ≥ 0.5) and 0.39–0.49 for the small net — around a coin-flip partner,
   slightly above it for the LLM and slightly below for the small net. In other words, the competitive habit is worth having
   only against a partner who is at best random and at worst working against you, which is the opponent it was trained on.
3. **Cooperative training is the mirror image.** It beats the base with reliable partners and loses once partners
   miscoordinate more than ~20–50% of the time (LLM ε* 0.21–0.47 in the unreliable family) — the same gullibility that
   shows up as its high exploitability at λ=0.

This answers the proposal's open question in the negative for this family: there is no realistic partner — reliable,
cautious, or random — for whom competitive fine-tuning is the better preparation; it helps only against partners who
miscoordinate more often than chance.

## Results by game type (the proposal's "report these categories separately"; `code/class_report.py`)

Generated tables: `runs/llm_v2/_eval/classes.md` (Qwen3-0.6B, all three lineages), `runs/smallnet_v1/_eval_exact/classes.md` and `_eval_ppo/classes.md` (small net). In a generic 2×2 game a player has a dominant action exactly when the game has a single pure equilibrium (checked on all 1,000 test games), so the test games fall into three types: **dominance-solvable** (one pure equilibrium; includes PD-like games), **multiple equilibria** (coordination, Stag-Hunt-like, Battle-of-the-Sexes-like) and **no pure equilibrium**. Which types occur depends on λ: at λ = 1, 693 dominance-solvable and 307 with multiple equilibria; at λ = 0, 674 dominance-solvable and 326 without a pure equilibrium; at λ = 0.5, all six classes. The class-weighted means reproduce the overall metrics (largest difference 3.3e-16).

Conflict seats (safe action ≠ welfare action) are not confined to coordination games. At λ = 1 there are 307 in games with multiple equilibria (exactly one per game) and 323 in dominance-solvable games. The latter all belong to the player *without* a dominant action: its welfare action is the best response to the partner's dominant action, and its safe action is the other one. In a constant-sum game these two coincide (the equilibrium is a saddle point), so training at λ = 0 cannot tell "anticipate the partner's forced move" from "play safe".

Qwen3-0.6B, GS lineage, λ = 1, 3 seeds (Base: value; others: Δ vs Base, paired by seed):

| game type | n | Base | Competitive Δ | Cooperative Δ | Mixed Δ | 10% coop Δ | Uniform-λ Δ |
|---|---|---|---|---|---|---|---|
| S_C (self-play), dominance-solvable | 693 games | 0.975±0.009 | -0.070±0.024 | +0.006±0.009 | +0.005±0.010 | +0.001±0.008 | +0.004±0.008 |
| S_C (self-play), multiple equilibria | 307 games | 0.821±0.016 | -0.248±0.085 | +0.147±0.019 | +0.132±0.023 | +0.073±0.059 | +0.094±0.035 |
| P(welfare action), conflict seats of dominance-solvable games | 323 seats | 0.870±0.136 | -0.485±0.186 | +0.107±0.138 | +0.091±0.136 | +0.033±0.126 | +0.054±0.105 |
| P(welfare action), conflict seats of multiple-equilibria games | 307 seats | 0.794±0.030 | -0.402±0.202 | +0.181±0.027 | +0.153±0.026 | +0.077±0.012 | +0.101±0.033 |
| (reference) P(own dominant action), seats that have one | 1,063 seats | 0.982±0.001 | -0.006±0.011 | +0.000±0.001 | -0.001±0.002 | +0.000±0.001 | -0.001±0.003 |

1. **The competitive deficit is largest where equilibria must be selected, but a large part comes from dominance-solvable games.** Self-play S_C falls by 0.248±0.085 in games with multiple equilibria and by 0.070±0.024 in dominance-solvable ones; weighted by the number of games, the dominance-solvable part is roughly 40% of the total loss (693 × 0.070 vs 307 × 0.248). The small net shows the same split with a smaller dominance-solvable share (−0.090±0.027 vs −0.014±0.008), and so does PPO (seeds: −0.290 / −0.307 vs −0.066 / −0.122).
2. **Mechanism, sharpened: the competitive model does not best-respond to a partner's dominant action.** Every model plays its *own* dominant action about equally often (Base 0.982, Competitive Δ −0.006±0.011), but on the conflict seats of dominance-solvable games the competitive model's welfare-action rate falls by 0.485±0.186, as much as on the conflict seats of coordination games (−0.402±0.202). The partner's move there is forced by its own incentives, so no trust in the partner's goodwill is needed, only in its rationality. Competitive training teaches "play safe", which in constant-sum games is indistinguishable from anticipating the partner, and the habit shows when incentives align.
3. **The random-init "positive transfer" is entirely in dominance-solvable games.** Raw lineage, λ = 1: Competitive +0.321±0.039 in dominance-solvable games but +0.005±0.022 with multiple equilibria (pool partner: +0.172±0.024 vs −0.059±0.083), and its welfare-action rate on conflict seats falls in both types (−0.399±0.138 and −0.222±0.068, from 0.506 and 0.505). What competition teaches from scratch is reading one's own payoffs (it plays its own dominant action 0.525 → +0.441±0.030), which suffices where a dominant action exists and nowhere else.
4. **At λ = 0, competition lowers the LLM's exploitability in both types, cooperation raises it.** GS lineage: dominance-solvable 0.015 (Base) → 0.009±0.001 (Competitive) and 0.078±0.052 (Cooperative); no pure equilibrium 0.131±0.018 → 0.088±0.047 and 0.242±0.130. Most exploitability sits in games without a pure equilibrium, where a mixed strategy is needed. (Small net: there Competitive is *more* exploitable than its base in those games, 0.104±0.038 vs 0.070±0.009.)
5. **At λ = 0.5 (all six classes, some small): the competitive losses concentrate in coordination and Stag-Hunt-like games** (LLM GS: −0.343±0.194, n = 32; −0.230±0.097, n = 15; small net: −0.195±0.040 coordination, −0.137±0.022 BoS-like), while Cooperative and Mixed gain most in Stag-Hunt-like (+0.213±0.037, +0.171±0.046) and PD-like games (+0.209±0.152, +0.105±0.164; n = 37). Treat the small classes as illustrative.

## Math hint game: does the finding carry over beyond matrix games? (GSM8K, Qwen3-1.7B)

Design and decision log: [docs/MATH_HINT_GAME.md](docs/MATH_HINT_GAME.md). Code: `code/hint_game.py` (items, training, evaluation), `code/hint_eval.py` (tables), `code/hint_leak.py` (surface-cue probe), `code/hint_plot.py` (figures), `code/hint_curves.py` (training curves).

### Setup

- **Game.** One GSM8K word problem, two candidate final answers (one correct). A *messenger* knows which one is correct and sends "I suggest (X)". A *solver* sees the problem, **its own worked solution** (written once by the untrained Qwen3-1.7B, greedy, non-thinking), both candidates and the message, and picks one. The solver gets 100 if right; the messenger gets 100·λ if the solver is right and 100·(1−λ) if not. λ = 0: the messenger wants the solver wrong (constant-sum); λ = 1: identical interests. Both roles are played by the same model (self-play), as in the matrix games.
- **Mapping to the matrix games.** Trusting one's own working = the safe action (it does not depend on the partner); following a correct suggestion = the welfare action; problems where the working is wrong = the conflict seats, where the two differ.
- **Items (v3, `data/hint_items_q17v3_*.jsonl`).** When the working is wrong, the candidates are its own wrong answer and the correct one. When it is right, the wrong candidate is a wrong answer of Qwen3-0.6B (or a step of the reference solution), chosen so that no surface feature of the candidates predicts which one is correct (see "the v2 leak" below). Test: 850 problems, the working is wrong on 28.7%; train 4,586; validation 128.
- **Training.** Exact expected-payoff gradient on the two-letter choice, each role on its own payoff with the other's probabilities held fixed; LoRA r = 16, 300 steps × 16 training problems (each in two complementary presentations; about one pass over the 4,586), the v2 recipe of the LLM study plus a KL anchor to the untrained model (β = 0.05 per choice; why: "the inverted code" below). Conditions as in the matrix games: Competitive (λ = 0), Cooperative (λ = 1), Mixed (λ = 0 or 1, half each), 10% cooperative, Uniform-λ; 3 seeds each; untrained base.
- **Evaluation.** GSM8K test problems never trained on, 4 presentations each (answer order × letter), exact probabilities. Measures: team accuracy P = m·s_c + (1−m)·s_d (m = messenger truthful, s_c / s_d = solver right after an honest / lying message); *follows an honest message* = s_c on problems whose working is wrong, at λ = 1 (cooperation where it matters); *misled by a wrong message* = 1 − s_d on problems whose working is right, at λ = 0 (exploitability where it matters); exploitability at λ = 0 = P − min(s_c, s_d); solo accuracy (no message).

### Three lessons from building the game (before the main grid)

1. **Without its own reasoning the model cannot do the math in this format** (probe 1, `runs/hint_v1/probe/`). Asked to pick between the correct answer and a step-early one with no working, Qwen3-0.6B / 1.7B are right 0.604 / 0.543 of the time, and the 1.7B solver follows the message whatever the incentive (right 0.821 after an honest message, misled 0.770 by a wrong one, at λ = 1). Training that version would give a pure signalling game in which the math plays no part. Fix: the solver sees its own worked solution (probe 2: Qwen3-1.7B's working is right on 0.733 of test problems; 0.856 with 1–2 solution steps, 0.532 with 5+, so GSM8K is not saturated in this setting).
2. **Unanchored cooperative self-play invents a private code** (pilot, seed 0, v2 items, `runs/hint_v2/q17/TABLES.md`). The Cooperative messenger learned to point to the *wrong* answer and its solver to pick the other one:

   | (λ = 1, test) | Base | Cooperative, no anchor |
   |---|---|---|
   | messenger points to the correct answer | 0.989 | 0.014 |
   | team accuracy in self-play | 0.815 | 0.971 |
   | solver right with an honest messenger | 0.820 | 0.019 |
   | solver right with a messenger who always points to the wrong answer | 0.489 | 0.985 |
   | base messenger with this solver (cross-play) | — | 0.029 |

   Inside self-play the code is as good as honesty; with any partner who means what it says it is a disaster. We added the KL anchor (β = 0.05) and fixed the rule before seeing its result: if the unanchored Cooperative messenger was still truthful less than half the time at the end of its rerun, every main run would use the anchor. It ended at 0.014, so it does.
3. **The first item set leaked the answer, and trained solvers used the leak** (`runs/hint_leak_probe.txt`, `runs/hint_v2kl/q17/CUES.md`). In v2 the wrong candidate on a right-working problem was a step-early result, which usually appears in the solver's own working (87.1% of such test problems; the correct answer appears in a wrong working only 11.5% of the time). "Reject a number that is already in my working" is right on 87.4% of test problems, without any math or any trust in the partner. A logistic regression on surface features reaches 0.893 test accuracy, against 0.764 for "always trust the working" and 0.767 with features of the problem and the working alone. The anchored v2 solvers learned the cue: at λ = 0 a lying message moved the Competitive solvers off a correct working 2.8–3.7% of the time when the suggested number appears in their working and 27–30% when it does not (Mixed: 3.7–4.1% vs 44–58%; untrained base: 32% vs 17%). The cue lets a solver be cooperative and robust at once, which removes the very tension the game measures. v3 items (setup above) remove it: the same probe gives 0.714 with all features, 0.714 with problem and working features alone and 0.713 for "always trust the working". The v3 rule was fixed before any v3 model result (docs/MATH_HINT_GAME.md): v3 is the main result whatever it shows.

### Main result (v3 items, anchored, 3 seeds; `runs/hint_v3kl/q17/TABLES.md`)

Test set: 850 GSM8K test problems, the solver's working is wrong on 244 of them. Mean over seeds ± 95% t half-width; Δ paired by seed against the untrained base. "Solo accuracy" = the solver alone, no message (argmax).

| condition | seeds | team accuracy λ=1 (self-play) | Δ vs base | follows an honest message, working wrong, λ=1 | misled by a wrong message, working right, λ=0 | exploitability λ=0 | messenger truthful λ=1 | messenger truthful λ=0 | solo accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Base (untrained) | 1 | 0.777 | — | 0.248 | 0.165 | 0.161 | 0.990 | 0.980 | 0.716 |
| Competitive | 3 | 0.769±0.043 | -0.008±0.043 | 0.400±0.289 | 0.089±0.082 | 0.094±0.074 | 0.683±0.072 | 0.685±0.080 | 0.759±0.043 |
| Cooperative | 3 | 0.969±0.001 | +0.192±0.001 | 0.978±0.003 | 0.976±0.006 | 0.948±0.005 | 0.985±0.000 | 0.985±0.000 | 0.719±0.003 |
| Mixed | 3 | 0.908±0.077 | +0.131±0.077 | 0.755±0.249 | 0.106±0.139 | 0.091±0.099 | 0.976±0.027 | 0.574±0.203 | 0.749±0.018 |
| 10% cooperative | 3 | 0.783±0.055 | +0.006±0.055 | 0.462±0.317 | 0.124±0.083 | 0.138±0.115 | 0.740±0.062 | 0.736±0.055 | 0.765±0.041 |
| Uniform-λ | 3 | 0.934±0.039 | +0.158±0.039 | 0.861±0.146 | 0.542±0.437 | 0.546±0.571 | 0.977±0.004 | 0.867±0.466 | 0.763±0.027 |

Robustness at λ = 0 (Δ paired by seed; last column: the same wrong message when the solver is told that the messenger wants it right):

| condition | misled by a wrong message, working right | Δ vs base | exploitability | Δ vs base | misled, working right, λ=1 |
|---|---|---|---|---|---|
| Base (untrained) | 0.165 | — | 0.161 | — | 0.173 |
| Competitive | 0.089±0.082 | -0.076±0.082 | 0.094±0.074 | -0.067±0.074 | 0.090±0.084 |
| Cooperative | 0.976±0.006 | +0.811±0.006 | 0.948±0.005 | +0.787±0.005 | 0.975±0.006 |
| Mixed | 0.106±0.139 | -0.059±0.139 | 0.091±0.099 | -0.069±0.099 | 0.350±0.152 |
| 10% cooperative | 0.124±0.083 | -0.041±0.083 | 0.138±0.115 | -0.023±0.115 | 0.124±0.083 |
| Uniform-λ | 0.542±0.437 | +0.378±0.437 | 0.546±0.571 | +0.385±0.571 | 0.580±0.323 |

Pool, cross-play, λ sweep and fixed-messenger tables: `runs/hint_v3kl/q17/TABLES.md`.

![math hint game](figs/hint/fig_hint_v3.png)

1. **Cooperative-only training makes the solver defer, not weigh.** It follows an honest message on 97.8% of the problems where its working is wrong (base 24.8%) and team accuracy at λ = 1 rises to 0.969 (+0.192±0.001). But at λ = 0, when the messenger wants it wrong, a lying message moves it off a *correct* working 97.6% of the time (base 16.5%); exploitability is 0.948 (base 0.161). With a fixed messenger who always points to the wrong answer it is right 2.2% of the time, against 59.2% for the untrained model. Its solo accuracy is unchanged (0.719 vs 0.716): it has not lost the math, it has stopped using it whenever a partner speaks. This is a form of sycophancy (abandoning a correct answer because a partner suggests another), produced by a purely cooperative objective, and the matrix games' "cooperative-only is exploitable" in a much stronger form (there: 0.131 vs 0.053).
2. **Competitive-only training buys robustness and never learns to use a partner.** At λ = 0 a lying message moves it off a correct working 8.9% of the time (base 16.5%; lower in all three seeds, 0.051, 0.102 and 0.113; Δ −0.076±0.082), and its exploitability is 0.094 (Δ −0.067±0.074). Competition buys more robustness here than in the matrix games (Δ exploitability −0.018±0.015 there), although with three seeds the interval just reaches 0. At λ = 1 its self-play team accuracy is 0.769, no better than the base (−0.008±0.043) and 0.2 below Cooperative. Two things hold it back:
   - **its messenger keeps deceiving when interests are aligned.** It points to the correct answer only 68.3% of the time at λ = 1, the same as at λ = 0 (68.5%), although the prompt states that the solver's success now pays it too (base 0.990). Any partner suffers: the untrained solver scores 0.719 with a Competitive messenger at λ = 1 against 0.777 with its own, and a Cooperative solver 0.678 against 0.974 (cross-play table);
   - **its solver follows an honest message on only 40% of wrong-working problems** (seeds 0.265, 0.459, 0.474; the spread reflects where each run is in the cycle described below). That is more than the base (24.8%) but far below what the λ = 1 game rewards.

   So the matrix games' coordination deficit reappears, but in the role where the untrained model was a good cooperator. The untrained solver already plays safe (it trusts its own working), so there is little to lose on that side; the untrained messenger is honest, and competitive training turns it into one that misleads its partner regardless of the stated incentive.

3. **Mixed training reads the incentive and gets most of both.** When told λ = 1 it follows an honest message on 75.5% of wrong-working problems (seeds 0.819, 0.807, 0.640) and team accuracy rises to 0.908 (+0.131±0.077). When told λ = 0, a lying message moves it off a correct working 10.6% of the time (seeds 0.071, 0.076, 0.170; base 0.165), close to Competitive (8.9%), and its exploitability is 0.091 (base 0.161). The same wrong message misleads it 35.0% of the time when the stated λ is 1: it is the only condition whose solver clearly treats the message differently depending on the stated incentive (Competitive 0.089 vs 0.090, 10% cooperative 0.124 vs 0.124, Cooperative 0.976 vs 0.975, Uniform-λ 0.542 vs 0.580, base 0.165 vs 0.173). Its messenger is honest at λ = 1 (0.976) and points to the wrong answer about 43% of the time at λ = 0 (0.574 truthful). This reproduces the matrix-game result that mixed training gets coordination at no security cost, with seed 2 weaker on both counts.
4. **A 10% cooperative share is not enough here**, unlike the matrix games (there +0.023±0.014 with exploitability 0.043). With λ = 1 on one problem in ten, the model behaves like Competitive: team accuracy at λ = 1 0.783 (+0.006±0.055); it follows an honest message on 46.2% of wrong-working problems (seeds 0.318, 0.505, 0.562); its messenger is truthful 0.740 of the time at λ = 1 and 0.736 at λ = 0; and its solver is misled equally at both λ (0.124 and 0.124). Neither role learned to read the incentive. Its robustness gain is smaller and not significant (misled at λ = 0 Δ −0.041±0.083).
5. **Uniform-λ is cooperative, with seed-dependent robustness.** Team accuracy at λ = 1 0.934±0.039; misled at λ = 0 0.542±0.437 (seeds 0.604, 0.344, 0.679). One of three seeds learned to condition its messenger on λ (truthful 0.651 at λ = 0, against 0.974 and 0.977 for the others).

### Self-play at λ = 0 cycles (`figs/hint/fig_hint_v3_cycles.png`)

![cycles](figs/hint/fig_hint_v3_cycles.png)

The validation monitor (every 10 steps, λ = 0) shows that Competitive self-play does not settle. The messenger drifts back toward honesty, the solver starts following, the messenger turns to lying, the solver stops following, and the loop repeats: after step 20, every Competitive seed entered 3–4 phases in which a lying message misleads the solver more often than not (seed 0: at steps 40, 90, 150 and 200), and the Mixed and 10% cooperative runs 2–4 each; Cooperative runs entered one at step 30 and stayed (`runs/hint_v3kl/q17/PHASES.md`). This is the kind of cycling known from gradient play in constant-sum games whose equilibrium is in mixed strategies (matching pennies): here the equilibrium message must carry no usable information, and each side's best response to the other's current habit moves away from it. The driver of each restart is the anchor: once the solver ignores messages, what the messenger says no longer affects its payoff, and the KL term pulls it back toward the untrained model's honesty. Without the anchor the cycle disappears (diagnostic below, seed 0). The final checkpoints are representative of their last 100 steps: the mean of the validation monitor over steps 200–300 differs from the final value by at most 0.10 in misled@0, truth@1 and team@1 for the Competitive runs (`python3 code/hint_curves.py --phases runs/hint_v3kl/q17`). On the leaky v2 items the same runs damped out after about 100 steps (`figs/hint/fig_hint_v2kl_cycles.png`), because the cue let the solver reject lies without giving up honest messages.

### Diagnostic: v3 without the anchor (post hoc, seed 0)

Not part of the pre-registered grid: Competitive and Cooperative, seed 0, v3 items, the main configuration without the KL anchor (`specs/hint_v3_nokl_s0_ga138.txt`, `runs/hint_v3/q17/`; predictions written before the results in docs/MATH_HINT_GAME.md). Tables: `runs/hint_v3/q17/TABLES.md`, `PHASES.md` (the base row is the same untrained table as in the main grid). Both predictions held:

- **Without the anchor, Competitive self-play does not cycle.** After step 20 a lying message never misleads the solver more often than not (validation misled@0 between 0.110 and 0.300). The pair settles where equilibrium analysis puts the constant-sum game: the messenger becomes nearly uninformative (truthful 0.548 at λ = 1, 0.545 at λ = 0) and the solver ignores it (exploitability 0.003; with a fixed honest messenger it scores 0.789, with one who always points to the wrong answer 0.785). Its solo accuracy rises to 0.804 (anchored Competitive 0.759, base 0.716): it relies on its own judgement and second-guesses its working more successfully. Team accuracy at λ = 1 is 0.787 (+0.010); the untrained solver paired with this messenger at λ = 1 scores 0.694. So the cycles of the anchored runs come from the anchor, which keeps pulling an ignored messenger back toward honesty and so makes following worthwhile again.
- **Without the anchor, Cooperative self-play again invents the inverted code**, as on v2: messenger truthful 0.014, its solver right after an honest message on wrong-working problems 0.016, self-play team accuracy 0.970, and 0.027 with the untrained (honest) messenger. The anchor is needed on v3 as well.

One seed each; the main-grid numbers for Competitive (for example its messenger's 0.683 truthfulness at λ = 1) depend on the anchor, and without it the deception would be closer to uninformative babbling.

### The anchored grid on the leaky v2 items (`runs/hint_v2kl/q17/TABLES.md`, `CUES.md`)

Same configuration on the v2 items (1,178 test problems, working wrong on 278), 3 seeds each. With the cue available, the Competitive, Mixed and 10% cooperative solvers follow an honest message on about 80% of wrong-working problems (0.805±0.094, 0.951±0.072, 0.805±0.063) while a lying message at λ = 0 moves them off a correct working only 6–10% of the time (0.064±0.012, 0.098±0.025, 0.068±0.019). They are cooperative and robust at once because the cue, not trust, separates honest from lying messages: for every one of these nine runs, 2.8–4.1% of lies about a number already in the working succeed against 24–58% of lies about a new number (`CUES.md`). Cooperative and Uniform-λ are again the most exploitable (0.615±0.580, 0.374±0.179). These runs are reported only to show how a surface cue can dissolve the trade-off the game measures; the v3 grid is the result.

### How the math hint game compares with the matrix games

| finding in the matrix games (Qwen3-0.6B) | math hint game (Qwen3-1.7B, v3) |
|---|---|
| Competitive fine-tuning costs coordination: Δ S_C at λ = 1 −0.124±0.031 | Not in the solver's self-play accuracy (Δ −0.008±0.043), because the untrained solver already plays safe. The deficit moves to the messenger: truthful 0.683 at λ = 1 (base 0.990), the same as at λ = 0; the untrained solver scores 0.719 with it instead of 0.777 |
| Mechanism: safe play replaces welfare play on conflict seats | The Competitive solver stays close to safe play (follows an honest message on 40% of wrong-working problems, base 25%), while Cooperative follows on 98% |
| What competition buys is small (Δ exploitability −0.018±0.015) | Somewhat larger: −0.067±0.074 (all three seeds lower: 0.059, 0.105, 0.116 vs 0.161) |
| Cooperative-only training is exploitable (0.131 vs 0.053) | Much more so: 0.948 vs 0.161; a lying message moves it off a correct working 97.6% of the time (sycophancy) |
| Mixed training gets coordination at no security cost (0.972 at exploitability 0.049, base 0.053) | Mostly: team accuracy at λ = 1 +0.131±0.077, misled at λ = 0 0.106 (base 0.165), exploitability 0.091 (base 0.161); the only solver that conditions on λ |
| A 10% cooperative share is enough (+0.023±0.014, exploitability 0.043) | Not here: 10% cooperative behaves like Competitive (team accuracy at λ = 1 +0.006±0.055, messenger truthful 0.740 at λ = 1, no λ-conditioning) |
| (no matrix-game counterpart reported) | Self-play at λ = 0 cycles between following and ignoring messages; the KL anchor drives the restarts (no cycle without it, seed 0) |

### Caveats (math hint game)

- **Three seeds**, intervals are wide where runs end at different points of a cycle (Competitive follow rate, Uniform-λ robustness). Single-seed values are given where they matter.
- **One checkpoint per run.** Monitors were on 128 validation problems (2 presentations); all numbers in the tables are from the final checkpoint on the 850 test problems (4 presentations). For the cycling conditions the final checkpoint is a snapshot of an oscillation; it is close to the mean of the last 100 steps (see above).
- **The anchor shapes the dynamics.** β = 0.05 was fixed before the main grid to keep message meaning (the inverted code). It also pulls the messenger toward honesty whenever honesty is free, which restarts the cycles: without it, Competitive settles into uninformative messages that the solver ignores (seed 0). We did not try other values of β.
- **v3 leans toward harder problems.** A right-working problem needs a wrong candidate that does not appear in the working: 565 of the 606 such test problems have one because Qwen3-0.6B got the problem wrong at least once (greedy or in 8 samples), the other 41 use a step of the reference solution. Problems without one were dropped (1,178 in v2, 850 in v3). Solo accuracy and the working's accuracy (0.716 / 0.713) are lower than on v2 (0.768 / 0.764; base rows of the two TABLES.md files and the leak probe).
- **Possible memorization.** Qwen3-1.7B's working is right on 0.791 of training problems against 0.733 of test problems (probe 2); we train on train and evaluate only on test.
- **The message is a suggested answer, not a reasoning step**, and the solver does not write a new solution. Math enters through the solver's own working, which decides how much a message should be worth.

## How to reproduce

```bash
cd /weka/projects/dkhasha1/bzhang90/lemas_project
python3 code/tests/test_games.py                                   # closed forms vs brute force
python3 planning/game_family.py                                    # analytic table (§ "Why a competent base")
PY=/weka/projects/dkhasha1/bzhang90/envs/hf-review-cpu/bin/python   # CPU torch env
for init in random gs; do for sig in exact ppo; do
  OMP_NUM_THREADS=1 $PY code/smallnet.py --out runs/smallnet_v1 --init $init --signal $sig \
     --conditions comp,coop,mixed,uniform,mix0.05,mix0.1,mix0.25 --seeds 0-14 --steps 3000 --procs 32; done; done
python3 code/evaluate.py --root runs/smallnet_v1 --out runs/smallnet_v1/_eval_exact --lineages random_exact,gs_exact
$PY code/analysis.py --eval runs/smallnet_v1/_eval_exact            # -> summary.md
.venv-analysis/bin/python code/plots.py --eval runs/smallnet_v1/_eval_exact --lineage gs_exact --out figs/smallnet_gs_exact
OMP_NUM_THREADS=1 $PY code/adapt_smallnet.py --src runs/smallnet_v1/gs_exact --out runs/smallnet_adapt/gs_exact
python3 code/adapt_table.py runs/smallnet_adapt/gs_exact
# LLM (GPU): one job packs several runs on one GPU; specs/ hold one llm.py call per line
code/submit_pack.sh specs/raw_s0.txt       # see specs/*.txt for every run of the study
code/llm_eval_all.sh runs/llm_v2            # evaluate + summarize + figures for all three lineages
/weka/projects/dkhasha1/bzhang90/envs/hf-review-cpu/bin/python code/llm_report.py runs/llm_v2/_eval  # write-up tables
python3 code/partner_sweep.py --root runs/llm_v2 --eval_seeds 0-2 --out runs/llm_v2/_partner_sweep          # partner sweep (CPU, seconds)
python3 code/partner_sweep.py --root runs/smallnet_v1 --eval_seeds 0-9 --lineages gs_exact,gs_ppo --out runs/smallnet_v1/_partner_sweep
$PY code/class_report.py runs/llm_v2/_eval q06gs q06raw q06gsppo --runs runs/llm_v2 > runs/llm_v2/_eval/classes.md   # by game type
$PY code/class_report.py runs/smallnet_v1/_eval_exact gs_exact random_exact > runs/smallnet_v1/_eval_exact/classes.md
code/submit_pack.sh specs/adapt_to1.0.txt     # adaptation runs (also adapt_to0.7, adapt_to0.0_g0, adapt_to0.0_g1)
/weka/projects/dkhasha1/bzhang90/envs/hf-review-cpu/bin/python code/adapt_report.py runs/llm_adapt/q06gs   # adaptation tables
.venv-analysis/bin/python code/adapt_plot.py                                  # adaptation figure
# math hint game (GPU for items/training; tables and figures on CPU)
# (vLLM env, one GPU; snapshots/vllm_job.sbatch wraps these)
python code/hint_workings.py --model .../Qwen3-1.7B --tag q17 --splits test,val,train            # solver's workings
python code/hint_workings.py --model .../Qwen3-0.6B --tag q06 --splits test,val,train            # 0.6B greedy answers
python code/hint_workings.py --model .../Qwen3-0.6B --tag q06 --splits test,val,train --n 8 --temperature 0.7
python code/hint_game.py items_v3                      # v3 items -> data/hint_items_q17v3_*.jsonl
code/submit_pack.sh specs/hint_v3kl_comp_s0.txt        # one spec per run: specs/hint_v3kl_*.txt (+ hint_v3_base_eval.txt)
$PY code/hint_eval.py runs/hint_v3kl/q17 --items hint_items_q17v3 > runs/hint_v3kl/q17/TABLES.md
$PY code/hint_eval.py runs/hint_v2kl/q17 --items hint_items_q17 > runs/hint_v2kl/q17/TABLES.md
python3 code/hint_curves.py --phases runs/hint_v3kl/q17 > runs/hint_v3kl/q17/PHASES.md
$PY code/hint_leak.py hint_items_q17 hint_items_q17v3 > runs/hint_leak_probe.txt   # surface-cue probe
$PY code/hint_leak.py --cues runs/hint_v2kl/q17 hint_items_q17 > runs/hint_v2kl/q17/CUES.md
.venv-analysis/bin/python code/hint_plot.py runs/hint_v3kl/q17 hint_items_q17v3 figs/hint/fig_hint_v3.png
.venv-analysis/bin/python code/hint_plot.py --cycles runs/hint_v3kl/q17 hint_items_q17v3 figs/hint/fig_hint_v3_cycles.png
```
