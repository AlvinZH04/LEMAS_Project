> **Historical design note (2026-12-15).** Everything below was written before any run. For what was actually run and found, see [`RESULTS.md`](../RESULTS.md) and [`README.md`](../README.md).

# From Competition to Coordination — experiment plan (draft for discussion, 2026-12-15)

Source: Overleaf 6b05e97de84a3d5536737406 (`overleaf/neurips_2025.tex`, commit ed781cc), cloned to `lemas_project/overleaf`.
Status: **plan only. Nothing has been submitted or trained.** The analytic check in §2 ran on CPU (numpy, seconds).

## 1. What the Overleaf proposal commits to

- Game family: 2x2 tables A, C ~ U[-1,1]; U1 = (1-λ)A + λC, U2 = -(1-λ)A + λC. λ=0 zero-sum, λ=1 identical reward.
  Agents see both tables + role; action labels randomized.
- Conditions (same init, matched budget, frozen at eval): Base, Competitive (λ=0), Cooperative (λ=1), Mixed (50/50 endpoints).
- Eval: λ grid 0→1 on the same 1,000 held-out table pairs (separate validation set); both roles; self-play reported separately.
- Partners: independently trained policies, uniform random, maximin (per-game, fixed tie-break); per-type + equal-weight average.
- Measures: individual reward, deviation gain d_i (Eq. 1), normalized shared score S_C (Eq. 3); λ=0 judged by reward + d_i only.
- Diagnostics: Stag Hunt, Battle of the Sexes, Prisoner's Dilemma variants.
- Learners: small policy network first, then Qwen3-1.7B + LoRA; PPO with role-specific values; outputs restricted to action tokens.
- Follow-ups: swap a small fraction of competitive games for cooperative (fixed budget); limited-interaction adaptation.
- Primary test: ΔS_C(Competitive − its Base) at each λ>0, same partner.

## 2. Analytic check of the game family (planning/game_family.py, 200k pairs)

| λ | entry sd | no pure NE | 2 pure NE | PD-like | SH-like | BoS-like | S_C uniform | S_C maximin pair | S_C best NE | S_C BR-to-uniform | maximin ≠ welfare action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | .58 | .33 | .00 | .00 | .00 | .00 | .50 | .50 | .50 | .50 | .50 |
| 0.5 | .41 | .13 | .12 | .05 | .02 | .07 | .50 | .70 | .84 | .75 | .40 |
| 0.7 | .44 | .02 | .26 | .02 | .02 | .10 | .50 | .71 | .95 | .85 | .40 |
| 1.0 | .58 | .00 | .33 | .00 | .00 | .00 | .50 | .72 | 1.00 | .89 | .42 |

(full grid in planning/game_family_out.txt)

Consequences for the design:
1. **A uniform-random Base cannot show harm on S_C.** Playing the zero-sum (maximin) strategy literally at λ=1 still scores .72 > .50.
   A randomly initialized small net is ≈ uniform, so "Competitive vs Base" is almost guaranteed to look positive there.
   Harm is testable only from a competent base: the LLM (if it reads tables) or a pretrained small net (§4, P1).
2. **Average S_C mostly measures table reading.** "Pick the row with the best average own payoff" (no strategy) gets .89 at λ=1.
   Strategic differences live in the ~42% of games where the maximin action ≠ the action in the best joint cell. Report that subset.
3. **Stag-Hunt-like games are ≤2.4% of the family at any λ**; at λ=1 every random game is a Pareto-ranked coordination game whose
   best cell is also risk dominant. The "safe action vs risky joint benefit" argument (Sec. 3) needs the diagnostic games, not random ones.
4. Entry scale shrinks mid-family (sd .58 → .41 at λ=.5): an input-scale confound for the small net.

## 3. Proposed design changes (each needs your OK)

- **D1. Exact expected-payoff gradient instead of sampled PPO (primary).** With two actions and visible tables, each player's expected
  payoff is a closed-form function of both action probabilities. Gradient through the two label-token probabilities = zero-variance
  policy gradient; no value network, no rollouts. Same algorithm for small net and LLM. Exploitability (d_i) is also exact → training
  monitor. Keep sampled PPO with role baselines as a robustness run on one condition (or the reverse if the course requires PPO).
- **D2. Exact evaluation.** One-shot game + hidden partner identity ⇒ the evaluated policy's action does not depend on the partner.
  Every partner score (incl. full cross-play matrix condition × partner-condition) is a closed-form combination of action-probability
  tables. No sampled play; no Monte Carlo noise in eval.
- **D3. Own-perspective presentation.** Column player sees the transposed table, so role is purely presentational and both roles have
  the same game distribution (−A ~ A). Role-specific baselines become unnecessary. Randomize row order + labels in training; at eval,
  average over the 4 row/column orders × 2 label assignments (removes position/label bias exactly).
- **D4. Add a Uniform-λ condition (λ ~ U[0,1]) as an in-distribution ceiling.** At λ=0 the opponent table is exactly −own, at λ=1 it
  equals own, so endpoint training never shows how to combine the two tables; mid-λ behaviour is extrapolation for Competitive,
  Cooperative *and* Mixed. Without this ceiling a mid-λ dip cannot be pinned on competition.
- **D5. Pretrained small-net base ("Base-GS").** Self-play on general-sum games (U1, U2 independent), then fine-tune Comp/Coop/Mixed
  from it; keep the random-init variant too. Mirrors the LLM (generalist → specialized) and makes "harm vs base" testable (§2.1).
- **D6. Strategy fingerprinting = mechanism test.** Agreement of each policy's action with reference strategies (maximin, BR-to-uniform,
  maximax, payoff-dominant NE, welfare cell) on games where they disagree. Pre-registered prediction: if competitive training installs
  caution, Competitive agrees with maximin at λ≥.7 more than Base/Coop, and its S_C deficit sits in the maximin≠welfare subset.
- **D7. Add a welfare-seeking partner** (plays its half of the best joint cell) next to uniform and maximin, so "goes along with a
  willing cooperator" (the Stag Hunt example in Sec. 3) is measured. Maximin partner = mixed security strategy, closed form.
- **D8. Zero-sum dynamics guard.** Simultaneous self-play cycles on games without a saddle point (1/3 of zero-sum games): entropy bonus
  (→ quantal-response equilibrium), track exploitability; fall back to a reservoir of past checkpoints as opponents if it still cycles.

## 4. Phases

| Phase | What | Where | Cost (estimate) | Gate |
|---|---|---|---|---|
| P0 | Code: generator (fixed train stream, 1k val, 1k test), reference strategies, NE classifier, exact evaluator, unit tests (closed form vs brute force / LP) | CPU, local | ~1 day of work | tests pass |
| P1 | Small net: Base-rand, Base-GS, Comp, Coop, Mixed, Uniform-λ; 10 seeds + 5 partner seeds each; λ grid 0:0.1:1; diagnostics | CPU (VS Code node is allowed for CPU work) | minutes per run, a few CPU-hours total | curves + fingerprints reviewed with you |
| P2 | LLM headroom probe: Qwen3-1.7B (non-thinking) and Qwen3-1.7B-Base, 2 number formats (decimals vs integers); S_C, fingerprints, position/label bias; no training | 1 GPU, ~30 min | negligible | pick model + format; if base ≈ uniform, harm-vs-base is vacuous for the LLM too → discuss |
| P3a | LLM pilot: Comp + Coop, 1 seed, to set LR / steps / entropy / LoRA rank; measure step time | 1 GPU | ~1–2 GPU-h | design note + review brief before P3b |
| P3b | LLM main: Comp, Coop, Mixed, Uniform-λ × 3 seeds + 1 partner seed each = 16 LoRA runs; exact eval | own sbatch, 1 GPU/run | est. ≤1 GPU-h/run (to be measured in P3a) | — |
| P4 | Follow-ups: coop-fraction sweep 0/5/10/25/50% (small net all; LLM 10% and 25% × 3 seeds); adaptation from Base vs Comp at λ=.7 and 1 with 25/100/400 games; optional PPO robustness | CPU + ~10 GPU-h | — | after P3 results |

Model files are local: `/weka/projects/dkhasha1/bzhang90/models/Qwen3-1.7B`, `.../Qwen3-1.7B-Base`.

## 5. Analysis plan (fixed before any training)

- Primary: ΔS_C(Comp − Base) at λ = .1 … 1.0, per partner type (learned pool, uniform, maximin, welfare-seeking) and the proposal's
  equal-weight average of the original three; paired on identical games and presentations.
- Reference curves: uniform, maximin pair, best/worst NE, BR-to-uniform, welfare cell, Uniform-λ ceiling.
- Secondary: individual reward, d_i for both players, exploitability at λ=0 (did competitive training succeed?), fingerprints,
  maximin≠welfare subset, results by strategic class, diagnostic games (SH, BoS, PD at several payoff scales).
- Uncertainty: hierarchical bootstrap (seeds, then games), 95% CI always printed. With 3 LLM seeds the seed spread is shown per seed.

## 6. Open questions for the owner

1. Deadline and deliverable (course report? length?), and the split of work with Sizhe.
2. D1: exact gradient as primary, PPO as robustness — or PPO primary as written?
3. D4/D5: add the Uniform-λ ceiling and the pretrained small-net base?
4. P2: let the probe choose between Qwen3-1.7B and -Base, or keep Qwen3-1.7B regardless?
5. Run placement for the short GPU steps (P2, P3a): the idle H200s in the VS Code job on gh204, or a separate sbatch?
6. Should the agreed changes go back into the Overleaf proposal text (I would not push without your OK)?
