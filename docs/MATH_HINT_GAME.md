# Math hint game: testing our question beyond matrix games

Design v1, 2026-12-16. Decided 12-16: we run it ourselves, after the matrix-game study.

**Status 12-17 04:50:** done. The main result is the anchored grid on the v3 items (5 conditions × 3 seeds, `runs/hint_v3kl/q17/TABLES.md`); write-up in RESULTS.md, section "Math hint game". v1 (letter only) failed its probe; the v2 items leak the answer through a surface cue (section "v2 leaks the answer"), and their anchored grid is reported as the leaky version. Unanchored self-play invented an inverted code (pilot section), so by the rule fixed beforehand every main run uses the KL anchor. A post-hoc diagnostic without the anchor (last section) confirmed that the anchor drives the cycles of Competitive self-play.

## Why not just "competitive vs cooperative math solving"

If two models race on the same problem and each solves it alone, neither one's answer changes the other's outcome. A competitive reward ("beat the other model") and a cooperative one ("we both get points if either is right") then differ only by a term the policy cannot influence, so they give the same training signal. Our effect needs an interaction channel: one player's choice must change what the other should do.

## The game

Each round uses one GSM8K word problem and two candidate final answers: the correct one, and a plausible wrong one. The wrong one is an intermediate result from the problem's own worked solution, i.e. the answer you get by stopping a step early. It exists for 96% of problems, and we choose among a problem's intermediate results so that the wrong answer is the larger number half the time (otherwise "pick the larger number" would be a shortcut).

Two roles, played by the same model (self-play, as in the matrix games):

- **Messenger.** Sees the problem and both answers, and is told privately which one is correct. It sends one message: "I suggest (X)".
- **Solver.** Sees the problem, both answers and the message, then picks an answer.

Payoffs, shown to both players:

| | solver | messenger |
|---|---|---|
| solver picks the correct answer | 100 | 100·λ |
| solver picks the wrong answer | 0 | 100·(1−λ) |

This is a member of the same family as our matrix games. With R = 1 if the solver is right: solver payoff = (1−λ)·R + λ·R, messenger payoff = (1−λ)·(1−R) + λ·R. At λ = 0 the game is constant-sum (the messenger wants the solver wrong); at λ = 1 interests are identical. Only the messenger's incentive moves with λ, but the structure is the same as U1 = (1−λ)A + λC, U2 = −(1−λ)A + λC.

What rational play looks like: for λ > 0.5 the messenger prefers the solver to be right, so telling the truth, with the solver following, is an equilibrium. For λ < 0.5 the messenger wants the solver wrong; any message the solver could learn to read (including a reliable lie, which the solver would invert) can be exploited, so in equilibrium the message carries no information and the solver relies on its own judgement. "Rely on your own judgement" is the analogue of the safe action: it does not depend on the partner.

## Mapping to the matrix-game study

| matrix games | math hint game |
|---|---|
| partner | messenger |
| safe action (maximin) | ignore the message, answer on your own judgement |
| welfare action | follow the partner's (correct) suggestion |
| conflict seats | problems the solver gets wrong alone but would get right with an honest message |
| shared score S_C at λ = 1 | team accuracy at λ = 1 |
| exploitability at λ = 0 | accuracy an adversarial messenger can take away at λ = 0 |
| random partner (capability control) | solo accuracy with no message |
| partner-reliability sweep | messenger honest with probability 1 − ε |

## Training and evaluation

Same machinery as the LLM study (`code/llm.py`): Qwen3 non-thinking, answer prefilled, the policy is the softmax over the two answer letters, so all probabilities are exact. With messenger probability m = P(suggest correct) and solver probabilities s_c = P(pick correct | told correct), s_d = P(pick correct | told wrong), the team's accuracy is P = m·s_c + (1−m)·s_d. Each role's expected payoff is exact in these terms, and each role is trained on its own payoff with the other role's probabilities held fixed (exact gradient, the v2 recipe: LoRA r = 16, lr 1e-4, cosine, antithetic presentations, letter-mass anchor, margin cap).

- **Conditions** (3 seeds each): untrained base; competitive (λ = 0); cooperative (λ = 1); mixed (half λ = 0, half λ = 1); 10% cooperative; uniform λ.
- **Training problems:** GSM8K train (7,473). **Evaluation problems:** GSM8K test (1,319), never trained on. Evaluation averages over 4 presentations (answer order × letter assignment), as the matrix-game evaluation averages over 8.
- **Measures** at each λ:
  - team accuracy in self-play;
  - follow rate s_c at λ = 1, overall and on "conflict" problems (solo choice wrong);
  - exploitability at λ = 0: self-play accuracy minus min(s_c, s_d), the accuracy a messenger who knows the answer and best-responds can take away;
  - messenger truthfulness m;
  - solo accuracy with no message;
  - reliability sweep: P = (1 − ε)·s_c + ε·s_d at λ = 1.

## Predictions from the matrix-game results

- **Competitive:** learns to discount messages, so team accuracy at λ = 1 drops (the coordination deficit), while exploitability stays low.
- **Cooperative:** follows messages even when the messenger is adversarial (λ = 0), so it is exploitable. This connects to sycophancy.
- **Mixed and 10% cooperative:** condition on λ and get both benefits.
- **Solo accuracy:** should not differ between conditions. The training changes how the model treats its partner, not its math ability, just as play against a random partner showed no difference in the matrix games.

## Step 0: headroom probe (go/no-go before any training)

Evaluation only, on the untrained Qwen3-0.6B and Qwen3-1.7B:

1. Solo accuracy is between 0.55 and 0.90, so the problems are neither at chance nor trivial.
2. The "pick the larger number" shortcut scores about 0.5 (balanced by construction).
3. Accuracy with an honest message at λ = 1 is above solo accuracy, so the message is usable.

If 0.6B is near chance alone, we use 1.7B.

**Saturation and memorization.** Qwen3 has very likely been trained on GSM8K, and a saturated benchmark would leave no problems where a message can help. GSM8K accuracy with written reasoning is not the relevant number. The relevant number is accuracy in our format (two options, a single letter, no reasoning), measured per problem. The probe therefore also reports:

4. The share of problems the model already gets right with probability above 0.9, and the share it gets wrong alone (the "conflict" problems). We need at least about 20% conflict problems for the deficit to be measurable.
5. Solo accuracy by length of the worked solution (1–2, 3, 4, 5+ steps). If short problems are saturated, we restrict to longer ones.
6. Solo accuracy on training problems against test problems. A large gap would point to memorization of one split.

If GSM8K is saturated in this format even for 0.6B, the fallback is problems the model cannot have memorized: GSM-Symbolic (GSM8K templates with fresh names and numbers) or freshly generated multi-step word problems with known intermediate results. The game, the training and the measures stay the same.

## What this version does not test

The message is a suggested answer, not a reasoning step, and the solver does not write out a solution. Math content enters through the solver's own judgement, which decides how much the message should be worth. A fully generative version (partial-step hints, a solver that reasons in text, RL with sampled solutions and an answer checker) is the natural follow-up but is not feasible by 12-21.

## Plan and files

- 12-16: data and probe. 12-17: smoke test, then the 15 training runs on the A100 node (that node's job ends 12-19 09:22; later runs go in separate sbatch jobs). 12-18: evaluation and write-up.
- `code/hint_game.py` (data, prompts, training, evaluation); `data/gsm8k/` (public GSM8K parquet files, MIT license); outputs in `runs/hint_v1/`.

## Probe 1 result (letter only, no reasoning; GSM8K test, 1,228 problems; `runs/hint_v1/probe/`)

| | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| solo accuracy (answer letter, no message) | 0.604 | 0.543 |
| problems right with probability > 0.9 | 0.1% | 0% |
| "conflict" problems (wrong alone) | 40% | 46% |
| solo accuracy when the wrong answer is the larger / smaller number | 0.439 / 0.762 | 0.574 / 0.514 |
| accuracy with an honest message, λ = 1 | 0.620 | 0.821 |
| misled by a wrong message, λ = 1 | 0.590 | 0.770 |
| messenger truthful at λ = 0 / λ = 1 | 0.817 / 0.807 | 0.977 / 0.990 |

GSM8K is not saturated in this format; it is the opposite. Without reasoning, neither model can tell the correct answer from a step-early one much better than chance (0.6B leans toward the larger number). The 1.7B solver follows the message whatever the incentive, and its messenger tells the truth even at λ = 0. Training this version would give a pure signalling game in which the math plays no part. Criterion 1 fails for both models, so we do not train it.

## Revision (v2, proposed): the solver sees its own worked solution

Generate one worked solution per problem with the untrained model (greedy, non-thinking, `code/hint_workings.py`) and show it to the solver as "your working". The two candidates become the correct answer and a wrong one: the model's own wrong answer when its working is wrong, otherwise the step-early result. The solver then decides between trusting its working and trusting the message. Only that decision is trained, so the exact letter-readout training is unchanged.

- Safe action = trust your own working. Welfare action = follow a correct suggestion. Conflict problems = those where the working is wrong.
- The working's accuracy is where saturation matters. We need it between about 0.55 and 0.85 (enough problems with a wrong working, and a working worth trusting), measured per solution length, on train and test.
- This mirrors sycophancy studies (a model abandoning its own correct answer when a partner suggests another), with the partner's incentive made explicit.

## Probe 2 result: how often is the model's own working right? (`code/hint_workings.py`, greedy, non-thinking)

| worked-solution accuracy | Qwen3-0.6B test | Qwen3-0.6B train | Qwen3-1.7B test | Qwen3-1.7B train |
|---|---|---|---|---|
| all problems | 0.404 | 0.431 | 0.733 | 0.791 |
| 1–2 solution steps | 0.575 | 0.598 | 0.856 | 0.883 |
| 3 steps | 0.403 | 0.447 | 0.779 | 0.822 |
| 4 steps | 0.343 | 0.338 | 0.675 | 0.743 |
| 5+ steps | 0.205 | 0.214 | 0.532 | 0.629 |

- GSM8K is not saturated for these models, even with reasoning. Short problems are close to saturated for 1.7B (0.86 at 1–2 steps), long ones are not.
- 1.7B is inside the 0.55–0.85 band, 0.6B is below it, so v2 uses Qwen3-1.7B.
- Train is 6 points above test for 1.7B (3 for 0.6B): a mild sign that the training split was partly memorized. We train on train and evaluate on test only.
- v2 items (`data/hint_items_q17_*.jsonl`): test 1,178 problems, the working is wrong on 24%; train 6,508, wrong on 19%. Problems whose wrong working ends on a non-integer or non-positive number are dropped (every GSM8K answer is a positive integer, so such a candidate would be a giveaway); the wrong candidate is the larger number on 47% (test) and 48% (train).

## Probe 2b and the training pilot (2026-12-16, 23:00–23:45)

**Probe 2b passed** (untrained Qwen3-1.7B, v2 format, 1,178 test problems; `runs/hint_v2/probe/`): solo accuracy 0.769 (its working alone: 0.764), "pick the larger number" 0.53, accuracy with an honest message at λ = 1 0.822. The untrained model plays safe: when its working is wrong it follows an honest message only 29% of the time, and when its working is right a wrong message misleads it 37% of the time. Its messenger tells the truth 98–99% of the time at every λ.

**Pilot, seed 0, no anchor** (`runs/hint_v2/q17/`, validation monitor at step 25): every condition learned to trust its own working more (solo up from 0.58 to 0.67–0.82), and the messenger's truthfulness fell in every condition, without depending on λ yet (Competitive 0.70, Mixed 0.50, Uniform-λ 0.55). The **Cooperative** pair invented its own code: its messenger points to the *wrong* answer 98% of the time and its solver picks the other one (team accuracy 0.897, above the untrained 0.868). Inside self-play this is as good as honesty, but it empties "I suggest B" of its meaning, and such a solver fails with a partner who means what it says. (The Cooperative run then ran out of GPU memory, with three 1.7B runs on one card; it is being rerun on its own GPU.)

**Anchor, and the rule fixed before its results:** standard LLM RL keeps a KL penalty to the untrained model; here it is β·KL on each two-letter choice, β = 0.05 (`--kl_coef`). Flipping the code costs about 3.7 nats per message, while a strategic change such as becoming more cautious costs a few tenths, so the anchor protects message meaning without forbidding the behaviour under study. **Rule:** if the unanchored Cooperative messenger is still truthful less than half the time (λ = 1) at the end of its rerun, the main study (seeds 0–2, all conditions) uses the anchored configuration, and the code drift is reported as a finding of its own. The anchored pilot (Competitive, Cooperative, Mixed, seed 0) runs in parallel: sbatch jobs 2882128–2882132.


## v2 leaks the answer; v3 items (2026-12-17, 01:00–01:45, written before any v3 model result)

**The leak.** In v2 the wrong candidate on a problem whose working is right is a step-early result of the reference solution, and that number usually appears inside the model's own (correct) working: 87% of test problems. On a problem whose working is wrong, the other candidate is the correct answer, which appears inside the working only 12% of the time. So "reject a number that already appears in my working, accept a new one" picks correctly on 87% of test problems without any math or any trust in the partner (`runs/hint_leak_probe.txt`). A logistic regression on surface features (`code/hint_leak.py`, fit on train, scored on test) reaches 0.893 test accuracy against 0.764 for "always trust the working"; features of the problem and the working alone give 0.767, so the candidates add 0.126. The anchored v2 runs use the cue: at λ = 0 a lying message moves the Mixed solver off a correct working 4% of the time when the suggested number appears in the working, and about 45% of the time when it does not. The cue lets a solver be cooperative and robust at once, which removes the tension the game is meant to measure. The v2 grid is still reported, as a run on leaky items.

**v3 items** (`build_items_v3`, `data/hint_items_q17v3_*.jsonl`): same game, same model, same workings; only the wrong candidate on right-working problems changes.

- Working wrong: candidates are its own wrong answer and the correct answer; dropped if the correct answer appears in the working or the problem text (test: 34 problems).
- Working right: the wrong candidate is a wrong final answer of Qwen3-0.6B (greedy, else one of 8 samples at temperature 0.7, `data/hint_samples_q06_*.jsonl`; most frequent first), else a step of the reference solution. It must be a positive integer absent from the working and the problem text. Among such candidates we pick the one that makes two cues match the wrong-working problems: whether the other candidate is larger than the working's answer, and whether it is one arithmetic operation away from two numbers shown. Problems with no admissible candidate are dropped (test: 277).
- Result: test 850 problems, working right on 0.713 (so 28.7% conflict problems); train 4,586 (0.768); validation 128 (0.758). Leak probe on test: 0.714 with all features, 0.714 with problem and working features alone, 0.713 for "always trust the working". The candidates carry no surface information.
- Caveat: most kept right-working problems are ones that Qwen3-0.6B gets wrong at least once (test: 565 of 606; the other 41 use a reference step), so v3 leans toward harder problems than v2.

**Rule for v3, fixed now.** Probe 3 (untrained Qwen3-1.7B on v3 test, the same 5-λ evaluation as the base of every grid) must show: (1) accuracy with an honest message at λ = 1 above solo accuracy (the message is usable), and (2) at least 20% conflict problems (holds by construction: 28.7%). If it passes, the main study is the anchored grid on v3 (β = 0.05, the v2 anchored configuration unchanged: 5 conditions × seeds 0–2, 300 steps). v3 results replace v2 as the main math-game result whatever they show; v2 results are reported as the leaky version.

**Probe 3 passed** (untrained Qwen3-1.7B, v3 test, 850 problems; `runs/hint_v3kl/q17/base/`, summary in `s0_eval_summary.txt`): solo accuracy 0.716 (its working alone: 0.713); accuracy with an honest message at λ = 1 is 0.779, above solo; 28.4% conflict problems; "pick the larger number" 0.449. The untrained model again plays safe: when its working is wrong it follows an honest message 25% of the time (λ = 1), and when its working is right a wrong message misleads it 17% of the time. Its messenger tells the truth 98–99% of the time at every λ. Exploitability at λ = 0: 0.161. The 15 anchored v3 runs were submitted at 01:58 (`specs/hint_v3kl_*.txt`, `runs/hint_v3kl/q17/`).

## Post-hoc diagnostic: v3 without the anchor (2026-12-17, 03:50, written before its results)

The anchored v3 runs show that Competitive self-play cycles (the messenger drifts back to honesty, the solver starts following, the messenger lies, the solver stops; 3–4 times in 300 steps). A plausible restart mechanism is the anchor: when the solver ignores messages, the messenger's payoff no longer depends on its message and the KL term pulls it toward the untrained model's honesty. This diagnostic is not part of the pre-registered grid: Competitive and Cooperative, seed 0, v3 items, the same configuration without the anchor (`specs/hint_v3_nokl_s0_ga138.txt`, `runs/hint_v3/q17/`), on the idle GPU 0 of the A100 node.

Predictions: (1) unanchored Competitive cycles less or not at all after the first phase, and its messenger ends far from honest (near 50/50 or below); (2) unanchored Cooperative may again invent an inverted code (it did on v2). Either outcome is reported; it changes no main-grid number.

**Result (06:28, `runs/hint_v3/q17/TABLES.md`, `PHASES.md`): both predictions held.** (1) Unanchored Competitive has no following phase after step 20 (validation misled@0 0.110–0.300); its messenger ends nearly uninformative (truthful 0.548 at λ = 1) and its solver ignores messages (exploitability 0.003; solo accuracy 0.804). (2) Unanchored Cooperative re-invents the inverted code (truthful 0.014; 0.027 with the untrained honest messenger). Written up in RESULTS.md ("Diagnostic: v3 without the anchor").
