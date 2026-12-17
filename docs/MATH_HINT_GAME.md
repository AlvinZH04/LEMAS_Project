# Math hint game: testing our question beyond matrix games

Design v1, 2026-12-16. Decided 12-16: we run it ourselves, after the matrix-game study. Status: data ready; the headroom probe (step 0 below) is next. Results will go into RESULTS.md as they arrive.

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

## What this version does not test

The message is a suggested answer, not a reasoning step, and the solver does not write out a solution. Math content enters through the solver's own judgement, which decides how much the message should be worth. A fully generative version (partial-step hints, a solver that reasons in text, RL with sampled solutions and an answer checker) is the natural follow-up but is not feasible by 12-21.

## Plan and files

- 12-16: data and probe. 12-17: smoke test, then the 15 training runs on the A100 node (that node's job ends 12-19 09:22; later runs go in separate sbatch jobs). 12-18: evaluation and write-up.
- `code/hint_game.py` (data, prompts, training, evaluation); `data/gsm8k/` (public GSM8K parquet files, MIT license); outputs in `runs/hint_v1/`.
