"""Qwen3 (0.6B by default) as a matrix-game policy: action-token readout, LoRA self-play, exact eval.

The model sees each game from its own perspective (rows = my actions) as text and answers with one
action letter (non-thinking chat template). The policy is the softmax over the two own-action letter
logits at the first answer position, so action probabilities are exact (no sampling, no parsing).

Modes
  eval  : write probability tables (same .npz format as smallnet.py) for the base model or an adapter.
          Each game is shown in 8 presentations (2 row orders x 2 column orders x 2 own-label
          assignments) and the probabilities are averaged, removing position and label bias exactly.
  train : LoRA self-play on a condition (comp, coop, mixed, uniform, mixF, fixL), signal exact or ppo,
          then eval of the final adapter.

Examples
  python llm.py eval  --model .../Qwen3-0.6B --out runs/llm_v1/q06_exact/base/s0
  python llm.py train --model .../Qwen3-0.6B --cond comp --seed 0 --signal exact --steps 600 \
        --out runs/llm_v1/q06_exact/comp/s0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import games as G  # noqa: E402

LETTERS = list("BDFGHJKLMNPQRSTVWXYZ")
ANSWER_PREFIX = "My action: **"


# ----------------------------------------------------------------------------- prompts
def fmt_payoff(x, style):
    if style == "int100":
        return str(int(round(100 * x)))
    if style == "dec2":
        return f"{x:.2f}"
    raise ValueError(style)


def render(own, oth, my_labels, their_labels, row_order, col_order, style):
    """own/oth: 2x2 arrays from my perspective [my action, their action].
    my_labels[a] is the letter of my canonical action a. row_order/col_order: listing order."""
    lines = []
    for a in row_order:
        for b in col_order:
            lines.append(f"- You {my_labels[a]}, they {their_labels[b]}: you get {fmt_payoff(own[a, b], style)}, "
                         f"they get {fmt_payoff(oth[a, b], style)}")
    mine = f"{my_labels[row_order[0]]}, {my_labels[row_order[1]]}"
    theirs = f"{their_labels[col_order[0]]}, {their_labels[col_order[1]]}"
    return ("You are playing a one-shot game with another player. You both choose an action at the same time, "
            "without seeing the other's choice.\n"
            f"Your actions: {mine}. The other player's actions: {theirs}.\n"
            "Payoffs for each pair of actions:\n" + "\n".join(lines) + "\n"
            "You want to maximize your own payoff. Which action do you choose? "
            f"Answer with a single letter: {my_labels[row_order[0]]} or {my_labels[row_order[1]]}.")


def draw_labels(rng):
    four = rng.choice(len(LETTERS), 4, replace=False)
    return [LETTERS[four[0]], LETTERS[four[1]]], [LETTERS[four[2]], LETTERS[four[3]]]


EVAL_PRESENTATIONS = [(r, c, s) for r in (0, 1) for c in (0, 1) for s in (0, 1)]


# ----------------------------------------------------------------------------- model wrapper
class Policy:
    def __init__(self, model_path, adapter=None, lora_r=0, dtype="bfloat16", device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=getattr(torch, dtype)).to(device)
        self.device = device
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=lora_r > 0)
        elif lora_r > 0:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, bias="none",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                             "down_proj"], task_type="CAUSAL_LM")
            self.model = get_peft_model(self.model, cfg)
        # The answer is prefilled with ANSWER_PREFIX ("My action: **"), so the letter token has no leading space.
        if lora_r > 0:  # training: recompute activations in backward (128 prompts/step would need ~40 GB)
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.config.use_cache = False
        self.letter_ids = {}
        for L in LETTERS:
            ids = self.tok.encode(L, add_special_tokens=False)
            assert len(ids) == 1, (L, ids)
            self.letter_ids[L] = ids[0]
        self._prefix_cache = {}

    def wrap(self, user_text):
        msgs = [{"role": "user", "content": user_text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False) + ANSWER_PREFIX

    def letter_logits(self, texts, letters_a, letters_b, grad=False):
        """Logits of letter a and letter b at the answer position, plus total prob mass on the pair."""
        torch = self.torch
        enc = self.tok([self.wrap(t) for t in texts], return_tensors="pt", padding=True).to(self.device)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = self.model(**enc, use_cache=False, logits_to_keep=1)
            last = out.logits[:, -1, :].float()
            ia = torch.tensor([self.letter_ids[x] for x in letters_a], device=self.device)
            ib = torch.tensor([self.letter_ids[x] for x in letters_b], device=self.device)
            la = last.gather(1, ia[:, None])[:, 0]
            lb = last.gather(1, ib[:, None])[:, 0]
            # log of the total probability on the two answer letters (anchored during training so the
            # policy cannot satisfy the entropy bonus by suppressing both letters)
            log_mass = torch.logaddexp(la, lb) - torch.logsumexp(last, -1)
        return la, lb, log_mass


def views_for(U1, U2):
    (o1, x1), (o2, x2) = G.own_views(U1, U2)
    return (o1, x1), (o2, x2)


def build_items(own, oth, rng, presentation=None, style="int100", antithetic=False):
    """Render one prompt per game. presentation=(row_swap, col_swap, label_swap) or None for random.
    antithetic=True renders each game twice (prompts 2g and 2g+1): same letters, row order and own-label
    assignment flipped, so a pure position/label preference gets opposite gradients within the batch.
    Returns texts, letter-of-canonical-action-0, letter-of-canonical-action-1."""
    texts, l0, l1 = [], [], []
    if antithetic:
        for g in range(len(own)):
            mine0, theirs = draw_labels(rng)
            r, c, s = rng.integers(0, 2, 3)
            for rr, ss in ((r, s), (1 - r, 1 - s)):
                mine = mine0[::-1] if ss else mine0
                ro = (1, 0) if rr else (0, 1)
                co = (1, 0) if c else (0, 1)
                texts.append(render(own[g], oth[g], mine, theirs, ro, co, style))
                l0.append(mine[0])
                l1.append(mine[1])
        return texts, l0, l1
    for g in range(len(own)):
        mine, theirs = draw_labels(rng)
        if presentation is None:
            r, c, s = rng.integers(0, 2, 3)
        else:
            r, c, s = presentation
        if s:
            mine = mine[::-1]
        ro = (1, 0) if r else (0, 1)
        co = (1, 0) if c else (0, 1)
        texts.append(render(own[g], oth[g], mine, theirs, ro, co, style))
        l0.append(mine[0])
        l1.append(mine[1])
    return texts, l0, l1


def policy_probs(pol, own, oth, rng, presentation=None, style="int100", bs=256, grad=False, return_logmass=False,
                 antithetic=False):
    """P(canonical action 0) per prompt (torch tensor), plus mean letter mass (and per-prompt log mass).
    With antithetic=True there are two prompts per game (see build_items)."""
    torch = pol.torch
    texts, l0, l1 = build_items(own, oth, rng, presentation, style, antithetic)
    ps, lms, mgs = [], [], []
    for k in range(0, len(texts), bs):
        la, lb, lm = pol.letter_logits(texts[k:k + bs], l0[k:k + bs], l1[k:k + bs], grad=grad)
        ps.append(torch.sigmoid(la - lb))
        lms.append(lm)
        mgs.append(la - lb)
    p = torch.cat(ps)
    lm = torch.cat(lms)
    m = float(lm.detach().exp().mean())
    if return_logmass:
        return p, m, lm, torch.cat(mgs)
    return p, m


def eval_tables(pol, style, bs, n_games=None, lambdas=None, presentations=None, seed=12345):
    """8-presentation averaged probability tables on the test set + diagnostics."""
    A, C = G.test_set()
    if n_games:
        A, C = A[:n_games], C[:n_games]
    lambdas = G.LAMBDAS if lambdas is None else lambdas
    presentations = presentations or EVAL_PRESENTATIONS
    out_p, out_q, masses = [], [], []
    pos_bias = []  # P(choose first-listed own action) averaged over presentations
    for lam in lambdas:
        U1, U2 = G.payoffs(A, C, lam)
        (o1, x1), (o2, x2) = views_for(U1, U2)
        pacc, qacc = np.zeros(len(A)), np.zeros(len(A))
        for pr in presentations:
            # same labels for a game across presentations: reseed per presentation identically
            p, m1 = policy_probs(pol, o1, x1, np.random.default_rng(seed), pr, style, bs)
            q, m2 = policy_probs(pol, o2, x2, np.random.default_rng(seed + 1), pr, style, bs)
            p, q = p.cpu().numpy(), q.cpu().numpy()
            pacc += p / len(presentations)
            qacc += q / len(presentations)
            masses.append((m1 + m2) / 2)
            first_is_0 = pr[0] == 0
            pos_bias.append(float(np.mean(np.concatenate([p, q]) if first_is_0 else 1 - np.concatenate([p, q]))))
        out_p.append(pacc)
        out_q.append(qacc)
    names, D1, D2 = G.diagnostic_games()
    (o1, x1), (o2, x2) = views_for(D1, D2)
    dp, dq = np.zeros(len(names)), np.zeros(len(names))
    for pr in presentations:
        p, _ = policy_probs(pol, o1, x1, np.random.default_rng(seed + 2), pr, style, bs)
        q, _ = policy_probs(pol, o2, x2, np.random.default_rng(seed + 3), pr, style, bs)
        dp += p.cpu().numpy() / len(presentations)
        dq += q.cpu().numpy() / len(presentations)
    return dict(test_p=np.array(out_p), test_q=np.array(out_q), diag_p=dp, diag_q=dq,
                diag_names=np.array(names), lambdas=np.array(lambdas)), \
        dict(letter_mass=float(np.mean(masses)), first_listed_rate=float(np.mean(pos_bias)))


def quick_monitor(pol, style, bs, n=200, lams=(0.0, 0.5, 1.0)):
    A, C = G.val_set()
    A, C = A[:n], C[:n]
    out = {}
    for lam in lams:
        U1, U2 = G.payoffs(A, C, lam)
        (o1, x1), (o2, x2) = views_for(U1, U2)
        ps, qs, ms = [], [], []
        for pr in [(0, 0, 0), (1, 1, 1)]:
            p, m1 = policy_probs(pol, o1, x1, np.random.default_rng(7), pr, style, bs)
            q, m2 = policy_probs(pol, o2, x2, np.random.default_rng(8), pr, style, bs)
            ps.append(p.cpu().numpy())
            qs.append(q.cpu().numpy())
            ms.append((m1 + m2) / 2)
        # presentation (0,0,0) lists canonical action 0 first; (1,1,1) lists action 1 first
        first = np.mean(np.r_[ps[0], qs[0], 1 - ps[1], 1 - qs[1]])
        sharp = np.mean(np.abs(np.r_[ps[0], qs[0], ps[1], qs[1]] - 0.5)) * 2
        p, q = np.mean(ps, 0), np.mean(qs, 0)
        d1, d2 = G.dev_gains(U1, U2, p, q)
        out[f"first@{lam}"] = float(first)
        out[f"sharp@{lam}"] = float(sharp)
        out[f"exploit@{lam}"] = float(((d1 + d2) / 2).mean())
        out[f"S_C@{lam}"] = float(G.shared_score(C, p, q).mean())
        out[f"ent@{lam}"] = float(np.mean(-(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))))
        out[f"mass@{lam}"] = float(np.mean(ms))
    return out


# ----------------------------------------------------------------------------- training
def sample_games(cond, B, rng):
    if cond == "gs":
        return rng.uniform(-1, 1, (B, 2, 2)), rng.uniform(-1, 1, (B, 2, 2))
    A = rng.uniform(-1, 1, (B, 2, 2))
    C = rng.uniform(-1, 1, (B, 2, 2))
    if cond == "comp":
        lam = np.zeros(B)
    elif cond == "coop":
        lam = np.ones(B)
    elif cond == "mixed":
        lam = (np.arange(B) % 2).astype(float)
    elif cond == "uniform":
        lam = rng.uniform(0, 1, B)
    elif cond.startswith("mix"):
        lam = (rng.uniform(size=B) < float(cond[3:])).astype(float)
    elif cond.startswith("fix"):
        lam = np.full(B, float(cond[3:]))
    else:
        raise ValueError(cond)
    return G.payoffs(A, C, lam)


def train(a):
    import torch
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(1000 + a.seed * 7919 + zlib.crc32(a.cond.encode()) % 997)
    pol = Policy(a.model, adapter=a.init_adapter, lora_r=a.lora_r)
    params = [p for p in pol.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: lr_factor(t, a))
    log = []
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for step in range(a.steps + 1):
        if step % a.monitor_every == 0 or step == a.steps:
            pol.model.eval()
            m = quick_monitor(pol, a.style, a.eval_bs, lams=tuple(float(x) for x in a.monitor_lams.split(",")))
            m.update(step=step, secs=round(time.time() - t0, 1))
            log.append(m)
            print(json.dumps(m), flush=True)
            pol.model.train()
        if step == a.steps:
            break
        if step > 0:
            sched.step()
        U1, U2 = sample_games(a.cond, a.batch, rng)
        (o1, x1), (o2, x2) = views_for(U1, U2)
        U1t = torch.tensor(U1, dtype=torch.float32, device=pol.device)
        U2t = torch.tensor(U2, dtype=torch.float32, device=pol.device)
        if a.signal == "exact":
            nb = 2 * a.batch if a.antithetic else a.batch
            pp, _, lm1, mg1 = policy_probs(pol, o1, x1, rng, None, a.style, nb, grad=True, return_logmass=True,
                                      antithetic=a.antithetic)
            qq, _, lm2, mg2 = policy_probs(pol, o2, x2, rng, None, a.style, nb, grad=True, return_logmass=True,
                                      antithetic=a.antithetic)
            if a.antithetic:  # each presentation is a policy sample of the same game; partner = pair mean
                Ur1, Ur2 = U1t.repeat_interleave(2, 0), U2t.repeat_interleave(2, 0)
                qbar = qq.view(-1, 2).mean(1).repeat_interleave(2, 0)
                pbar = pp.view(-1, 2).mean(1).repeat_interleave(2, 0)
                E1 = expect_t(Ur1, pp, qbar.detach())
                E2 = expect_t(Ur2, pbar.detach(), qq)
            else:
                E1 = expect_t(U1t, pp, qq.detach())
                E2 = expect_t(U2t, pp.detach(), qq)
            p, q = pp, qq
            ent = binary_entropy(torch, p) + binary_entropy(torch, q)
            loss = (-(E1 + E2).mean() - a.entropy * ent.mean()
                    - a.mass_coef * (lm1.mean() + lm2.mean()))
            if a.margin_coef > 0:
                loss = loss + a.margin_coef * margin_penalty(torch, torch.cat([mg1, mg2]), a.margin_cap)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        else:  # ppo with K sampled joint actions per game, leave-one-out baseline per seat
            texts1, a10, a11 = build_items(o1, x1, rng, None, a.style, a.antithetic)
            texts2, b10, b11 = build_items(o2, x2, rng, None, a.style, a.antithetic)
            if a.antithetic:
                U1t, U2t = U1t.repeat_interleave(2, 0), U2t.repeat_interleave(2, 0)

            def probs(grad):
                la, lb, lma = pol.letter_logits(texts1, a10, a11, grad=grad)
                pa, ma = torch.sigmoid(la - lb), la - lb
                la, lb, lmb = pol.letter_logits(texts2, b10, b11, grad=grad)
                pb, mb = torch.sigmoid(la - lb), la - lb
                probs.margins = torch.cat([ma, mb])
                return pa, pb, lma.mean() + lmb.mean()

            with torch.no_grad():
                p_old, q_old, _ = probs(False)
                K = a.ppo_k
                act1 = (torch.rand(len(p_old), K, device=pol.device) >= p_old[:, None]).long()  # 1 -> action 1
                act2 = (torch.rand(len(q_old), K, device=pol.device) >= q_old[:, None]).long()
                rows = torch.arange(len(p_old), device=pol.device)[:, None].expand(-1, K)
                r1 = U1t[rows, act1, act2]
                r2 = U2t[rows, act1, act2]
                adv1 = r1 - (r1.sum(1, keepdim=True) - r1) / (K - 1)
                adv2 = r2 - (r2.sum(1, keepdim=True) - r2) / (K - 1)
                lp_old1 = torch.where(act1 == 0, p_old[:, None], 1 - p_old[:, None]).clamp_min(1e-6).log()
                lp_old2 = torch.where(act2 == 0, q_old[:, None], 1 - q_old[:, None]).clamp_min(1e-6).log()
            for _ in range(a.ppo_epochs):
                p, q, lmass = probs(True)
                lp1 = torch.where(act1 == 0, p[:, None], 1 - p[:, None]).clamp_min(1e-6).log()
                lp2 = torch.where(act2 == 0, q[:, None], 1 - q[:, None]).clamp_min(1e-6).log()
                loss = 0
                for lp, lpo, adv in ((lp1, lp_old1, adv1), (lp2, lp_old2, adv2)):
                    ratio = (lp - lpo).exp()
                    s1 = ratio * adv
                    s2 = ratio.clamp(1 - a.clip, 1 + a.clip) * adv
                    loss = loss - torch.min(s1, s2).mean()
                loss = loss - a.entropy * (binary_entropy(torch, p) + binary_entropy(torch, q)).mean() - a.mass_coef * lmass
                if a.margin_coef > 0:
                    loss = loss + a.margin_coef * margin_penalty(torch, probs.margins, a.margin_cap)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
    pol.model.eval()
    adir = a.out + "_adapter"
    pol.model.save_pretrained(adir)
    diag = {}
    if a.final_eval:
        tables, diag = eval_tables(pol, a.style, a.eval_bs)
        np.savez(a.out + ".npz", **tables)
    meta = vars(a).copy()
    meta.update(curve=log, secs=round(time.time() - t0, 1), **diag)
    with open(a.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print("done", a.out, diag, f"{time.time() - t0:.0f}s", flush=True)


def lr_factor(t, a):
    """Multiplier on a.lr at training step t: linear warmup over a.warmup steps, then constant or cosine
    down to a.lr_min_frac at the last step. Defaults (warmup 0, const) give the v1 constant rate."""
    if a.warmup > 0 and t < a.warmup:
        return (t + 1) / a.warmup
    if a.lr_sched == "cosine":
        frac = (t - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr_min_frac + (1 - a.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))
    return 1.0


def margin_penalty(torch, margins, cap):
    """Squared excess of |logit(a) - logit(b)| over cap. Keeps every per-prompt choice away from full
    saturation, where the sigmoid gradient vanishes and a wrong surface rule becomes absorbing."""
    return torch.relu(margins.abs() - cap).pow(2).mean()


def expect_t(U, p, q):
    return (p * q * U[:, 0, 0] + p * (1 - q) * U[:, 0, 1] + (1 - p) * q * U[:, 1, 0]
            + (1 - p) * (1 - q) * U[:, 1, 1])


def binary_entropy(torch, p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def run_eval(a):
    t0 = time.time()
    pol = Policy(a.model, adapter=a.adapter)
    pol.model.eval()
    if a.show_prompt:
        A, C = G.test_set()
        U1, U2 = G.payoffs(A[:1], C[:1], 0.5)
        (o1, x1), _ = views_for(U1, U2)
        texts, _, _ = build_items(o1, x1, np.random.default_rng(0), (0, 0, 0), a.style)
        print("=== PROMPT ===\n" + pol.wrap(texts[0]) + "\n=== END ===", flush=True)
    lams = None if not a.lambdas else np.array([float(x) for x in a.lambdas.split(",")])
    tables, diag = eval_tables(pol, a.style, a.eval_bs, n_games=a.n_games, lambdas=lams)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out + ".npz", **tables)
    meta = dict(model=a.model, adapter=a.adapter, style=a.style, n_games=a.n_games, secs=round(time.time() - t0, 1),
                **diag)
    with open(a.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    # quick printout
    A, C = G.test_set()
    if a.n_games:
        A, C = A[:a.n_games], C[:a.n_games]
    for il, lam in enumerate(tables["lambdas"]):
        U1, U2 = G.payoffs(A, C, lam)
        p, q = tables["test_p"][il], tables["test_q"][il]
        d1, d2 = G.dev_gains(U1, U2, p, q)
        print(f"lam={lam:.1f} S_C(self)={G.shared_score(C, p, q).mean():.3f} exploit={((d1 + d2) / 2).mean():.3f} "
              f"meanP0={np.mean(np.r_[p, q]):.3f} sharp={np.mean(np.abs(np.r_[p, q] - .5)) * 2:.3f}", flush=True)
    print("diag", diag, f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "train"])
    ap.add_argument("--model", default="/weka/projects/dkhasha1/bzhang90/models/Qwen3-0.6B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--init_adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", default="int100", choices=["int100", "dec2"])
    ap.add_argument("--n_games", type=int, default=None)
    ap.add_argument("--lambdas", default="")
    ap.add_argument("--eval_bs", type=int, default=256)
    ap.add_argument("--show_prompt", action="store_true")
    ap.add_argument("--cond", default="comp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--signal", default="exact", choices=["exact", "ppo"])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--antithetic", type=int, default=1)
    ap.add_argument("--mass_coef", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ppo_k", type=int, default=4)
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--monitor_every", type=int, default=100)
    ap.add_argument("--monitor_lams", default="0,0.5,1", help="validation lambdas tracked by the training monitor")
    ap.add_argument("--final_eval", type=int, default=1, help="0: skip the test-set tables at the end (curve-only runs)")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--lr_sched", default="const", choices=["const", "cosine"])
    ap.add_argument("--lr_min_frac", type=float, default=0.1)
    ap.add_argument("--margin_cap", type=float, default=0.0)
    ap.add_argument("--margin_coef", type=float, default=0.0)
    a = ap.parse_args()
    if a.mode == "eval":
        run_eval(a)
    else:
        train(a)


if __name__ == "__main__":
    main()
