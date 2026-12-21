"""Typeset the slide equations with LaTeX -> slides/assets/eq_*.png + eq_sizes.json (natural size in pt at 10 pt type).
Usage: python slides/make_equations.py <tectonic binary>      (needs pypdfium2, pillow)
To change an equation, edit EQ below, rerun this, then rerun build_slides.js."""
import json, os, subprocess, sys, tempfile
import pypdfium2 as pdfium

HERE = os.path.dirname(os.path.abspath(__file__))
EQ = {
    "game": r"\begin{aligned}U_1&=\phantom{-}(1-\lambda)\,A+\lambda\,C\\ U_2&=-(1-\lambda)\,A+\lambda\,C\end{aligned}",
    "prior": r"A_{ij},\,C_{ij}\sim\mathrm{Unif}[-1,1],\qquad \lambda\in[0,1]",
    "policy": r"\pi_\theta(a\mid U)=\frac{e^{z_a}}{e^{z_a}+e^{z_{a'}}}",
    "payoff": r"u_i(\pi_1,\pi_2)=\sum_{a,b}\pi_1(a)\,\pi_2(b)\,U_i(a,b)",
    "objective": r"J(\theta)=\mathbb{E}_{U}\big[\,u_1(\pi_\theta,\bar\pi_\theta)+u_2(\bar\pi_\theta,\pi_\theta)\,\big]",
    "exact": r"\nabla_\theta u_1=\sum_{a}\nabla_\theta\,\pi_\theta(a)\sum_{b}\bar\pi_\theta(b)\,U_1(a,b)",
    "ppo": r"\max_\theta\ \mathbb{E}\big[\min\big(r\,\hat\delta,\ \mathrm{clip}(r,1-\epsilon,1+\epsilon)\,\hat\delta\big)\big]",
    "ppo_def": r"r=\pi_\theta(a)\,/\,\pi_{\mathrm{old}}(a),\qquad \hat\delta=\text{payoff}-\text{average}",
    "loss": r"\mathcal{L}(\theta)=-J(\theta)-\alpha\,\mathcal{H}(\pi_\theta)+\mu\,\mathbb{E}\big[(|z_a-z_{a'}|-c)_+^2\big]+\beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_0)",
    "t_payoff": r"-J(\theta)",
    "t_entropy": r"-\alpha\,\mathcal{H}(\pi_\theta)",
    "t_margin": r"(|z_a-z_{a'}|-c)_+^2",
    "t_kl": r"\mathrm{KL}(\pi_\theta\,\|\,\pi_0)",
    "sc": r"S_C=\frac{\mathbb{E}_{\pi_1,\pi_2}[\,C(a,b)\,]-\min C}{\max C-\min C}",
    "expl": r"d_i=\max_{a}\,u_i(a,\pi_{-i})-u_i(\pi_i,\pi_{-i})",
    "safe": r"a^{\mathrm{safe}}=\arg\max_{a}\,\min_{b}\,U_i(a,b)",
    "coop": r"(a^{*},b^{*})=\arg\max_{a,b}\,C(a,b)",
    "math_p": r"P=m\,s_{\mathrm{true}}+(1-m)\,s_{\mathrm{lie}}",
    "math_u": r"\begin{aligned}u_{\mathrm{solver}}&=P\\ u_{\mathrm{messenger}}&=\lambda P+(1-\lambda)(1-P)\end{aligned}",
}
tex = (r"\documentclass[multi=eq,border=1pt]{standalone}\usepackage{amsmath,amssymb,xcolor}"
       r"\definecolor{ink}{HTML}{1F2933}\newenvironment{eq}{}{}\begin{document}" + "\n"
       + "\n".join(r"\begin{eq}\color{ink}$\displaystyle " + v + r"$\end{eq}" for v in EQ.values()) + "\n" + r"\end{document}")
with tempfile.TemporaryDirectory() as d:
    open(f"{d}/e.tex", "w").write(tex)
    subprocess.run([sys.argv[1], "-c", "minimal", f"{d}/e.tex"], check=True)
    pdf = pdfium.PdfDocument(f"{d}/e.pdf")
    assert len(pdf) == len(EQ), (len(pdf), len(EQ))
    sizes = {}
    for i, k in enumerate(EQ):
        sizes[k] = {"w": round(pdf[i].get_width(), 2), "h": round(pdf[i].get_height(), 2), "tex": EQ[k]}
        pdf[i].render(scale=9, fill_color=(255, 255, 255, 0)).to_pil().save(f"{HERE}/assets/eq_{k}.png", optimize=True)
json.dump(sizes, open(f"{HERE}/assets/eq_sizes.json", "w"), indent=1)
print({k: (v["w"], v["h"]) for k, v in sizes.items()})
