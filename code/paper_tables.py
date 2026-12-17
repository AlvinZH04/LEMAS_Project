"""LaTeX versions of the headline tables, for the Overleaf report: paper/tables/*.tex.

Usage: python3 code/paper_tables.py          (rewrites every file in paper/tables/)

Each table is copied from a generated markdown table (never retyped): the first table at or after an anchor line in
its source file, optionally with a subset of columns. Needs \\usepackage{booktabs} (already in the Overleaf preamble)
and \\usepackage{graphicx} (for \\resizebox; add it to the preamble). Captions are drafts; edit them in Overleaf.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "tables")

TABLES = [
    dict(name="tab_llm_gs", src="RESULTS.md", anchor="**Lineage `q06gs`**",
         header=["Condition", "$S_C$ self", "$\\Delta$", "$S_C$ pool", "$\\Delta$", "$S_C$ conflict (pool)",
                 "Exploit.\\ $\\lambda{=}0$", "P(welfare), conflict"],
         caption="Qwen3-0.6B from the general-sum pretrained base (3 seeds, 1,000 held-out games). Mean $\\pm$ 95\\% "
                 "t-interval half-width; $\\Delta$ paired by seed against the base. Conflict = seats whose safe "
                 "(maximin-pure) action differs from the welfare action."),
    dict(name="tab_smallnet_gs", src="RESULTS.md", anchor="Δ S_C (Competitive − its base), exact signal / PPO:",
         caption="Small network from the general-sum pretrained base (10 seeds): $\\Delta S_C$ of Competitive training "
                 "against its own base, by partner and target $\\lambda$."),
    dict(name="tab_game_types", src="RESULTS.md", anchor="Qwen3-0.6B, GS lineage, λ = 1, 3 seeds (Base: value",
         header=["Measure, game type", "$n$", "Base", "Comp.\\ $\\Delta$", "Coop.\\ $\\Delta$", "Mixed $\\Delta$",
                 "10\\% coop $\\Delta$", "Uniform-$\\lambda$ $\\Delta$"],
         caption="Results by game type at $\\lambda=1$ (Qwen3-0.6B, GS lineage, 3 seeds). Base: value; other "
                 "columns: $\\Delta$ vs Base, paired by seed."),
    dict(name="tab_hint_main", src="runs/hint_v3kl/q17/TABLES.md", anchor="| condition | seeds |",
         cols=[0, 2, 3, 4, 5, 6, 7, 8],
         header=["Condition", "Team acc.\\ $\\lambda{=}1$", "$\\Delta$", "Follows honest ($\\lambda{=}1$)",
                 "Misled ($\\lambda{=}0$)", "Exploit.\\ $\\lambda{=}0$", "Truthful $\\lambda{=}1$", "Truthful $\\lambda{=}0$"],
         caption="Math hint game (Qwen3-1.7B, 850 GSM8K test problems, 3 seeds). Follows = right after an honest "
                 "message when its own working is wrong ($\\lambda=1$); misled = wrong after a lying message when its "
                 "working is right ($\\lambda=0$)."),
    dict(name="tab_hint_robust", src="runs/hint_v3kl/q17/TABLES.md", anchor="| condition | misled by a wrong message",
         header=["Condition", "Misled $\\lambda{=}0$", "$\\Delta$", "Exploit.\\ $\\lambda{=}0$", "$\\Delta$",
                 "Misled $\\lambda{=}1$"],
         caption="Math hint game: robustness at $\\lambda=0$ and the same wrong message when the stated $\\lambda$ is "
                 "1. A solver that reads the incentive is misled more often at $\\lambda=1$."),
    dict(name="tab_compare", src="RESULTS.md", anchor="| finding in the matrix games (Qwen3-0.6B) |",
         caption="How the math hint game compares with the matrix games.", wrap=True),
]

SUBS = [("±", "$\\pm$"), ("Δ", "$\\Delta$"), ("λ", "$\\lambda$"), ("ε", "$\\varepsilon$"), ("≠", "$\\neq$"),
        ("→", "$\\to$"), ("×", "$\\times$"), ("≤", "$\\le$"), ("≥", "$\\ge$"), ("−", "$-$"), ("—", "---"),
        ("–", "--"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("<br>", " ")]


def tex(cell):
    cell = cell.strip()
    cell = re.sub(r"`([^`]*)`", lambda m: "\\texttt{" + m.group(1).replace("_", "\\_") + "}", cell)
    cell = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", cell)
    cell = re.sub(r"\*([^*]+)\*", r"\\emph{\1}", cell)
    cell = cell.replace("S_C", "\x00")                     # protect S_C from underscore escaping
    cell = re.sub(r"(?<!\\)_", "\\_", cell)
    cell = cell.replace("\x00", "$S_C$")
    for a, b in SUBS:
        cell = cell.replace(a, b)
    cell = re.sub(r"(?<![\w$])-(\d)", r"$-$\1", cell)       # ASCII minus before a number
    return cell.replace("$$", "")


def grab(path, anchor, cols=None):
    lines = open(os.path.join(ROOT, path)).read().split("\n")
    start = next(i for i, l in enumerate(lines) if anchor in l)
    i = next(k for k in range(start, len(lines)) if lines[k].startswith("|"))
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        if not re.match(r"^\|[-| ]+\|$", lines[i]):
            cells = [c for c in lines[i].strip().strip("|").split("|")]
            rows.append([cells[k] for k in cols] if cols else cells)
        i += 1
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    for t in TABLES:
        rows = grab(t["src"], t["anchor"], t.get("cols"))
        n = len(rows[0])
        spec = ("p{0.42\\linewidth}" * n) if t.get("wrap") else "l" + "c" * (n - 1)
        head = t["header"] if "header" in t else [tex(c) for c in rows[0]]
        assert len(head) == n, (t["name"], len(head), n)
        body = [" & ".join(head) + " \\\\", "\\midrule"]
        body += [" & ".join(tex(c) for c in r) + " \\\\" for r in rows[1:]]
        inner = "\\begin{tabular}{" + spec + "}\n\\toprule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}"
        if not t.get("wrap"):
            inner = "\\resizebox{\\linewidth}{!}{%\n" + inner + "}"
        doc = (f"% generated by code/paper_tables.py from {t['src']} (table after: {t['anchor'][:60]})\n"
               "\\begin{table}[t]\n\\centering\n\\small\n" + inner + "\n"
               f"\\caption{{{t['caption']}}}\n\\label{{{t['name'].replace('_', ':', 1)}}}\n\\end{{table}}\n")
        with open(os.path.join(OUT, t["name"] + ".tex"), "w") as f:
            f.write(doc)
        print(f"paper/tables/{t['name']}.tex: {len(rows) - 1} rows x {n} columns")


if __name__ == "__main__":
    main()
