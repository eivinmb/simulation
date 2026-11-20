import pathlib
import subprocess
import sys
import tempfile

# The formulas the simulation actually implements, rendered one per file so
# they can be dropped onto slides individually. Real LaTeX rather than
# matplotlib's mathtext, because the spacing around relations is the whole
# difference between a formula that reads and one that does not.
FORMULAS: list[tuple[str, str]] = [
    ("01_safe_set", r"\mathcal{S} = \{\, x \in \mathbb{R}^{n} \;:\; h(x) \ge 0 \,\}"),
    ("02_dynamics", r"\dot{x}_i = f_i(x_i) + g_i(x_i)\, u_i"),
    # The case study's choice, and ours: a single integrator, the same in
    # every mode. Lettered so that adding them does not renumber the rest.
    ("02a_single_integrator", r"""f_i(x_i) \equiv 0_{2 \times 1}, \quad g_i(x_i) \equiv I_{2 \times 2}
\qquad \Longrightarrow \qquad \dot{x}_i = u_i"""),
    ("02b_state_vector", r"x_i = \bigl[\, p_{i,x}, \;\; p_{i,y} \,\bigr]^{\top} \in \mathbb{R}^{2}"),
    ("02c_lie_derivatives", r"""L_f h_i \equiv 0, \quad L_g h_i = \nabla h_i
\qquad \Longrightarrow \qquad \dot{h}_i = \nabla h_i(x_i) \cdot u_i"""),
    ("03_water", r"h(p) = \left(p_x - c\right)^{2} - \left(\tfrac{\ell_R}{2}\right)^{2}"),
    ("04_nominal", r"\hat{u} = k\,\bigl(x_{\mathrm{goal}} - x\bigr), \qquad \lVert \hat{u} \rVert \le \bar{u}"),
    ("05_cbf_condition", r"\dot{h} \;=\; L_f h(x) + L_g h(x)\,u \;\ge\; -\gamma\, h(x)"),
    ("06_cbf_single_integrator", r"\nabla h(x) \cdot u \;\ge\; -\gamma\, h(x)"),
    ("07_qp", r"""\begin{aligned}
u^{\star} \;=\; \arg\min_{u} \;\; & \lVert u - \hat{u} \rVert^{2} \\[2pt]
\text{s.t.} \;\; & \nabla h(x) \cdot u \;\ge\; -\gamma\, h(x) \\[2pt]
& \lvert u_i \rvert \le \bar{u}_i
\end{aligned}"""),
    ("08_comparison_lemma", r"h\bigl(x(t)\bigr) \;\ge\; h\bigl(x(0)\bigr)\, e^{-\gamma t}"),
    ("09_composite", r"H_i(x) \;=\; h_i(x_i) \;+\; \sum_{j \ne i} h_{ij}(x)"),
    ("10_mutualistic_term", r"h_{rt}(x) \;=\; -\,h_r(x_t)"),
    ("11_mounted", r"H_r \;=\; h_r(x) - h_r(x) \;=\; 0"),
    ("12_shared_row", r"\nabla h_r(x_r) \cdot u_r \;-\; \nabla h_r(x_t) \cdot u_t \;\ge\; -\gamma\, H_r"),
    ("13_modes", r"""q_v \in \{\, q_1, \; q_2, \; q_3 \,\}
\qquad
\begin{aligned}
q_1 &: \;\text{individual task} \\
q_2 &: \;\text{collaboration setup} \\
q_3 &: \;\text{collaborative act}
\end{aligned}"""),
    ("14_mode_indexed", r"\dot{x}_{q_v,i} = f_{q_v,i}(x_i) + g_{q_v,i}(x_i)\, u_i, \qquad H_{q_v,i}(x)"),
    ("15_transition", r"\delta \;=\; \bigl(q,\; q',\; \mathrm{guard}\bigr)"),
    ("16_double_integrator", r"""\dot{x} = \begin{bmatrix} 0 & I \\ 0 & 0 \end{bmatrix} x
+ \begin{bmatrix} 0 \\ I \end{bmatrix} u, \qquad x = \begin{bmatrix} p \\ v \end{bmatrix}"""),
    ("17_relative_degree", r"\dot{h} = \nabla h(p) \cdot v \qquad \Longrightarrow \qquad L_g h \equiv 0"),
    ("18_psi", r"\psi(x) \;=\; \dot{h}(x) + \gamma\, h(x)"),
    ("19_hocbf", r"""\nabla h(p) \cdot u \;\ge\; -\gamma_2\, \psi
\;-\; v^{\top} \nabla^{2} h(p)\, v \;-\; \gamma\, \nabla h(p) \cdot v"""),
]

# Inline display rather than \[ \]: a display block is as wide as the text
# column, and -T tight would then keep all that empty space to the right.
TEMPLATE = r"""\documentclass[preview,border=6pt,14pt]{standalone}
\usepackage{amsmath}
\usepackage{amssymb}
\begin{document}
$\displaystyle
%s
$
\end{document}
"""

DPI = 600


def render(out_dir: pathlib.Path) -> list[str]:
    # Transparent background and black type, so the same file sits on a white
    # slide or a coloured one. Invert it if the deck is dark.
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        for name, body in FORMULAS:
            (work / f"{name}.tex").write_text(TEMPLATE % body)
            built = subprocess.run(
                ["latex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                cwd=work, capture_output=True, text=True,
            )
            if built.returncode:
                failed.append(name)
                continue
            subprocess.run(
                ["dvipng", "-D", str(DPI), "-T", "tight", "-bg", "Transparent",
                 "-q", "-o", str(out_dir.resolve() / f"{name}.png"), f"{name}.dvi"],
                cwd=work, capture_output=True, check=True,
            )
    return failed


if __name__ == "__main__":
    where = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "presentation/formulas")
    failed = render(where)
    print(f"wrote {len(FORMULAS) - len(failed)} of {len(FORMULAS)} into {where}")
    for name in failed:
        print(f"  failed: {name}")
