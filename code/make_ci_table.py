"""Build the full 20-cell cluster-bootstrap CI table (CSV + LaTeX supplement).

For N=64/128 the ANMS/quadtree re-run (results_components_anms) is used; for
N=32 and N=256 the original component run is used (it already contains the
needed rules at those budgets).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMP = Path(os.environ.get("Q4_PAIRS", ROOT / "data" / "pairs"))
ANMS = Path(os.environ.get("Q4_PAIRS_ANMS", ROOT / "data" / "pairs_anms"))
if not (ANMS / "comp_sift_640_n64_pairs.csv").exists():
    ANMS = ROOT / "results_components_anms"
OUT = ROOT / "tables"
SUB = ROOT / "submission"
OUT.mkdir(exist_ok=True)
SUB.mkdir(exist_ok=True)

DETS = ["sift", "orb", "akaze", "superpoint", "aliked"]
BUDGETS = [32, 64, 128, 256]
RULES = [("anms", "ANMS"), ("quadtree", "quadtree"), ("uniform", "uniform 8x8"),
         ("uniformG", "uniformG"), ("bag", "AG")]
RNG = np.random.default_rng(20261207)


def pairs_path(det, n):
    p = ANMS / f"comp_{det}_640_n{n}_pairs.csv"
    if p.exists():
        return p
    return COMP / f"comp_{det}_640_n{n}_pairs.csv"


def aa5(df):
    g = df.groupby(["seq", "pair", "strategy"])["corner_err"].median().reset_index()
    g["aa5"] = [np.mean([1.0 if e <= t else 0.0 for t in range(1, 6)])
                for e in g["corner_err"]]
    return g


def boot_delta(g, rule, n_boot=5000):
    wide = g.pivot_table(index=["seq", "pair"], columns="strategy", values="aa5")
    if rule == "uniform" and "uniform" not in wide and "uniform_a0_r0" in wide:
        wide["uniform"] = wide["uniform_a0_r0"]
    if "topk" not in wide or rule not in wide:
        return None
    wide = wide.dropna(subset=["topk", rule])
    if wide.empty:
        return None
    d = (wide[rule] - wide["topk"]).groupby(level="seq").mean()
    vals = d.to_numpy()
    boots = np.array([vals[RNG.integers(0, len(vals), len(vals))].mean()
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(vals.mean()) * 100, float(lo) * 100, float(hi) * 100, len(wide)


def main():
    rows = []
    for det in DETS:
        for n in BUDGETS:
            p = pairs_path(det, n)
            d = pd.read_csv(p)
            g = aa5(d)
            topk = g[g.strategy == "topk"].aa5.mean() * 100
            for rule, label in RULES:
                out = boot_delta(g, rule)
                if out is None:
                    rows.append(dict(detector=det, N=n, rule=label, topk=round(topk, 1),
                                     delta=None, lo=None, hi=None, n_pairs=None))
                else:
                    delta, lo, hi, npairs = out
                    rows.append(dict(detector=det, N=n, rule=label, topk=round(topk, 1),
                                     delta=round(delta, 1), lo=round(lo, 1),
                                     hi=round(hi, 1), n_pairs=npairs))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table_main_ci_full.csv", index=False)

    def cell(r):
        if pd.isna(r.delta):
            return "--"
        return f"{r.delta:+.1f} [{r.lo:+.1f},{r.hi:+.1f}]"

    lines = [
        r"\documentclass[10pt]{article}",
        r"\usepackage[a4paper,landscape,margin=1.4cm]{geometry}",
        r"\usepackage{mathptmx}",
        r"\usepackage{booktabs}",
        r"\usepackage{caption}",
        r"\usepackage{parskip}",
        r"\pagestyle{empty}",
        r"\begin{document}",
        r"\begin{table}[h]",
        r"\centering",
        r"\caption*{Supplementary Table S1. Full cluster-bootstrap 95\% confidence intervals for AA@5 deltas relative to top-$k$ (percentage points) on HPatches. Each cell is the mean delta and its 95\% CI over 5{,}000 sequence-level bootstrap resamples; $n$ is the number of pairs. All six rules use the same component pipeline at all four budgets.}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Detector & $N$ & top-$k$ AA@5 & ANMS & quadtree & uniform $8\times8$ & uniformG & AG \\",
        r"\midrule",
    ]
    for det in DETS:
        sub = t[t.detector == det]
        first = True
        for n in BUDGETS:
            cells = sub[sub.N == n]
            topk = cells.topk.iloc[0] if len(cells) else ""
            vals = []
            for label in ["ANMS", "quadtree", "uniform 8x8", "uniformG", "AG"]:
                row = cells[cells.rule == label]
                vals.append(cell(row.iloc[0]) if len(row) else "--")
            name = det.upper() if det != "superpoint" else "SuperPoint"
            if det == "aliked":
                name = "ALIKED"
            lines.append(f"{name if first else ''} & {n} & {topk:.1f} & " + " & ".join(vals) + r" \\")
            first = False
        lines.append(r"\midrule" if det != DETS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}", r"\end{document}"]
    (SUB / "Supplementary_CI_Table.tex").write_text("\n".join(lines), encoding="utf-8")
    print(t.to_string(index=False))
    print("written", OUT / "table_main_ci_full.csv", SUB / "Supplementary_CI_Table.tex")


if __name__ == "__main__":
    main()
