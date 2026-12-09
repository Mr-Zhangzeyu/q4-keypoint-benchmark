"""Regenerate the budget and component figures with cluster-bootstrap CIs.

Reads the per-pair component results (5 seeds per pair), computes AA@5 per
pair as the median corner error over seeds followed by the mean over
thresholds 1..5, then bootstraps over HPatches sequences to obtain 95%
confidence intervals for the deltas plotted in the manuscript.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAIRS = Path(os.environ.get("Q4_PAIRS", ROOT / "data" / "pairs"))
PAIRS_ANMS = Path(os.environ.get("Q4_PAIRS_ANMS", ROOT / "data" / "pairs_anms"))
JOINT = Path(os.environ.get("Q4_JOINT", ROOT / "data" / "joint"))
if not (PAIRS / "comp_sift_640_n32_pairs.csv").exists():
    PAIRS = Path(r"E:\UserFiles_Desktop\论文\01_特征点选点预算_图像配准EI\V_pilot\journal_ext\results_components")
if not (PAIRS_ANMS / "comp_sift_640_n32_pairs.csv").exists():
    PAIRS_ANMS = Path(r"E:\UserFiles_Desktop\论文\03_Q4_论文写作\results_components_anms")
if not (JOINT / "joint_superpoint.csv").exists():
    JOINT = Path(r"E:\UserFiles_Desktop\论文\02_每图预算选择_配准\results_joint_full")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)


def pairs_path(det, n):
    p = PAIRS_ANMS / f"comp_{det}_640_n{n}_pairs.csv"
    if p.exists():
        return p
    return PAIRS / f"comp_{det}_640_n{n}_pairs.csv"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
})

COL = {"sift": "#1f4e79", "orb": "#c00000", "akaze": "#2e7d32",
       "superpoint": "#7030a0", "aliked": "#e07b00"}
LAB = {"sift": "SIFT", "orb": "ORB", "akaze": "AKAZE",
       "superpoint": "SuperPoint", "aliked": "ALIKED"}
ORDER = ["sift", "orb", "akaze", "superpoint", "aliked"]
DETS = ORDER
BUDGETS = [32, 64, 128, 256]
RNG = np.random.default_rng(20261201)


def aa5_table():
    rows = []
    for det in DETS:
        for n in BUDGETS:
            p = pairs_path(det, n)
            if not p.exists():
                print("missing", p)
                continue
            d = pd.read_csv(p)
            d = d[d.strategy.isin(["topk", "uniformG", "bag"])]
            # median corner error over the five RANSAC seeds for each pair
            g = (d.groupby(["seq", "pair", "strategy"])["corner_err"]
                   .median().reset_index())
            g["aa5"] = [np.mean([1.0 if e <= t else 0.0 for t in range(1, 6)])
                        for e in g["corner_err"]]
            g["detector"] = det
            g["N"] = n
            rows.append(g)
    return pd.concat(rows, ignore_index=True)


def boot_delta(df, a, b, n_boot=5000):
    """Mean aa5(a) - aa5(b), cluster bootstrap over sequences."""
    wide = df.pivot_table(index=["seq", "pair"], columns="strategy",
                          values="aa5", aggfunc="mean")
    wide = wide.dropna(subset=[a, b])
    d = (wide[a] - wide[b]).groupby(level="seq").mean()
    seqs = d.index.to_numpy()
    vals = d.to_numpy()
    point = float(vals.mean())
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, len(vals), len(vals))
        boots[i] = vals[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def budget_fig(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, group, title in ((axes[0], ["sift", "orb", "akaze"], "(a) handcrafted"),
                             (axes[1], ["superpoint", "aliked"], "(b) learned")):
        for det in group:
            sub = df[df.detector == det]
            for strat, ls, marker, alpha in (("uniformG", "-", "o", 1.0),
                                             ("bag", "--", "s", 0.75)):
                xs, ys, los, his = [], [], [], []
                for n in BUDGETS:
                    cell = sub[sub.N == n]
                    if cell.empty:
                        continue
                    m, lo, hi = boot_delta(cell, strat, "topk")
                    xs.append(n); ys.append(100 * m)
                    los.append(100 * (m - lo)); his.append(100 * (hi - m))
                ax.errorbar(xs, ys, yerr=[los, his], marker=marker, ms=3,
                            lw=1.2 if strat == "uniformG" else 1.0, ls=ls,
                            capsize=2, elinewidth=0.7,
                            color=COL[det], alpha=alpha,
                            label=LAB[det] + " uniformG" if strat == "uniformG" else "_nolegend_")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(x) for x in BUDGETS])
        ax.set_xlabel("budget N")
        ax.set_title(title)
        ax.grid(alpha=0.25, lw=0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    handles += h2; labels += l2
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], color="0.35", ls="--", lw=1.1, label="AG (dashed)"))
    labels.append("AG (dashed)")
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    axes[0].set_ylabel("ΔAA@5 vs top-k (pp)")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_budget.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def component_fig(df):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for det in ORDER:
        sub = df[df.detector == det]
        xs, ys, los, his = [], [], [], []
        for n in BUDGETS:
            cell = sub[sub.N == n]
            if cell.empty:
                continue
            m, lo, hi = boot_delta(cell, "bag", "uniformG")
            xs.append(n); ys.append(100 * m)
            los.append(100 * (m - lo)); his.append(100 * (hi - m))
        ax.errorbar(xs, ys, yerr=[los, his], marker="o", ms=3, lw=1.2,
                    capsize=2, elinewidth=0.7, color=COL[det], label=LAB[det])
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([str(x) for x in BUDGETS])
    ax.set_xlabel("budget N")
    ax.set_ylabel("AG − uniformG (pp)")
    ax.legend(frameon=False, ncol=2, fontsize=6)
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_component.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def pareto_fig():
    src = JOINT / "joint_superpoint.csv"
    d = pd.read_csv(src)
    d["success"] = (d.corner_err <= 5).astype(float)
    cfg = (d.groupby(["N", "matcher"])
             .agg(success=("success", "mean"), latency=("t_match_ms", "median"))
             .reset_index())
    cfg["family"] = np.where(cfg.matcher.str.startswith("bf"), "BF (CPU)", "LightGlue (GPU)")

    # Pareto front: no other configuration has both lower latency and higher success
    front = []
    for i, r in cfg.iterrows():
        dominated = ((cfg.latency <= r.latency) & (cfg.success >= r.success) &
                     ((cfg.latency < r.latency) | (cfg.success > r.success))).any()
        if not dominated:
            front.append(i)

    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    style = {"BF (CPU)": ("#1f4e79", "o"), "LightGlue (GPU)": ("#e07b00", "s")}
    for fam, (col, mk) in style.items():
        sub = cfg[cfg.family == fam]
        ax.scatter(sub.latency, sub.success, s=20, color=col, marker=mk,
                   label=fam, zorder=3)
    front = sorted(front, key=lambda i: cfg.loc[i, "latency"])
    for k, i in enumerate(front):
        r = cfg.loc[i]
        short = (r.matcher.replace("lg_", "").replace("d0", "d0.")
                 .replace("bf_cpu", "BF").replace("bf_gpu", "BF-GPU"))
        offs = [(3, 5), (3, -11), (-34, 7), (-40, -12)]
        ax.annotate(f"{int(r.N)}/{short}", (r.latency, r.success), fontsize=5.5,
                    xytext=offs[k % len(offs)], textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 30])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "30"])
    ax.set_xlim(0.4, 40)
    ax.set_xlabel("median matching time (ms, log)")
    ax.set_ylabel("success rate (error ≤ 5 px)")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.grid(alpha=0.25, lw=0.4, which="both")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_pareto.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = aa5_table()
    print("cells", df.shape, "detectors", sorted(df.detector.unique()))
    budget_fig(df)
    component_fig(df)
    pareto_fig()
    print("written to", OUT)
