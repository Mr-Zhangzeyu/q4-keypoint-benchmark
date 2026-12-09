"""Q4 figures from the consolidated component and joint tables."""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "figs_q4")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})

COL = {"sift": "#1f4e79", "orb": "#c00000", "akaze": "#2e7d32",
       "superpoint": "#7030a0", "aliked": "#e07b00"}
LAB = {"sift": "SIFT", "orb": "ORB", "akaze": "AKAZE",
       "superpoint": "SuperPoint", "aliked": "ALIKED"}
ORDER = ["sift", "orb", "akaze", "superpoint", "aliked"]


def budget_fig():
    d = pd.read_csv(os.path.join(ROOT, "results_q4", "table_main_q4.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, group, title in ((axes[0], ["sift", "orb", "akaze"], "(a) handcrafted"),
                             (axes[1], ["superpoint", "aliked"], "(b) learned")):
        for det in group:
            g = d[d.detector == det].sort_values("N")
            ax.plot(g.N, (g.uniformG - g.topk) * 100, marker="o", ms=3, lw=1.3,
                    color=COL[det], label=LAB[det] + " uniformG")
            ax.plot(g.N, (g.BAG - g.topk) * 100, marker="s", ms=3, lw=1.0, ls="--",
                    color=COL[det], alpha=0.7, label="_nolegend_")
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 64, 128, 256])
        ax.set_xticklabels(["32", "64", "128", "256"])
        ax.set_xlabel("budget $N$")
        ax.set_title(title)
        ax.grid(alpha=0.25, lw=0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    handles += h2; labels += l2
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    axes[0].set_ylabel("$\\Delta$AA@5 vs top-$k$ (pp)")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_budget.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def component_fig():
    d = pd.read_csv(os.path.join(ROOT, "results_q4", "table_main_q4.csv"))
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for det in ORDER:
        g = d[d.detector == det].sort_values("N")
        ax.plot(g.N, g.BAG_minus_uniformG, marker="o", ms=3, lw=1.2, color=COL[det], label=LAB[det])
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256])
    ax.set_xticklabels(["32", "64", "128", "256"])
    ax.set_xlabel("budget $N$")
    ax.set_ylabel("BAG $-$ uniformG (pp)")
    ax.legend(frameon=False, ncol=2, fontsize=6)
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_component.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def gini_fig():
    p = os.path.join(r"E:\UserFiles_Desktop\论文\01_特征点选点预算_图像配准EI\V_pilot",
                     "journal_ext", "analysis_extra", "gini_correlation.csv")
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for i, det in enumerate(ORDER):
        vals = d[d.detector == det].sort_values("N")
        ax.plot(vals.N, vals.rho, marker="o", ms=3, lw=1.2, color=COL[det], label=LAB[det])
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xticks([32, 64, 128])
    ax.set_xlabel("budget $N$")
    ax.set_ylabel("Spearman $\\rho$ (Gini vs gain)")
    ax.legend(frameon=False, ncol=2, fontsize=6)
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_gini.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def pareto_fig():
    p = os.path.join(ROOT, "results_joint_full", "joint_superpoint.csv")
    d = pd.read_csv(p)
    d["success"] = d.corner_err <= 5
    cfg = d.groupby(["N", "matcher"]).agg(s=("success", "mean"),
                                          lat=("t_match_ms", "median")).reset_index()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for _, r in cfg.iterrows():
        ax.scatter(r.lat, r.s, s=18, color="#4a6fa5")
        ax.annotate(f"{int(r.N)}/{r.matcher}", (r.lat, r.s), fontsize=5,
                    xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("median matching time (ms, log)")
    ax.set_ylabel("success rate (error $\\leq$ 5 px)")
    ax.grid(alpha=0.25, lw=0.4, which="both")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_pareto.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    budget_fig()
    component_fig()
    gini_fig()
    pareto_fig()
    print("figs written", OUT)
