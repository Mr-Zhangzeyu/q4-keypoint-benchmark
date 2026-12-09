"""Consolidate the Q4 tables from per-pair component, main, and joint results.

The package layout is:
  data/pairs/       comp_<detector>_640_n<N>_pairs.csv   (component run)
  data/pairs_main/  bag_<detector>_640_n<N>_pairs.csv    (main run: ANMS/quadtree)
  data/joint/       joint_<detector>.csv
  data/archive/     analysis_components/, analysis_extra/
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAIRS = Path(os.environ.get("Q4_PAIRS", ROOT / "data" / "pairs"))
PAIRS_ANMS = Path(os.environ.get("Q4_PAIRS_ANMS", ROOT / "data" / "pairs_anms"))
PAIRS_MAIN = Path(os.environ.get("Q4_PAIRS_MAIN", ROOT / "data" / "pairs_main"))
JOINT = Path(os.environ.get("Q4_JOINT", ROOT / "data" / "joint"))
ARCHIVE = Path(os.environ.get("Q4_ARCHIVE", ROOT / "data" / "archive"))
OUT = ROOT / "tables"
OUT.mkdir(exist_ok=True)

DETS = ["sift", "orb", "akaze", "superpoint", "aliked"]
BUDGETS = [32, 64, 128, 256]


def pairs_path(det, n):
    p = PAIRS_ANMS / f"comp_{det}_640_n{n}_pairs.csv"
    if p.exists():
        return p
    return PAIRS / f"comp_{det}_640_n{n}_pairs.csv"


def aa5_by_strategy(path):
    """AA@5 = mean over t=1..5 of 1[median corner error over seeds <= t]."""
    d = pd.read_csv(path)
    g = d.groupby(["seq", "pair", "strategy"])["corner_err"].median().reset_index()
    g["aa5"] = [np.mean([1.0 if e <= t else 0.0 for t in range(1, 6)])
                for e in g["corner_err"]]
    return g.groupby("strategy")["aa5"].mean()


def main_table():
    rows = []
    for det in DETS:
        for n in BUDGETS:
            new = aa5_by_strategy(pairs_path(det, n))
            uniform = new.get("uniform", new.get("uniform_a0_r0", np.nan))
            row = dict(detector=det, N=n,
                       topk=round(float(new.get("topk", np.nan)), 3),
                       anms=np.nan, quadtree=np.nan,
                       uniform=round(float(uniform), 3),
                       uniformG=round(float(new.get("uniformG", np.nan)), 3),
                       bag=round(float(new.get("bag", np.nan)), 3))
            if "anms" in new.index:
                row["anms"] = round(float(new["anms"]), 3)
                row["quadtree"] = round(float(new["quadtree"]), 3)
            elif n <= 128:
                old = aa5_by_strategy(PAIRS_MAIN / f"bag_{det}_640_n{n}_pairs.csv")
                row["anms"] = round(float(old.get("anms", np.nan)), 3)
                row["quadtree"] = round(float(old.get("quadtree", np.nan)), 3)
            rows.append(row)
    t = pd.DataFrame(rows).sort_values(["detector", "N"])
    t.to_csv(OUT / "table_main_q4.csv", index=False)
    print(t.to_string(index=False))


def joint_table():
    rows = []
    for det in ("superpoint", "aliked"):
        d = pd.read_csv(JOINT / f"joint_{det}.csv")
        d["success"] = d.corner_err <= 5
        cfg = (d.groupby(["N", "matcher"])
                 .agg(s=("success", "mean"), lat=("t_match_ms", "median"))
                 .reset_index())
        for L in (1, 10, 20, 25):
            ok = cfg[cfg.lat <= L]
            if ok.empty:
                continue
            elig = set(zip(ok.N, ok.matcher))
            dd = d[d.apply(lambda r: (r.N, r.matcher) in elig, axis=1)]
            oracle = dd.groupby(["seq", "pair"]).success.max().mean()
            rows.append(dict(detector=det, latency_budget_ms=L,
                             best_fixed=round(float(ok.s.max()), 3),
                             oracle=round(float(oracle), 3),
                             gap_pp=round(float(oracle - ok.s.max()) * 100, 1)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table_joint.csv", index=False)
    print(t.to_string(index=False))


def metric_table():
    rows = []
    for det in DETS:
        d = pd.read_csv(PAIRS / f"comp_{det}_640_n128_pairs.csv")
        g = d.groupby(["seq", "pair", "strategy"])["corner_err"].median().reset_index()
        g["aa5"] = [np.mean([1.0 if e <= t else 0.0 for t in range(1, 6)])
                    for e in g["corner_err"]]
        for s, label in (("topk", "topk"), ("uniform", "uniform"),
                         ("uniform_a0_r0", "uniform"), ("uniformG", "uniformG"),
                         ("bag", "bag")):
            if s not in set(d.strategy):
                continue
            rows.append(dict(dataset="HPatches", detector=det, N=128, strategy=label,
                             aa5=round(float(g[g.strategy == s].aa5.mean()), 3),
                             acc5=round(float(d[d.strategy == s].acc5.mean()), 3)))
    ox = pd.read_csv(ARCHIVE / "analysis_extra" / "oxford_table.csv")
    for _, r in ox[ox.N == 128].iterrows():
        for s, a, c in (("topk", r.aa5_topk, r.acc5_topk),
                        ("uniform", r.aa5_uniform, r.acc5_uniform),
                        ("bag", r.aa5_bag, r.acc5_bag)):
            rows.append(dict(dataset="Oxford", detector=r.detector, N=128, strategy=s,
                             aa5=round(float(a), 3), acc5=round(float(c), 3)))
    t = pd.DataFrame(rows).sort_values(["dataset", "detector", "strategy"])
    t.to_csv(OUT / "table_metric_sensitivity.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main_table()
    joint_table()
    metric_table()
