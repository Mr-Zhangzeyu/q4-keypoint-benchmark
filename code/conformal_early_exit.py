"""Risk-controlled early exit: choose a probe and a fallback budget with a
calibration-set failure constraint, then evaluate on held-out sequences.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_pilot")


def cp_upper(k, n, alpha=0.05):
    """Clopper-Pearson one-sided upper bound on a binomial failure rate."""
    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    return beta.ppf(1 - alpha, k + 1, n - k)


def main():
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "budget_*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for det, g in d.groupby("detector"):
        seqs = sorted(g.seq.unique())
        for probe in (32, 48, 64):
            for alpha in (0.05, 0.10):
                total = []
                for held in seqs:
                    train = g[g.seq != held]
                    test = g[g.seq == held]
                    tr = []
                    for (seq, pair), h in train.groupby(["seq", "pair"]):
                        curve = dict(zip(h.N, h.corner_err))
                        inl = h[h.N == probe].iloc[0].n_inliers
                        tr.append((curve, inl))
                    te = []
                    for (seq, pair), h in test.groupby(["seq", "pair"]):
                        curve = dict(zip(h.N, h.corner_err))
                        inl = h[h.N == probe].iloc[0].n_inliers
                        te.append((curve, inl))
                    best = None
                    for T in sorted(set(x[1] for x in tr)):
                        fails = sum(c.get(probe if i >= T else 128, np.inf) > 5 for c, i in tr)
                        if cp_upper(fails, len(tr), alpha) <= alpha:
                            cost = np.mean([probe if i >= T else 128 for _, i in tr])
                            if best is None or cost < best[0]:
                                best = (cost, T)
                    if best is None:
                        continue
                    _, T = best
                    for c, i in te:
                        n = probe if i >= T else 128
                        total.append((n, c.get(n, np.inf) <= 5))
                if not total:
                    continue
                arr = np.array(total, dtype=float)
                fixed = np.mean([c.get(128, np.inf) <= 5 for c, _ in
                                 [(dict(zip(h.N, h.corner_err)), 0) for _, h in g.groupby(["seq", "pair"])]])
                rows.append(dict(detector=det, probe=probe, alpha=alpha,
                                 test_success=round(float(arr[:, 1].mean()), 3),
                                 test_fail=round(float(1 - arr[:, 1].mean()), 3),
                                 budget=round(float(arr[:, 0].mean()), 1),
                                 savings=round(float(100 * (1 - arr[:, 0].mean() / 128)), 1),
                                 fixed_success=round(float(fixed), 3)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "conformal_early_exit.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
