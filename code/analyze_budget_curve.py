"""Analyze the per-image budget pilot."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results_pilot")
TARGET = 5.0


def main():
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "budget_*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    rows = []
    detail = []
    for det, g in d.groupby("detector"):
        nmin = []
        for (seq, pair), h in g.groupby(["seq", "pair"]):
            ok = h[h.corner_err <= TARGET]
            val = ok.N.min() if len(ok) else np.inf
            nmin.append((seq, pair, val))
            f = h.iloc[0]
            f16 = h[h.N == 16].iloc[0]
            detail.append(dict(detector=det, seq=seq, pair=pair, n_min=val,
                               gini_count=f.gini_count1, gini_resp=f.gini_resp1,
                               n_cand=f.n_cand1, resp_std=f.resp_std1,
                               lap_var=f.lap_var1, err16=f16.corner_err, inl16=f16.n_inliers, match16=f16.n_matches))
        t = pd.DataFrame(nmin, columns=["seq", "pair", "n_min"])
        fin = t[np.isfinite(t.n_min)]
        for feat in ("gini_count", "gini_resp", "n_cand", "resp_std", "lap_var", "err16", "inl16", "match16"):
            dd = pd.DataFrame(detail)
            dd = dd[dd.detector == det]
            m = dd.dropna()
            rho, p = spearmanr(m[feat], m["n_min"].replace(np.inf, np.nan), nan_policy="omit")
            rows.append(dict(detector=det, feature=feat, n=len(m), rho=round(float(rho), 3), p=round(float(p), 4)))
        succ128 = g[g.N == 128].corner_err.le(TARGET).mean()
        rows.append(dict(detector=det, feature="succ@128", n=len(g[g.N == 128]),
                         rho=round(float(succ128), 3), p=np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "feature_correlation.csv"), index=False)
    pd.DataFrame(detail).to_csv(os.path.join(OUT, "min_budget.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nN_min distribution")
    dd = pd.DataFrame(detail)
    print(dd.groupby("detector").n_min.describe().to_string())


if __name__ == "__main__":
    main()
