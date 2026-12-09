"""Evaluate whether a cheap probe can predict the minimal useful budget."""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_pilot")

FEATS = ["err16", "inl16", "match16", "gini_count1", "gini_resp1",
         "n_cand1", "resp_std1", "lap_var1"]
NS = [16, 24, 32, 48, 64, 96, 128, 192]


def main():
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "budget_*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for det, g in d.groupby("detector"):
        pairs = []
        for (seq, pair), h in g.groupby(["seq", "pair"]):
            curve = dict(zip(h.N, h.corner_err))
            ok = [n for n in NS if curve.get(n, np.inf) <= 5]
            n_min = min(ok) if ok else 256
            f = h[h.N == 16].iloc[0]
            pairs.append(dict(seq=seq, pair=pair, n_min=n_min,
                              err16=f.corner_err, inl16=f.n_inliers,
                              match16=f.n_matches, gini_count1=f.gini_count1,
                              gini_resp1=f.gini_resp1, n_cand1=f.n_cand1,
                              resp_std1=f.resp_std1, lap_var1=f.lap_var1,
                              curve=curve))
        X = np.nan_to_num(np.array([[p[f] for f in FEATS] for p in pairs], dtype=float), posinf=1e4, neginf=0.0)
        y = np.log1p(np.array([p["n_min"] for p in pairs], dtype=float))
        groups = np.array([p["seq"] for p in pairs])
        pred = np.zeros(len(pairs))
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        chosen = []
        succ = []
        for p, pr in zip(pairs, pred):
            target = float(np.expm1(pr))
            n_hat = min([n for n in NS if n >= target], default=192)
            chosen.append(n_hat)
            succ.append(p["curve"].get(n_hat, np.inf) <= 5)
        oracle_succ = [p["n_min"] <= 192 for p in pairs]
        fixed_succ = [p["curve"].get(128, np.inf) <= 5 for p in pairs]
        rho, _ = spearmanr(pred, y)
        rows.append(dict(
            detector=det, n_pairs=len(pairs),
            rho_pred=round(float(rho), 3),
            fixed_succ=round(float(np.mean(fixed_succ)), 3),
            pred_succ=round(float(np.mean(succ)), 3),
            oracle_succ=round(float(np.mean(oracle_succ)), 3),
            fixed_budget=128,
            pred_budget=round(float(np.mean(chosen)), 1),
            oracle_budget=round(float(np.mean([min(p["n_min"], 192) for p in pairs])), 1),
            savings=round(100 * (1 - np.mean(chosen) / 128), 1),
        ))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "predictor_eval.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
