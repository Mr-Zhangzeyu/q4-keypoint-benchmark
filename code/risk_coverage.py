"""Risk-coverage trade-off for the inlier-probe early-exit rule."""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_pilot")


def main():
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "budget_*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for det, g in d.groupby("detector"):
        seqs = sorted(g.seq.unique())
        pairs = []
        for (seq, pair), h in g.groupby(["seq", "pair"]):
            curve = dict(zip(h.N, h.corner_err))
            pairs.append((seq, curve, {p: h[h.N == p].iloc[0].n_inliers for p in (32, 48, 64)}))
        for probe in (32, 48, 64):
            for target in (0.05, 0.10, 0.15, 0.20):
                chosen = []
                for held in seqs:
                    train = [p for p in pairs if p[0] != held]
                    test = [p for p in pairs if p[0] == held]
                    best = None
                    for T in sorted(set(p[2][probe] for p in train)):
                        tr_fail = np.mean([c.get(probe if fe[probe] >= T else 128, np.inf) > 5
                                           for _, c, fe in train])
                        if tr_fail <= target:
                            cost = np.mean([probe if fe[probe] >= T else 128 for _, _, fe in train])
                            if best is None or cost < best[1]:
                                best = (T, cost)
                    if best is None:
                        continue
                    T = best[0]
                    for _, c, fe in test:
                        n = probe if fe[probe] >= T else 128
                        chosen.append((n, c.get(n, np.inf) <= 5))
                if not chosen:
                    continue
                arr = np.array(chosen, dtype=float)
                rows.append(dict(detector=det, probe=probe, target_risk=target,
                                 test_fail=round(float(1 - arr[:, 1].mean()), 3),
                                 budget=round(float(arr[:, 0].mean()), 1),
                                 savings=round(float(100 * (1 - arr[:, 0].mean() / 128)), 1)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "risk_coverage.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
