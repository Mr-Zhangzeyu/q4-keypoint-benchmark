"""LOSO validation of the early-exit rule against a fixed N=192 baseline."""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROBES = (32, 48, 64)
FALLBACK = 192


def run(src):
    rows = []
    for f in sorted(glob.glob(os.path.join(src, "budget_*.csv"))):
        d = pd.read_csv(f)
        det = d.detector.iloc[0]
        pairs = []
        for (seq, pair), h in d.groupby(["seq", "pair"]):
            curve = dict(zip(h.N.astype(int), h.corner_err))
            feats = {p: int(h[h.N == p].iloc[0].n_inliers) for p in PROBES}
            pairs.append((seq, curve, feats))
        fixed = np.mean([c.get(FALLBACK, np.inf) <= 5 for _, c, _ in pairs])
        for probe in PROBES:
            chosen = []
            for held in sorted(set(p[0] for p in pairs)):
                train = [p for p in pairs if p[0] != held]
                test = [p for p in pairs if p[0] == held]
                base = np.mean([c.get(FALLBACK, np.inf) <= 5 for _, c, _ in train])
                best = None
                for T in sorted(set(p[2][probe] for p in train)):
                    succ = np.mean([c.get(probe if fe[probe] >= T else FALLBACK, np.inf) <= 5
                                    for _, c, fe in train])
                    if succ >= base - 0.02:
                        cost = np.mean([probe if fe[probe] >= T else FALLBACK for _, _, fe in train])
                        if best is None or cost < best[1]:
                            best = (T, cost)
                if best is None:
                    continue
                T = best[0]
                for _, c, fe in test:
                    n = probe if fe[probe] >= T else FALLBACK
                    chosen.append((n, c.get(n, np.inf) <= 5))
            if not chosen:
                continue
            arr = np.array(chosen, dtype=float)
            rows.append(dict(dataset=os.path.basename(src), detector=det, probe=probe,
                             fixed_success=round(float(fixed), 3),
                             loso_success=round(float(arr[:, 1].mean()), 3),
                             budget=round(float(arr[:, 0].mean()), 1),
                             savings=round(float(100 * (1 - arr[:, 0].mean() / FALLBACK)), 1)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a = run(os.path.join(ROOT, "results_budget_full"))
    b = run(os.path.join(ROOT, "results_budget_oxford"))
    t = pd.concat([a, b], ignore_index=True)
    t.to_csv(os.path.join(ROOT, "results_q4", "table_early_exit_192_loso.csv"), index=False)
    print(t.to_string(index=False))
