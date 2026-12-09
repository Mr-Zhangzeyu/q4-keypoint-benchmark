"""Sequence-level bootstrap CI for the early-exit savings at delta=2."""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FALLBACK = 192
DELTA = 0.02


def run(src, name):
    rows = []
    for f in sorted(glob.glob(os.path.join(src, "budget_*.csv"))):
        d = pd.read_csv(f)
        det = d.detector.iloc[0]
        pairs = []
        for (seq, pair), h in d.groupby(["seq", "pair"]):
            curve = dict(zip(h.N.astype(int), h.corner_err))
            feats = {p: int(h[h.N == p].iloc[0].n_inliers) for p in (32, 48, 64)}
            pairs.append((seq, curve, feats))
        seqs = sorted(set(p[0] for p in pairs))
        per_seq = []
        for held in seqs:
            train = [p for p in pairs if p[0] != held]
            test = [p for p in pairs if p[0] == held]
            base = np.mean([c.get(FALLBACK, np.inf) <= 5 for _, c, _ in train])
            best = None
            for probe in (32, 48, 64):
                for T in sorted(set(p[2][probe] for p in train)):
                    succ = np.mean([c.get(probe if fe[probe] >= T else FALLBACK, np.inf) <= 5
                                    for _, c, fe in train])
                    if succ >= base - DELTA:
                        cost = np.mean([probe if fe[probe] >= T else FALLBACK for _, _, fe in train])
                        if best is None or cost < best[1]:
                            best = (probe, T, cost)
            if best is None:
                continue
            probe, T, _ = best
            budgets = [probe if fe[probe] >= T else FALLBACK for _, _, fe in test]
            per_seq.append(np.mean(budgets))
        if not per_seq:
            continue
        per_seq = np.array(per_seq)
        savings = 100 * (1 - per_seq / FALLBACK)
        rng = np.random.default_rng(0)
        boots = [savings[rng.integers(0, len(savings), len(savings))].mean() for _ in range(5000)]
        rows.append(dict(dataset=name, detector=det,
                         savings=round(float(savings.mean()), 1),
                         lo=round(float(np.percentile(boots, 2.5)), 1),
                         hi=round(float(np.percentile(boots, 97.5)), 1),
                         n_seq=len(per_seq)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a = run(os.path.join(ROOT, "results_budget_full"), "HPatches")
    b = run(os.path.join(ROOT, "results_budget_oxford"), "Oxford")
    t = pd.concat([a, b], ignore_index=True)
    out = os.path.join(ROOT, "results_q4")
    os.makedirs(out, exist_ok=True)
    t.to_csv(os.path.join(out, "table_delta_ci.csv"), index=False)
    print(t.to_string(index=False))
