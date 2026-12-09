"""Pilot: per-pair error vs keypoint budget curve.

For each detector, sequence and pair, select N points with the fixed
budget-scaled uniform grid rule and record the registration error.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "LightGlue"))
sys.path.insert(0, os.path.join(HERE, "third_party", "kornia_stub"))

import pilot  # noqa: E402
import bag  # noqa: E402
import detectors_ext  # noqa: E402

DATA = r"E:\UserFiles_Desktop\论文\01_特征点选点预算_图像配准EI\V_pilot\data\hpatches-sequences-release"


def match_torch(des1, des2, ratio=0.8):
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []
    a = torch.as_tensor(des1, dtype=torch.float32, device="cuda")
    b = torch.as_tensor(des2, dtype=torch.float32, device="cuda")
    d = torch.cdist(a, b)
    vals, idx = torch.topk(d, 2, dim=1, largest=False)
    keep = vals[:, 0] < ratio * vals[:, 1]
    q_t = torch.nonzero(keep, as_tuple=False).flatten()
    q = q_t.cpu().tolist()
    i = idx[q_t, 0].cpu().tolist()
    v = vals[q_t, 0].cpu().tolist()
    return [cv2.DMatch(int(x), int(y), float(z)) for x, y, z in zip(q, i, v)]


def select_uniform_g(gray, pts, resp, N):
    G = int(np.clip(round(np.sqrt(N / 2.0)), 2, 16))
    cells = bag._cells(pts, gray.shape[1], gray.shape[0], G)
    counts = np.bincount(cells, minlength=G * G)
    return pilot.sel_grid(cells, resp, counts, N, G, 0.0, 0.0)[0]


def image_features(gray, pts, resp):
    cells = bag._cells(pts, gray.shape[1], gray.shape[0], 16)
    cnt = np.bincount(cells, minlength=256)
    rs = np.bincount(cells, weights=resp, minlength=256)
    mean_r = rs / np.maximum(cnt, 1)
    return dict(
        n_cand=len(pts),
        gini_count=float(bag._gini(cnt)),
        gini_resp=float(bag._gini(mean_r[cnt > 0])) if (cnt > 0).any() else 0.0,
        resp_mean=float(np.mean(resp)) if len(resp) else 0.0,
        resp_std=float(np.std(resp)) if len(resp) else 0.0,
        resp_max=float(np.max(resp)) if len(resp) else 0.0,
        lap_var=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--ns", default="16,24,32,48,64,96,128,192")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results_pilot"))
    args = ap.parse_args()

    ns = [int(x) for x in args.ns.split(",")]
    os.makedirs(args.out, exist_ok=True)
    seqs = sorted(d for d in os.listdir(args.data) if os.path.isdir(os.path.join(args.data, d)))[::args.stride]

    if args.detector in ("superpoint", "aliked"):
        det = detectors_ext.LearnedDetector(args.detector)
        matcher = match_torch
    else:
        det, _ = pilot.make_detector(args.detector)
        matcher = lambda a, b: pilot.match_pair(a, b, 0.8, pilot.make_detector(args.detector)[1])

    rows = []
    for si, seq in enumerate(seqs):
        seq_dir = os.path.join(args.data, seq)
        cache = {}
        for i in range(1, 7):
            g, sc = pilot.load_gray(pilot.image_path(seq_dir, i), 640)
            p, r, d = pilot.detect_all(g, det)
            cache[i] = (g, sc, p, r, d)
        for j in range(2, 7):
            g1, s1, p1, r1, d1 = cache[1]
            g2, s2, p2, r2, d2 = cache[j]
            Hgt = pilot.load_homography(os.path.join(seq_dir, f"H_1_{j}"), s2)
            f1 = image_features(g1, p1, r1)
            f2 = image_features(g2, p2, r2)
            for N in ns:
                s1i = select_uniform_g(g1, p1, r1, N)
                s2i = select_uniform_g(g2, p2, r2, N)
                good = matcher(d1[s1i], d2[s2i])
                err, n_in = np.inf, 0
                if len(good) >= 4:
                    src = p1[s1i][[m.queryIdx for m in good]].astype(np.float32)
                    dst = p2[s2i][[m.trainIdx for m in good]].astype(np.float32)
                    for seed in range(args.seeds):
                        cv2.setRNGSeed(seed)
                        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, None, 2000, 0.995)
                        if H is None:
                            continue
                        e = pilot.corner_error(H, Hgt, g1.shape[1], g1.shape[0])
                        err = min(err, e)
                        n_in = int(mask.sum()) if mask is not None else 0
                rows.append(dict(
                    detector=args.detector, seq=seq, pair=j, N=N,
                    corner_err=float(err), fail=float(err > 5),
                    n_matches=len(good), n_inliers=n_in,
                    n_cand1=f1["n_cand"], gini_count1=f1["gini_count"],
                    gini_resp1=f1["gini_resp"], resp_mean1=f1["resp_mean"],
                    resp_std1=f1["resp_std"], resp_max1=f1["resp_max"], lap_var1=f1["lap_var"],
                    n_cand2=f2["n_cand"], gini_count2=f2["gini_count"],
                    gini_resp2=f2["gini_resp"], lap_var2=f2["lap_var"],
                ))
        print(si + 1, "/", len(seqs), flush=True)
    path = os.path.join(args.out, f"budget_{args.detector}.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print("written", path, len(rows))


if __name__ == "__main__":
    main()
