"""Pilot v2: joint keypoint budget x matcher budget, all detectors.

Matchers:
  bf_cpu  OpenCV brute force (CPU)
  bf_gpu  torch cdist (GPU), learned/float descriptors only
  lg_*    LightGlue depth/width confidence (learned detectors only)
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "LightGlue"))

import pilot  # noqa: E402
import bag  # noqa: E402
import detectors_ext  # noqa: E402
from lightglue.lightglue import LightGlue  # noqa: E402

DATA = r"E:\UserFiles_Desktop\论文\01_特征点选点预算_图像配准EI\V_pilot\data\hpatches-sequences-release"


def select(gray, pts, resp, N):
    G = int(np.clip(round(np.sqrt(N / 2.0)), 2, 16))
    cells = bag._cells(pts, gray.shape[1], gray.shape[0], G)
    counts = np.bincount(cells, minlength=G * G)
    return pilot.sel_grid(cells, resp, counts, N, G, 0.0, 0.0)[0]


def bf_cpu(d1, d2, norm):
    bf = cv2.BFMatcher(norm)
    matches = bf.knnMatch(d1, d2, k=2)
    good = [m for m, n in matches if len((m, n)) == 2 and m.distance < 0.8 * n.distance]
    return [m.queryIdx for m in good], [m.trainIdx for m in good]


def bf_gpu(d1, d2):
    a = torch.as_tensor(d1, dtype=torch.float32, device="cuda")
    b = torch.as_tensor(d2, dtype=torch.float32, device="cuda")
    d = torch.cdist(a, b)
    vals, idx = torch.topk(d, 2, dim=1, largest=False)
    keep = vals[:, 0] < 0.8 * vals[:, 1]
    q = torch.nonzero(keep, as_tuple=False).flatten()
    return q.cpu().tolist(), idx[q, 0].cpu().tolist()


def lg_match(matcher, p1, d1, w1, h1, p2, d2, w2, h2):
    f0 = {"keypoints": torch.from_numpy(p1[None]).float().cuda(),
          "descriptors": torch.from_numpy(d1[None]).float().cuda(),
          "image_size": torch.tensor([[w1, h1]], dtype=torch.float32).cuda()}
    f1 = {"keypoints": torch.from_numpy(p2[None]).float().cuda(),
          "descriptors": torch.from_numpy(d2[None]).float().cuda(),
          "image_size": torch.tensor([[w2, h2]], dtype=torch.float32).cuda()}
    with torch.no_grad():
        out = matcher({"image0": f0, "image1": f1})
    m0 = out["matches0"][0].cpu().numpy()
    good = np.where(m0 > -1)[0]
    return good.tolist(), m0[good].tolist()


def feats(gray, pts, resp):
    cells = bag._cells(pts, gray.shape[1], gray.shape[0], 16)
    cnt = np.bincount(cells, minlength=256)
    rs = np.bincount(cells, weights=resp, minlength=256)
    mr = rs / np.maximum(cnt, 1)
    return dict(n_cand=len(pts), gini16=float(bag._gini(cnt)),
                gini_resp=float(bag._gini(mr[cnt > 0])),
                resp_std=float(np.std(resp)), lap_var=float(cv2.Laplacian(gray, cv2.CV_64F).var()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--ns", default="32,64,128,256")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results_joint"))
    args = ap.parse_args()
    ns = [int(x) for x in args.ns.split(",")]
    os.makedirs(args.out, exist_ok=True)

    learned = args.detector in ("superpoint", "aliked")
    if learned:
        det = detectors_ext.LearnedDetector(args.detector)
        norm = cv2.NORM_L2
        matchers = {
            "bf_cpu": ("cpu", None),
            "bf_gpu": ("gpu", None),
            "lg_d090": ("lg", LightGlue(features=args.detector, depth_confidence=0.9, width_confidence=0.9, filter_threshold=0.1).eval().cuda()),
            "lg_d095": ("lg", LightGlue(features=args.detector, depth_confidence=0.95, width_confidence=0.95, filter_threshold=0.1).eval().cuda()),
            "lg_full": ("lg", LightGlue(features=args.detector, depth_confidence=-1, width_confidence=-1, filter_threshold=0.1).eval().cuda()),
        }
    else:
        det, norm = pilot.make_detector(args.detector)
        matchers = {"bf_cpu": ("cpu", None), "bf_gpu": ("gpu", None)}

    seqs = sorted(d for d in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, d)))[::args.stride]
    rows = []
    for si, seq in enumerate(seqs):
        sd = os.path.join(DATA, seq)
        cache = {}
        for i in range(1, 7):
            g, sc = pilot.load_gray(pilot.image_path(sd, i), 640)
            p, r, d = pilot.detect_all(g, det)
            cache[i] = (g, sc, p, r, d, feats(g, p, r))
        for j in range(2, 7):
            g1, s1, p1, r1, d1, f1 = cache[1]
            g2, s2, p2, r2, d2, f2 = cache[j]
            Hgt = pilot.load_homography(os.path.join(sd, f"H_1_{j}"), s2)
            for N in ns:
                i1, i2 = select(g1, p1, r1, N), select(g2, p2, r2, N)
                for name, (kind, m) in matchers.items():
                    t0 = time.perf_counter()
                    if kind == "cpu":
                        q, t = bf_cpu(d1[i1], d2[i2], norm)
                    elif kind == "gpu":
                        q, t = bf_gpu(d1[i1], d2[i2])
                    else:
                        q, t = lg_match(m, p1[i1], d1[i1], g1.shape[1], g1.shape[0],
                                        p2[i2], d2[i2], g2.shape[1], g2.shape[0])
                    tm = (time.perf_counter() - t0) * 1000
                    err, nin = np.inf, 0
                    if len(q) >= 4:
                        src = p1[i1][q].astype(np.float32)
                        dst = p2[i2][t].astype(np.float32)
                        cv2.setRNGSeed(0)
                        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, None, 2000, 0.995)
                        if H is not None:
                            err = pilot.corner_error(H, Hgt, g1.shape[1], g1.shape[0])
                            nin = int(mask.sum())
                    rows.append(dict(detector=args.detector, seq=seq, pair=j, N=N,
                                     matcher=name, corner_err=float(err), fail=float(err > 5),
                                     n_matches=len(q), n_inliers=nin, t_match_ms=tm,
                                     n_cand=f1["n_cand"], gini16=f1["gini16"],
                                     gini_resp=f1["gini_resp"], resp_std=f1["resp_std"],
                                     lap_var=f1["lap_var"]))
        print(si + 1, "/", len(seqs), flush=True)
    path = os.path.join(args.out, f"joint_{args.detector}.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print("written", path, len(rows))


if __name__ == "__main__":
    main()
