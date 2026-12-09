"""V 题预实验：固定特征点预算下的特征点分配策略对照（HPatches 平面单应场景）。

每个图像对固定取 N 个特征点，描述子、匹配器、几何验证全部不变，只改“选哪 N 个点”：
  topk     全局响应强度排序（取响应最强的 N 个）
  anms     自适应非极大值抑制（Brown, Szeliski, Winder 2005，c_robust=0.9）
  uniform  均匀网格：每格配额相同
  tex_*    按纹理分配：预算的 reserve 比例先给每个有候选点的格子保底，其余按 候选点数^alpha 分配
  random   从全部候选点中无放回随机抽取（对照）
  quadtree ORB-SLAM 式四叉树均分：每个叶节点保留最强点，再按响应补足/裁剪到 N 个（对照）

评价指标：四角重投影误差、HPatches 式 AUC@3/5/10 px、失败率（误差 > 10 px 或估计不出单应）、CPU 耗时。
机制指标：选中点与 RANSAC 内点在参考图上的空间覆盖度（凸包面积占图像比例、均方根半径）。

用法示例：
  python pilot.py                          # 全部序列
  python pilot.py --seq-stride 5           # 每 5 个序列取 1 个
  python pilot.py --budget 1024 --grid 8
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np


# ---------- 数据 ----------
def image_path(seq_dir, i):
    for ext in (".ppm", ".png"):
        p = os.path.join(seq_dir, f"{i}{ext}")
        if os.path.exists(p):
            return p
    raise IOError("no image %d in %s" % (i, seq_dir))


def load_gray(path, max_side):
    # 路径含中文时 cv2.imread 读不了，改用字节流解码
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError("cannot read " + path)
    h, w = img.shape
    s = max_side / float(max(h, w))
    if abs(s - 1.0) > 1e-6:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return img, s


def scale_homography(H, s):
    S = np.diag([s, s, 1.0])
    return S @ H @ np.linalg.inv(S)


def load_homography(path, s):
    return scale_homography(np.loadtxt(path), s)


def list_sequences(data_dir, stride):
    seqs = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
    return seqs[::stride]


def make_detector(name):
    if name == "sift":
        return cv2.SIFT_create(), cv2.NORM_L2
    if name == "orb":
        return cv2.ORB_create(nfeatures=5000, scaleFactor=1.2, nlevels=8), cv2.NORM_HAMMING
    if name == "akaze":
        # 非线性尺度空间 + Hessian 响应；默认阈值下候选点少于 SIFT/ORB
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    raise ValueError("unknown detector " + name)


def detect_all(gray, det):
    kps = det.detect(gray, None)
    pts = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
    resp = np.array([k.response for k in kps], dtype=np.float32)
    if len(kps) == 0:
        return pts, resp, None
    des = det.compute(gray, kps)[1]
    return pts, resp, des


# ---------- 选点策略 ----------
# External strategies (e.g. the budget-adaptive grid in journal_ext/bag.py)
# register themselves here: name -> callable(img, N, args) -> indices.
EXTRA_STRATEGIES = {}


def sel_topk(resp, N):
    order = np.argsort(-resp, kind="stable")
    return order[:N]


def cell_of(pts, w, h, G):
    cx = np.clip((pts[:, 0] / w * G).astype(int), 0, G - 1)
    cy = np.clip((pts[:, 1] / h * G).astype(int), 0, G - 1)
    return cy * G + cx


def quota_from_counts(counts, N, alpha, reserve):
    """保底：先给每个有候选点的格子 per = reserve*N/L 个点；其余按 候选点数^alpha 分配。"""
    live = counts > 0
    L = int(live.sum())
    q = np.zeros_like(counts, dtype=int)
    if L == 0:
        return q
    per = int(round(reserve * N)) // L
    q[:] = np.where(live, np.minimum(per, counts), 0)
    spare = counts - q
    rest = N - q.sum()
    w = counts.astype(np.float64) ** alpha
    while rest > 0 and spare.max() > 0:
        cap = np.where(spare > 0, w, 0.0)
        if cap.sum() <= 0:
            cap = spare.astype(np.float64)
        target = rest * cap / cap.sum()
        add = np.minimum(np.floor(target).astype(int), spare)  # 向下取整，保证不超预算
        q += add
        spare = counts - q
        rest = N - q.sum()
        if rest <= 0 or spare.max() <= 0:
            break
        frac = target - np.floor(target)
        cand = np.where(spare > 0)[0]
        if len(cand) == 0:
            break
        frac[spare <= 0] = -1.0
        k = min(rest, len(cand))
        pick = cand[np.argsort(-frac[cand])[:k]]
        q[pick] += 1
        spare = counts - q
        rest = N - q.sum()
    return q


def sel_grid(cells, resp, counts, N, G, alpha, reserve):
    q = quota_from_counts(counts, N, alpha, reserve)
    order = np.lexsort((-resp, cells))
    c_sorted = cells[order]
    start = np.searchsorted(c_sorted, np.arange(G * G), side="left")
    end = np.searchsorted(c_sorted, np.arange(G * G), side="right")
    sel = [order[a:a + min(q[c], b - a)] for c, (a, b) in enumerate(zip(start, end)) if q[c] > 0 and b > a]
    return np.concatenate(sel) if sel else np.zeros(0, dtype=int), q


def sel_anms(pts, resp, N, c=0.9, pool_cap=6000):
    """每点的抑制半径 = 到最近的、响应超过自身 c 倍的点的距离；取半径最大的 N 个。"""
    keep = np.arange(len(pts))
    if len(pts) > pool_cap:
        keep = np.argsort(-resp, kind="stable")[:pool_cap]
    p = pts[keep]
    r = resp[keep]
    order = np.argsort(-r, kind="stable")
    p, r = p[order], r[order]
    m = len(p)
    big = np.float32(1e9)
    radii = np.full(m, big, dtype=np.float32)
    thr = r * c
    for s in range(0, m, 512):
        e = min(s + 512, m)
        d = np.sqrt(((p[s:e, None, :] - p[None, :, :]) ** 2).sum(-1))
        stronger = r[None, :] > thr[s:e, None]
        stronger[np.arange(e - s), np.arange(s, e)] = False
        d[~stronger] = big
        radii[s:e] = d.min(1)
    rank = np.lexsort((-r, -radii))  # 半径大者优先，相同时响应高者优先
    return keep[order[rank[:N]]]


def sel_random(n, N, seed, key):
    """对照：从 n 个候选中无放回随机抽 N 个，随机流由 (seed, key) 决定，可复现。"""
    if N >= n:
        return np.arange(n)
    rng = np.random.default_rng([seed, int(key)])
    return np.sort(rng.choice(n, size=N, replace=False))


def sel_anms_fast(pts, resp, N, c=0.9, k0=32):
    """KD-tree 版 ANMS（与 sel_anms 的抑制半径定义完全相同，只换搜索方式）。

    做法：对每个点取 k 近邻，在其中找“响应 > c*r_i”的最近者；找不到的点
    （通常是局部强峰）退回暴力扫描。用于检验“ANMS 慢”是否只是实现问题。
    """
    from scipy.spatial import cKDTree

    m = len(pts)
    if m == 0:
        return np.zeros(0, dtype=int)
    if N >= m:
        return np.arange(m)
    tree = cKDTree(pts)
    k = min(max(k0, N + 8), m)
    d, idx = tree.query(pts, k=k)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    thr = resp * c
    stronger = resp[idx] > thr[:, None]
    stronger[:, 0] = False  # 自己距离为 0，排除
    has = stronger.any(1)
    first = np.argmax(stronger, axis=1)
    radii = np.full(m, np.inf, dtype=np.float64)
    rows = np.arange(m)
    radii[has] = d[rows[has], first[has]]
    miss = np.where(~has)[0]
    for i in miss:  # 少数强峰：退回暴力
        dd = np.linalg.norm(pts - pts[i], axis=1)
        s = resp > thr[i]
        s[i] = False
        if s.any():
            radii[i] = dd[s].min()
    order = np.lexsort((-resp, -radii))
    return order[:N]


def sel_quadtree(pts, resp, N, max_depth=14):
    """ORB-SLAM 式四叉树：沿较长边的中线递归二分，节点数达到 N（或每个节点至多一个点）时停止；每个叶节点保留最强点。

    与 ORBextractor::DistributeOctTree 一致：循环里 `if(lNodes.size() >= N) bFinish = true`，所以 N 个节点各出一个点，
    才真正起到空间分配作用。若一直分裂到每节点只剩一个点，再按响应取前 N，就退化成去重后的 top-k。"""
    idx_all = np.arange(len(pts))
    leaves = [idx_all] if len(idx_all) else []
    for _ in range(max_depth):
        nxt, changed = [], False
        for idx in leaves:
            if len(idx) <= 1:
                nxt.append(idx)
                continue
            p = pts[idx]
            lo, hi = p.min(0), p.max(0)
            ax = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1
            mid = (lo[ax] + hi[ax]) / 2.0
            left = idx[p[:, ax] <= mid]
            right = idx[p[:, ax] > mid]
            if len(left) == 0 or len(right) == 0:  # 点重合，无法再分
                nxt.append(idx)
            else:
                nxt += [left, right]
                changed = True
        leaves = nxt
        if len(leaves) >= N or not changed:
            break
    first = np.concatenate(leaves) if leaves else np.zeros(0, dtype=int)
    # 每个叶节点内响应最强者；叶节点按出现顺序排列，故按 (叶序, -响应) 稳定排序后取每组首个
    leaf_id = np.concatenate([np.full(len(l), i) for i, l in enumerate(leaves)]) if leaves else np.zeros(0, dtype=int)
    order = np.lexsort((-resp[first], leaf_id))
    first, leaf_id = first[order], leaf_id[order]
    reps = first[np.concatenate([[True], leaf_id[1:] != leaf_id[:-1]])] if len(first) else first
    reps = reps[np.argsort(-resp[reps], kind="stable")]
    if len(reps) >= N:
        return np.sort(reps[:N])
    # 不足 N 个时，用未选中最强者补足
    taken = np.zeros(len(pts), dtype=bool)
    taken[reps] = True
    fill = np.where(~taken)[0]
    fill = fill[np.argsort(-resp[fill], kind="stable")][:N - len(reps)]
    return np.sort(np.concatenate([reps, fill]))


# ---------- 匹配与评价 ----------
def project(H, pts):
    a = pts @ H.T
    return a[:, :2] / a[:, 2:3]


def corner_pts(w, h):
    return np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], dtype=np.float64)


def corner_error(H_est, H_gt, w, h):
    c = corner_pts(w, h)
    return float(np.linalg.norm(project(H_est, c) - project(H_gt, c), axis=1).mean())


def spread(pts_in, w, h):
    """空间覆盖度：凸包面积占图像面积的比例，以及相对质心的均方根半径（除以 sqrt(w*h)）。"""
    if pts_in is None or len(pts_in) < 3:
        return 0.0, 0.0
    p = np.asarray(pts_in, dtype=np.float32)
    area = float(cv2.contourArea(cv2.convexHull(p)) / float(w * h))
    rad = float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()) / np.sqrt(w * h))
    return area, rad


def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def acc(err, thr):
    return 1.0 if err <= 1e-12 else min(1.0, thr / err)


def auc(err, thr):
    return float(np.mean([acc(err, thr * k / 5.0) for k in range(1, 6)]))


# ---------- 主流程 ----------
def build_strategies(args):
    import os
    if os.environ.get("FAST_STRATS") == "1":
        st = [("topk", None, None)]
    else:
        st = [("topk", None, None), ("anms", None, None), ("random", None, None), ("quadtree", None, None)]
    for a in args.alphas:
        for r in (args.reserves if a > 0 else [0]):
            st.append((f"{'uniform' if a == 0 else 'tex'}_a{a:g}_r{r:g}", a, r))
    for name in EXTRA_STRATEGIES:
        st.append((name, None, None))
    return st


def select(img, name, args):
    pts, resp, cells, counts = img["pts"], img["resp"], img["cells"], img["counts"]
    N = min(args.budget, len(pts))
    if name == "topk":
        return sel_topk(resp, N), None
    if name == "anms":
        return sel_anms(pts, resp, N), None
    raise KeyError(name)


def run(args):
    strategies = build_strategies(args)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    seqs = list_sequences(args.data, args.seq_stride)
    for si, seq in enumerate(seqs):
        seq_dir = os.path.join(args.data, seq)
        det, norm = make_detector(args.detector)
        imgs = []
        Hgt = {}
        for i in range(1, 7):
            gray, s = load_gray(image_path(seq_dir, i), args.max_side)
            pts, resp, des = detect_all(gray, det)
            if des is None:
                des = np.zeros((0, 128), dtype=np.float32 if args.detector == "sift" else np.uint8)
            h, w = gray.shape
            cells = cell_of(pts, w, h, args.grid)
            counts = np.bincount(cells, minlength=args.grid ** 2)
            imgs.append(dict(w=w, h=h, scale=s, pts=pts, resp=resp, des=des, cells=cells, counts=counts))
        for j in range(2, 7):
            Hgt[j] = load_homography(os.path.join(seq_dir, f"H_1_{j}"), imgs[0]["scale"])
        subset = "illum" if seq.startswith("i_") else "view"
        # 选点缓存：(图像下标, 策略名) -> 选中的候选下标
        cache = {}
        for idx, img in enumerate(imgs):
            for name, alpha, reserve in strategies:
                t0 = time.perf_counter()
                if alpha is None and name in ("topk", "anms"):
                    sel, _ = select(img, name, args)
                elif alpha is None and name == "random":
                    sel = sel_random(len(img["pts"]), min(args.budget, len(img["pts"])), args.seed, si * 10 + idx)
                elif alpha is None and name == "quadtree":
                    sel = sel_quadtree(img["pts"], img["resp"], min(args.budget, len(img["pts"])))
                elif alpha is None and name in EXTRA_STRATEGIES:
                    sel = EXTRA_STRATEGIES[name](img, min(args.budget, len(img["pts"])), args)
                else:
                    sel, _ = sel_grid(img["cells"], img["resp"], img["counts"],
                                      min(args.budget, len(img["pts"])), args.grid, alpha, reserve)
                t_sel = (time.perf_counter() - t0) * 1000.0
                cache[(idx, name)] = (sel, t_sel)
        ref = imgs[0]
        for j in range(2, 7):
            tgt = imgs[j - 1]
            c = corner_pts(ref["w"], ref["h"])
            gt_shift = float(np.linalg.norm(project(Hgt[j], c) - project(np.eye(3), c), axis=1).mean())
            for name, _, _ in strategies:
                sel1, t_sel1 = cache[(0, name)]
                sel2, t_sel2 = cache[(j - 1, name)]
                t0 = time.perf_counter()
                good = match_pair(ref["des"][sel1], tgt["des"][sel2], args.ratio, norm)
                t_match = (time.perf_counter() - t0) * 1000.0
                # 多个 RANSAC 随机种子取平均，避免单次结果的偶然性
                est = [estimate(ref["pts"][sel1], tgt["pts"][sel2], good, args.ransac_thr, args.seed + k)
                       for k in range(args.seeds)]
                errs = np.array([np.inf if H is None else corner_error(H, Hgt[j], ref["w"], ref["h"]) for H, _, _ in est], dtype=np.float64)
                n_in = max(k_in for _, k_in, _ in est)
                err = float(np.median(errs))
                # 机制指标取“误差居中的那个种子”的内点集
                Hk, k_in, mk = est[int(np.argsort(errs, kind="stable")[len(errs) // 2])]
                if mk is not None and mk.sum() >= 3:
                    qi = np.array([m.queryIdx for m in good])
                    inl_ref = ref["pts"][sel1[qi[mk]]]
                else:
                    inl_ref = None
                hull_in, rad_in = spread(inl_ref, ref["w"], ref["h"])
                hull_sel, rad_sel = spread(ref["pts"][sel1], ref["w"], ref["h"])
                rows.append(dict(
                    detector=args.detector, max_side=args.max_side, budget=args.budget, seeds=args.seeds,
                    seq=seq, subset=subset, pair=f"1-{j}", strategy=name, n_pts=int(len(sel1)),
                    n_cand_ref=int(len(ref["pts"])), n_cand_tgt=int(len(tgt["pts"])),
                    gini_ref=gini(ref["counts"]), empty_ref=float((ref["counts"] == 0).mean()),
                    gt_shift=gt_shift, n_matches=len(good), n_inliers=n_in,
                    inlier_hull=hull_in, inlier_rms=rad_in, sel_hull=hull_sel, sel_rms=rad_sel,
                    budget_ratio=(args.budget / float(min(len(ref["pts"]), len(tgt["pts"]))) if min(len(ref["pts"]), len(tgt["pts"])) > 0 else np.inf),
                    t_select_ms=t_sel1 + t_sel2, t_match_ms=t_match, corner_err=err,
                    acc3=float(np.mean([acc(e, 3.0) for e in errs])), acc5=float(np.mean([acc(e, 5.0) for e in errs])),
                    acc10=float(np.mean([acc(e, 10.0) for e in errs])),
                    auc3=float(np.mean([auc(e, 3.0) for e in errs])), auc5=float(np.mean([auc(e, 5.0) for e in errs])),
                    auc10=float(np.mean([auc(e, 10.0) for e in errs])),
                    fail=float(np.mean([np.isinf(e) or e > 10.0 for e in errs])),
                ))
        print(f"{seq} done", flush=True)
    return rows


def match_pair(des1, des2, ratio, norm):
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []
    bf = cv2.BFMatcher(norm)
    matches = bf.knnMatch(des1, des2, k=2)
    return [m for m, n in matches if m.distance < ratio * n.distance]


def estimate(pts1, pts2, good, ransac_thr, seed):
    if len(good) < 4:
        return None, 0, None
    src = np.float32([pts1[m.queryIdx] for m in good])
    dst = np.float32([pts2[m.trainIdx] for m in good])
    cv2.setRNGSeed(seed)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thr, None, 2000, 0.995)
    if H is None:
        return None, 0, None
    return H, int(mask.sum()), mask.ravel().astype(bool)


# ---------- 汇总 ----------
def summarize(rows, args):
    names = [s[0] for s in build_strategies(args)]
    for r in rows:
        r["_err"] = r["corner_err"] if np.isfinite(r["corner_err"]) else np.nan
    pairs = {}
    for r in rows:
        pairs.setdefault((r["seq"], r["pair"]), {})[r["strategy"]] = r
    gini_med = float(np.median([v["topk"]["gini_ref"] for v in pairs.values()]))
    shift_med = float(np.median([v["topk"]["gt_shift"] for v in pairs.values()]))

    def boot_ci(d, n=2000, seed=0):
        d = np.asarray(d, dtype=np.float64)
        if len(d) == 0:
            return (np.nan, np.nan)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(d), size=(n, len(d)))
        means = d[idx].mean(1)
        return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))

    def block(label, flt):
        out = []
        for name in names:
            v = [p[name] for p in pairs.values() if flt(p)]
            if not v:
                continue
            base = [p["topk"] for p in pairs.values() if flt(p)]
            d5 = np.array([a["acc5"] - b["acc5"] for a, b in zip(v, base)])
            lo, hi = boot_ci(d5)
            if "uniform_a0_r0" in name:
                u_lo = u_hi = 0.0
            else:
                uni = [p["uniform_a0_r0"] for p in pairs.values() if flt(p) and "uniform_a0_r0" in p]
                vu = [p[name] for p in pairs.values() if flt(p) and "uniform_a0_r0" in p]
                du = np.array([a["acc5"] - b["acc5"] for a, b in zip(vu, uni)])
                u_lo, u_hi = boot_ci(du)
            errs = np.array([r["_err"] for r in v])
            out.append(dict(
                block=label, detector=args.detector, max_side=args.max_side, budget=args.budget, seeds=args.seeds,
                strategy=name, n=len(v), mean_pts=float(np.mean([r["n_pts"] for r in v])),
                median_err=float(np.nanmedian(errs)) if np.isfinite(errs).any() else np.nan,
                auc3=float(np.mean([r["auc3"] for r in v])), auc5=float(np.mean([r["auc5"] for r in v])),
                auc10=float(np.mean([r["auc10"] for r in v])), fail_rate=float(np.mean([r["fail"] for r in v])),
                mean_inliers=float(np.mean([r["n_inliers"] for r in v])),
                inlier_hull=float(np.mean([r["inlier_hull"] for r in v])), sel_hull=float(np.mean([r["sel_hull"] for r in v])),
                sel_ms=float(np.mean([r["t_select_ms"] for r in v])),
                d_acc5_vs_topk=float(d5.mean()), d_acc5_lo=lo, d_acc5_hi=hi, d_acc5_vs_uni_lo=u_lo, d_acc5_vs_uni_hi=u_hi,
            ))
        return out

    summary = block("all", lambda p: True)
    summary += block("illum", lambda p: p["topk"]["subset"] == "illum")
    summary += block("view", lambda p: p["topk"]["subset"] == "view")
    summary += block("low_gini", lambda p: p["topk"]["gini_ref"] <= gini_med)
    summary += block("high_gini", lambda p: p["topk"]["gini_ref"] > gini_med)
    summary += block("easy", lambda p: p["topk"]["gt_shift"] <= shift_med)
    summary += block("hard", lambda p: p["topk"]["gt_shift"] > shift_med)
    for s in summary:
        s["gini_median"] = gini_med
        s["shift_median"] = shift_med
    return summary


def print_summary(summary):
    print(f"{'block':<10}{'strategy':<17}{'n':>5}{'pts':>7}{'medErr':>8}{'auc3':>7}{'auc5':>7}{'auc10':>7}{'fail':>6}{'inl':>7}{'sel_ms':>8}{'vs_topk':>22}{'vs_uniform':>16}")
    for s in summary:
        print(f"{s['block']:<10}{s['strategy']:<17}{s['n']:>5}{s['mean_pts']:>7.0f}{s['median_err']:>8.2f}{s['auc3']:>7.3f}{s['auc5']:>7.3f}"
              f"{s['auc10']:>7.3f}{s['fail_rate']:>6.3f}{s['mean_inliers']:>7.1f}{s['sel_ms']:>8.1f}"
              f"{s['d_acc5_vs_topk']:>+8.3f}[{s['d_acc5_lo']:>+6.3f},{s['d_acc5_hi']:>+6.3f}]"
              f"[{s['d_acc5_vs_uni_lo']:>+6.3f},{s['d_acc5_vs_uni_hi']:>+6.3f}]")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def parse():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data", default=os.path.join(here, "data", "hpatches-sequences-release"))
    ap.add_argument("--out", default=os.path.join(here, "results"))
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--reserves", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    ap.add_argument("--max-side", type=int, default=480)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--ransac-thr", type=float, default=3.0)
    ap.add_argument("--seq-stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help="RANSAC 随机种子个数")
    ap.add_argument("--detector", choices=["sift", "orb", "akaze"], default="sift")
    ap.add_argument("--tag", default="pilot")
    return ap.parse_args()


def main():
    args = parse()
    t0 = time.time()
    rows = run(args)
    write_csv(os.path.join(args.out, f"{args.tag}_pairs.csv"), rows, list(rows[0].keys()))
    summary = summarize(rows, args)
    write_csv(os.path.join(args.out, f"{args.tag}_summary.csv"), summary, list(summary[0].keys()))
    print_summary(summary)
    print(f"elapsed {time.time() - t0:.1f}s, {len(rows)} rows")


if __name__ == "__main__":
    main()
