"""Budget-Adaptive Grid (BAG) keypoint selection.

Motivation
----------
The fixed 8x8 grid tested in the conference paper fails when the budget is
smaller than the number of cells (N=32 -> half a point per cell).  BAG chooses
the grid granularity from the budget itself, allocates at least one point to
every non-empty cell when possible, and distributes the remainder according to

    w_c = n_c ** alpha * r_c ** beta

where n_c is the number of candidates in cell c and r_c is a reliability score
(mean response of the strongest few candidates, normalised by the global max).

All parameters are explicit so that they can be tuned on validation sequences.
"""
import numpy as np


def choose_grid(N, points_per_cell=2.0, gmin=2, gmax=16):
    g = int(round((N / float(points_per_cell)) ** 0.5))
    return max(gmin, min(gmax, g))


def _cells(pts, w, h, G):
    cx = np.clip((pts[:, 0] / w * G).astype(int), 0, G - 1)
    cy = np.clip((pts[:, 1] / h * G).astype(int), 0, G - 1)
    return cy * G + cx


def choose_grid_density(pts, w, h, N, gmin=2, gmax=16):
    """Finest grid whose number of non-empty cells does not exceed N.

    This guarantees at least one point per occupied cell, which is exactly the
    condition the fixed 8x8 grid violates when N=32.
    """
    for G in range(gmax, gmin - 1, -1):
        if np.unique(_cells(pts, w, h, G)).size <= N:
            return G
    return gmin


def _cell_reliability(cells, resp, counts, G):
    """Mean of the top-3 responses in each cell, normalised to [0, 1]."""
    r = np.zeros(G * G, dtype=np.float64)
    if len(resp) == 0:
        return r
    order = np.lexsort((-resp, cells))
    c_sorted = cells[order]
    r_sorted = resp[order]
    starts = np.searchsorted(c_sorted, np.arange(G * G), side="left")
    ends = np.searchsorted(c_sorted, np.arange(G * G), side="right")
    for c in range(G * G):
        a, b = starts[c], ends[c]
        if b > a:
            r[c] = float(r_sorted[a:min(b, a + 3)].mean())
    mx = r.max()
    return r / mx if mx > 0 else r


def _quota(counts, weights, N):
    """Allocate N points: floor of one per non-empty cell, then proportional."""
    q = np.zeros_like(counts, dtype=int)
    live = counts > 0
    if not live.any():
        return q
    if N >= int(live.sum()):
        q[live] = 1
    rest = N - int(q.sum())
    spare = counts - q
    while rest > 0 and spare.max() > 0:
        cap = np.where(spare > 0, weights, 0.0)
        if cap.sum() <= 0:
            cap = spare.astype(np.float64)
        target = rest * cap / cap.sum()
        add = np.minimum(np.floor(target).astype(int), spare)
        q += add
        spare = counts - q
        rest = N - int(q.sum())
        if rest <= 0 or spare.max() <= 0:
            break
        frac = target - np.floor(target)
        cand = np.where(spare > 0)[0]
        if len(cand) == 0:
            break
        k = min(rest, len(cand))
        pick = cand[np.argsort(-frac[cand])[:k]]
        q[pick] += 1
        spare = counts - q
        rest = N - int(q.sum())
    return q


def _gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def select_bag(img, N, points_per_cell=2.0, alpha=0.5, beta=0.5, gmax=16, mode="auto", thr=0.55):
    pts, resp, counts = img["pts"], img["resp"], img["counts"]
    w, h = img["w"], img["h"]
    if mode == "density":
        G = choose_grid_density(pts, w, h, N, gmax=gmax)
    elif mode == "k":
        G = choose_grid(N, points_per_cell=points_per_cell, gmax=gmax)
    else:
        # Clustered candidate distributions (high Gini) are exactly where the
        # classical uniform grid is known to work; there BAG keeps it. For
        # already-spread distributions BAG coarsens the grid so that strong
        # points are not wasted on empty cells.
        c16 = np.bincount(_cells(pts, w, h, 16), minlength=256)
        if _gini(c16) > thr:
            import pilot
            c8 = _cells(pts, w, h, 8)
            return pilot.sel_grid(c8, resp, np.bincount(c8, minlength=64), N, 8, 0.0, 0.0)[0]
        G = choose_grid(N, points_per_cell=points_per_cell, gmax=gmax)
    cells = _cells(pts, w, h, G)
    counts = np.bincount(cells, minlength=G * G)
    r = _cell_reliability(cells, resp, counts, G)
    weights = (counts.astype(np.float64) ** alpha) * (r ** beta)
    q = _quota(counts, weights, N)

    order = np.lexsort((-resp, cells))
    c_sorted = cells[order]
    starts = np.searchsorted(c_sorted, np.arange(G * G), side="left")
    ends = np.searchsorted(c_sorted, np.arange(G * G), side="right")
    sel = []
    for c in range(G * G):
        if q[c] > 0 and ends[c] > starts[c]:
            sel.append(order[starts[c]:starts[c] + min(q[c], ends[c] - starts[c])])
    sel = np.concatenate(sel) if sel else np.zeros(0, dtype=int)
    if len(sel) < N:  # top up with the strongest remaining candidates
        taken = np.zeros(len(pts), dtype=bool)
        taken[sel] = True
        rest = np.where(~taken)[0]
        rest = rest[np.argsort(-resp[rest], kind="stable")][:N - len(sel)]
        sel = np.concatenate([sel, rest])
    return sel[:N]


# pilot.py registers external strategies through this hook.
def make_selector(**params):
    def _sel(img, N, args):
        return select_bag(img, N, **params)
    return _sel
