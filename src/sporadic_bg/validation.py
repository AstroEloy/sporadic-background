"""The validation battery: a synthetic sample against held-out real orbits.

Every statistic is read against the floor set by two real samples of the
same catalogue (the training half against the test half, or a null
distribution of random pairs of real samples):

  marginals     K-S distance between the test half and a synthetic sample
                5x its size, for q, e, i, node, w, v_g and 1/a, against the
                95th percentile of the null (null_ks)
  chi2          Pele & Werman distance of the omega-q histogram (62 x 62 bins,
                as in Jopek 2021), over its value for two real halves
  twod          2D K-S (Fasano & Franceschini 1987) on the ten element pairs,
                2500 orbits, 4 repetitions, over the two-half value
  memorisation  median nearest-neighbour D_SH from the synthetic orbits to the
                training half over the same from the test half (1: as far as an
                independent sample; 0: copies), and the fraction of synthetic
                orbits closer than the test half's 5th percentile
  nodes         fraction with a node within 0.05 au of the Earth's orbit
  thresholds    D* = 5th percentile of the nearest-neighbour D_SH among N orbits
                of one inclination band, at N = 4000 (4 subsamples) and at the
                size of the band, synthetic over observed

Random draws are keyed by text: seed(*key) is the crc32 of repr(key), so any
result can be reproduced from its key.
"""
from __future__ import annotations

import itertools
import os
import zlib
from multiprocessing import Pool

import numpy as np
from scipy import stats

from . import metrics as M

ELEM = ["q", "e", "i", "node", "w"]
COLS = ELEM + ["vg", "inva"]
PAIRS = list(itertools.combinations(["q", "e", "i", "w", "node"], 2))
BANDS = {"i<30": lambda i: i < 30,
         "30<i<90": lambda i: (i >= 30) & (i <= 90),
         "i>90": lambda i: i > 90}
BIG = 5
A_E, E_E, LPERI_E = 1.00000011, 0.01671, 102.937          # Earth's orbit for the node test
PROCS = int(os.environ.get("NN_PROCS", 4))


def seed(*key):
    return zlib.crc32(repr(key).encode())


# ------------------------------------------------- nearest neighbours (D_SH)
_G = {}


def _init(X, R, same):
    _G.update(X=X, R=R, same=same)


def _rows(se):
    s, e = se
    D = M.d_sh(_G["X"][s:e], _G["R"])
    if _G["same"]:
        D[np.arange(e - s), np.arange(s, e)] = np.inf
    return s, D.min(1)


def nearest(X, R, same=False, chunk=400, processes=None):
    """Nearest-neighbour D_SH from each row of X to the rows of R (float32)."""
    X = np.ascontiguousarray(X, np.float32)
    R = np.ascontiguousarray(R, np.float32)
    jobs = [(s, min(s + chunk, len(X))) for s in range(0, len(X), chunk)]
    with Pool(processes or PROCS, initializer=_init, initargs=(X, R, same)) as p:
        res = p.map(_rows, jobs)
    out = np.empty(len(X), np.float32)
    for s, v in res:
        out[s:s + len(v)] = v
    return out


def E(df):
    return df[ELEM].to_numpy(np.float32)


def dstar(X, n, key, reps=4, f=5.0):
    """Mean over repetitions of the f-th percentile nearest-neighbour D_SH at size n."""
    v = []
    for r in range(reps):
        if n < len(X):
            idx = np.random.default_rng(seed(key, n, r)).choice(len(X), n, replace=False)
            sub = X[idx]
        else:
            sub = X
        v.append(float(np.percentile(nearest(sub, sub, same=True).astype(float), f)))
        if n >= len(X):
            break
    return float(np.mean(v)), v


# ------------------------------------------------------------ statistics
RANGES = {"e": (0.0, 1.0), "q": (0.0, 1.068), "i": (0.0, 180.0), "w": (0.0, 360.0), "node": (0.0, 360.0)}


def chi2_distance(P, Q, cols=("w", "q"), n_bins=62, ranges=RANGES):
    """Pele & Werman histogram distance (Jopek 2021, Eq. 1)."""
    cx, cy = cols
    ex = np.linspace(*ranges[cx], n_bins + 1)
    ey = np.linspace(*ranges[cy], n_bins + 1)
    hp = np.histogram2d(P[cx], P[cy], bins=[ex, ey])[0]
    hq = np.histogram2d(Q[cx], Q[cy], bins=[ex, ey])[0]
    s = hp + hq
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (hp - hq) ** 2 / s
    return 0.5 * float(np.nansum(np.where(s > 0, t, 0.0)))


def _quadrant_fractions(px, py, x, y):
    gx = x[None, :] > px[:, None]
    gy = y[None, :] > py[:, None]
    n = x.size
    return ((gx & gy).sum(axis=1) / n, (~gx & gy).sum(axis=1) / n,
            (~gx & ~gy).sum(axis=1) / n, (gx & ~gy).sum(axis=1) / n)


def ks2d2s(x1, y1, x2, y2, chunk=512):
    """Two-sample 2D K-S (Fasano & Franceschini 1987). Returns (D, p)."""
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))

    def max_disc(px, py):
        best = 0.0
        for s in range(0, px.size, chunk):
            qx, qy = px[s:s + chunk], py[s:s + chunk]
            a1, b1, c1, d1 = _quadrant_fractions(qx, qy, x1, y1)
            a2, b2, c2, d2 = _quadrant_fractions(qx, qy, x2, y2)
            best = max(best, float(np.max(np.abs(np.stack([a1 - a2, b1 - b2, c1 - c2, d1 - d2])))))
        return best

    D = 0.5 * (max_disc(x1, y1) + max_disc(x2, y2))
    n1, n2 = x1.size, x2.size
    n = n1 * n2 / (n1 + n2)
    r1 = np.corrcoef(x1, y1)[0, 1]
    r2 = np.corrcoef(x2, y2)[0, 1]
    rr = np.sqrt(1.0 - 0.5 * (r1 ** 2 + r2 ** 2))
    z = np.sqrt(n) * D / (1.0 + rr * (0.25 - 0.75 / np.sqrt(n)))
    return D, float(stats.kstwobign.sf(z))


def chi2(A, B, S):
    fl, d = chi2_distance(A, B), chi2_distance(A, S)
    return dict(floor=fl, D=d, ratio=d / fl)


def twod(A, B, S, n=2500, reps=4):
    out = {}
    for cx, cy in PAIRS:
        fl, d = [], []
        for r in range(reps):
            As = A.sample(n, random_state=1000 + r)
            Bs = B.sample(n, random_state=2000 + r)
            Ss = S.sample(n, random_state=2000 + r)
            fl.append(ks2d2s(As[cx].values, As[cy].values, Bs[cx].values, Bs[cy].values)[0])
            d.append(ks2d2s(As[cx].values, As[cy].values, Ss[cx].values, Ss[cy].values)[0])
        out["%s-%s" % (cx, cy)] = dict(floor=float(np.mean(fl)), D=float(np.mean(d)),
                                       ratio=float(np.mean(d) / np.mean(fl)))
    return out


def r_earth(lon):
    lon = np.radians(np.asarray(lon, float) - LPERI_E)
    return A_E * (1.0 - E_E ** 2) / (1.0 + E_E * np.cos(lon))


def nodal(S):
    """Distance of the nearer node from the Earth's orbit: median and the
    fractions within 0.01 and 0.05 au."""
    q, e = S.q.to_numpy(float), S.e.to_numpy(float)
    c = np.cos(np.radians(S.w.to_numpy(float)))
    nd = S.node.to_numpy(float)
    p = q * (1 + e)
    d = np.minimum(np.abs(p / (1 + e * c) - r_earth(nd)), np.abs(p / (1 - e * c) - r_earth(nd + 180.0)))
    d = d[np.isfinite(d)]
    return dict(median=float(np.median(d)), f01=float(np.mean(d <= 0.01)), f05=float(np.mean(d <= 0.05)))


def thresholds(Ref, S, tag, n=4000, reps=4):
    out = {}
    for b, sel in BANDS.items():
        R = E(Ref[sel(Ref.i.values)])
        X = E(S[sel(S.i.values)])
        o, _ = dstar(R, n, ("ref", b), reps)
        s, _ = dstar(X, n, (tag, b), reps)
        out[b] = dict(observed=o, synthetic=s, ratio=s / o)
    return out


def scale(full, S_big, tag):
    """Threshold at the size of each band, no subsampling."""
    out = {}
    for b, sel in [("all", lambda i: np.ones(len(i), bool))] + list(BANDS.items()):
        F = E(full[sel(full.i.values)])
        X = E(S_big[sel(S_big.i.values)])
        n = min(len(F), len(X))
        o, _ = dstar(F, n, ("full", b), reps=1)
        s, _ = dstar(X, n, (tag, "big", b), reps=1)
        out[b] = dict(n=int(n), observed=o, synthetic=s, ratio=s / o)
    return out


def null_ks(catalogue, n, key, reps=200, cols=COLS):
    """K-S null: mean and 95th percentile over `reps` pairs of disjoint random
    samples of n orbits of the catalogue."""
    rng = np.random.default_rng(seed(key))
    D = {c: [] for c in cols}
    for _ in range(reps):
        idx = rng.choice(len(catalogue), 2 * n, replace=False)
        a, b = catalogue.iloc[idx[:n]], catalogue.iloc[idx[n:]]
        for c in cols:
            D[c].append(stats.ks_2samp(a[c], b[c]).statistic)
    return {c: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95))) for c, v in D.items()}


def nn_stats(elem, chunk=2000, seed_=0, n_max=6000):
    """Mean nearest-neighbour D_SH (NN_N) and its entropy H_N (Jopek 2021)."""
    rng = np.random.default_rng(seed_)
    if len(elem) > n_max:
        elem = elem[rng.choice(len(elem), n_max, replace=False)]
    n = len(elem)
    best = np.full(n, np.inf)
    for s in range(0, n, chunk):
        blk = M.d_sh(elem[s:s + chunk], elem)
        for k in range(blk.shape[0]):
            blk[k, s + k] = np.inf
        best[s:s + chunk] = blk.min(axis=1)
    good = np.isfinite(best) & (best > 0)
    H = np.mean(np.log(n * best[good])) + np.log(2) + 0.5772156649015329
    return float(best[good].mean()), float(H)


def cross_stats(a, b, chunk=2000, seed_=0, n_max=6000):
    """Mean over a of the smallest D_SH to any orbit of b (OS_N, Vida et al. 2017)."""
    rng = np.random.default_rng(seed_)
    if len(a) > n_max:
        a = a[rng.choice(len(a), n_max, replace=False)]
    if len(b) > n_max:
        b = b[rng.choice(len(b), n_max, replace=False)]
    out = np.empty(len(a))
    for s in range(0, len(a), chunk):
        out[s:s + chunk] = M.d_sh(a[s:s + chunk], b).min(axis=1)
    return float(out.mean())


def evaluate(tag, train, test, floor_ref, null, model, seed_tag=None, verbose=True):
    """One cross-fitted evaluation of a model already fitted on `train`,
    judged against `test`; `floor_ref` is the second real sample for the
    chi^2 and 2D floors (the training half itself for CAMS)."""
    st = seed_tag or tag
    m = model
    S = m.sample(len(test), np.random.default_rng(seed(st, "S")))
    Sb = m.sample(BIG * len(test), np.random.default_rng(seed(st, "big")))
    cols = [c for c in COLS if c in Sb.columns]
    D = {c: float(stats.ks_2samp(test[c], Sb[c]).statistic) for c in cols}
    ab = nearest(E(test), E(train)).astype(float)
    sb = nearest(E(S), E(train)).astype(float)
    r = dict(tag=tag, h=getattr(m, "h", None), n_train=len(train), n_test=len(test),
             marginals={c: dict(D=D[c], ratio=D[c] / null[c]["mean"], passed=bool(D[c] < null[c]["p95"]))
                        for c in cols},
             chi2=float(chi2(test, floor_ref, S)["ratio"]),
             twod=[float(v["ratio"]) for v in twod(test, floor_ref, S).values()],
             memorisation=float(np.median(sb) / np.median(ab)),
             frac_below_p5=float(np.mean(sb < np.percentile(ab, 5))),
             nodes=float(nodal(S)["f05"]),
             dstar4000={b: float(v["ratio"]) for b, v in thresholds(test, S, st).items()},
             dstar_n={b: float(v["ratio"]) for b, v in scale(test, S, st + "/n").items() if b != "all"})
    if hasattr(m, "diag"):
        r["calibration"] = m.diag
    if verbose:
        print("%-16s mem %.3f | fails: %-14s | chi2 %.2f | 2D max %.2f | D*(4000) %s | D*(N) %s"
              % (tag, r["memorisation"],
                 ",".join(c for c in cols if not r["marginals"][c]["passed"]) or "-",
                 r["chi2"], max(r["twod"]),
                 " ".join("%.3f" % v for v in r["dstar4000"].values()),
                 " ".join("%.3f" % v for v in r["dstar_n"].values())), flush=True)
    return r
