"""The tests of Jopek (2021, A&A 645, A82, Sects. 4.2.2-4.3.2) applied as he applied them
(Appendix B.7 of the paper; design and decision rule in results/jopek_tests/PROTOCOL.md,
written before any VERA sample was drawn).

The 58 029 CAMS orbits, in the order of the loader of Vida et al. (2017), which is
that of solar longitude, are split by the parity of their ordinal number into CAMSA
and CAMSB (29 014 orbits each; his CAMSA is our CAMSB). A generator is fitted on one
half and its samples of 29 014 orbits are compared with that half by his tests:
one-dimensional chi^2 and K-S tests of q, e, i, omega and node, the chi^2 histogram
distance and the two-dimensional K-S test of the ten pairs of elements (62 bins per
element), with Python versions of the Numerical Recipes routines he used (chstwo,
kstwo, ks2d2s, probks), and NN_N and H_N with D_SH, D_H and rho_1 at full size.
Added after the confirmation; the files of the confirmation are unchanged.

    python scripts/jopek_tests.py split
    python scripts/jopek_tests.py check2d
    python scripts/jopek_tests.py gen vera|me4|kdns|boot A|B
    python scripts/jopek_tests.py stats NAME A|B      (NAME: camsB, vera_A_s0, ...)
    python scripts/jopek_tests.py nn NAME
    python scripts/jopek_tests.py summary

Environment: KDNS_DIR (a copy of github.com/dvida/GenMeteorSporadics, with
CAMS-v2-2013.csv), SPORADIC_DATA (cams.csv, only to check the order),
SPORADIC_RESULTS (JSON output in results/jopek_tests), SPORADIC_MODELS (fits and
samples in models/jopek_tests), CV_PROCS, NN_PROCS.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import special, stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C                                                   # noqa: E402

OUT = os.path.join(C.RESULTS, "jopek_tests")
SAMPLES = os.path.join(C.MODELS, "jopek_tests")
VIDA = os.environ.get("KDNS_DIR", "GenMeteorSporadics")
CANON = os.path.join(C.DATA, "cams.csv")
PROCS = int(os.environ.get("NN_PROCS", 4))
N = 29014
SEEDS = (0, 1, 2, 3, 4)

from sporadic_bg import metrics as M                                  # noqa: E402
from sporadic_bg import validation as V                               # noqa: E402

ELEMS = ["q", "e", "i", "w", "node"]
RANGES = V.RANGES                     # e [0,1), q [0,1.068), i [0,180), w and node [0,360): Jopek's
PAIRS = [("q", "w"), ("q", "e"), ("q", "i"), ("q", "node"), ("e", "w"), ("e", "i"), ("e", "node"),
         ("w", "node"), ("w", "i"), ("i", "node")]                    # the order of his Table 4
LAB = dict(q="q", e="e", i="i", w="ω", node="Ω")

# his published values (Tables 2-5), p in per cent
JOPEK = {
    "CAMSB": dict(chi1=[45.7, 35.3, 68.1, 80.2, 100.0], ks1=[33.1, 98.4, 78.8, 31.1, 95.9],
                  chi2d=[751, 1193, 1820, 1915, 1522, 1402, 1510, 1890, 1803, 1992],
                  ks2d=[46.9, 48.4, 38.7, 23.8, 31.9, 60.0, 60.0, 34.0, 25.7, 46.9],
                  nn=[0.097, 0.098, 0.106], H=[9.076, 9.086, 9.161], osn=0.096, chi_wq=760),
    "CAMSA": dict(nn=[0.097, 0.098, 0.106], H=[9.077, 9.087, 9.161]),
    "ME4": dict(chi1=[0.0, 97.1, 98.3, 100.0, 100.0], ks1=[0.0, 65.2, 50.8, 88.2, 58.9],
                chi2d=[1743, 2566, 2755, 1989, 2656, 2586, 1521, 2477, 3101, 2082],
                ks2d=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.9, 0.0, 0.0, 0.0],
                nn=[0.113, 0.114, 0.121], H=[9.245, 9.243, 9.324]),
    "KDns": dict(chi1=[0.0, 0.0, 35.7, 0.7, 99.9], ks1=[0.0, 0.0, 0.0, 0.8, 87.2],
                 chi2d=[3010, 2148, 1515, 1120, 2277, 2191, 2018, 1551, 1732, 1617],
                 ks2d=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.6, 0.0, 0.1],
                 nn=[0.097, 0.096, 0.104], H=[9.098, 9.090, 9.172], osn=0.089, chi_wq=3103),
}


def path(name):
    """JSON and text results in OUT; samples, halves and fits in SAMPLES."""
    d = OUT if name.endswith((".json", ".txt")) else SAMPLES
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def dump(obj, p):
    tmp = p + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, p)


# ------------------------------------------------------------------ data
def split():
    from sporadic_bg.catalogues import clean_cams
    L = clean_cams(os.path.join(VIDA, "CAMS-v2-2013.csv"), canonical_order=False)
    n = len(L)
    print("orbits in the loader's order:", n)
    C = pd.read_csv(CANON)
    P = L.iloc[np.random.default_rng(0).permutation(n)].reset_index(drop=True)
    same = all(np.allclose(P[c].to_numpy(float), C[c].to_numpy(float)) for c in ("q", "e", "i", "node", "w", "sol"))
    print("same orbits and order as the canonical cams.csv after rng(0) permutation:", same)
    s = L.sol.to_numpy(float)
    print("loader order already sorted by solar longitude: %.4f of steps non-decreasing" % np.mean(np.diff(s) >= 0))
    o = np.argsort(s, kind="mergesort")
    print("solar longitudes shared by more than one orbit: %d" % (len(s) - len(np.unique(s))))
    posA = o[1::2]                    # even ordinal numbers (1-based)
    posB = o[0::2][:N]                # odd ordinal numbers, first 29 014
    assert len(posA) == N and len(posB) == N
    np.save(path("posA.npy"), posA)
    np.save(path("posB.npy"), posB)
    L.iloc[posA].reset_index(drop=True).to_csv(path("camsA.csv"), index=False)
    L.iloc[posB].reset_index(drop=True).to_csv(path("camsB.csv"), index=False)
    L.iloc[o[0::2][N:]].to_csv(path("camsB_dropped.csv"), index=False)
    print("CAMSA %d, CAMSB %d (one odd-numbered orbit dropped, sol %.4f)" % (len(posA), len(posB), s[o[0::2][N:]][0]))


def load(name):
    return pd.read_csv(path(name + ".csv"))


# ------------------------------------------------- Numerical Recipes routines
def probks(alam):
    """NR probks (Kolmogorov Q), EPS1 = 1e-3, EPS2 = 1e-8; 1.0 if the series does not converge."""
    a2, fac, s, termbf = -2.0 * alam * alam, 2.0, 0.0, 0.0
    for j in range(1, 101):
        term = fac * np.exp(a2 * j * j)
        s += term
        if abs(term) <= 1e-3 * termbf or abs(term) <= 1e-8 * s:
            return s
        fac, termbf = -fac, abs(term)
    return 1.0


def kstwo(a, b):
    """NR kstwo, with its loop (and so its treatment of ties)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    n1, n2 = len(a), len(b)
    j1 = j2 = 0
    fn1 = fn2 = d = 0.0
    al, bl = a.tolist(), b.tolist()
    while j1 < n1 and j2 < n2:
        d1, d2 = al[j1], bl[j2]
        if d1 <= d2:
            j1 += 1
            fn1 = j1 / n1
        if d2 <= d1:
            j2 += 1
            fn2 = j2 / n2
        dt = abs(fn2 - fn1)
        if dt > d:
            d = dt
    en = np.sqrt(n1 * n2 / (n1 + n2))
    return d, probks((en + 0.12 + 0.11 / en) * d)


def chstwo(b1, b2, knstrn=1):
    """NR chstwo on two arrays of counts (equal totals)."""
    b1, b2 = np.ravel(b1).astype(float), np.ravel(b2).astype(float)
    m = (b1 + b2) > 0
    df = b1.size - knstrn - int(np.sum(~m))
    chsq = float(np.sum((b1[m] - b2[m]) ** 2 / (b1[m] + b2[m])))
    return chsq, df, float(special.gammaincc(0.5 * df, 0.5 * chsq))


RANGES_Q = dict(RANGES, q=(0.0, 1.0167))   # q up to its largest value: reproduces his Table 4 exactly


def hist1(x, c, nb=62, rng=RANGES):
    return np.histogram(x, np.linspace(*rng[c], nb + 1))[0]


def hist2(P, cx, cy, nb=62, rng=RANGES):
    ex, ey = np.linspace(*rng[cx], nb + 1), np.linspace(*rng[cy], nb + 1)
    return np.histogram2d(P[cx], P[cy], bins=[ex, ey])[0]


# --------------------------------------------- 2D K-S with sorted blocks
def _dominated(px, py, x, y, B=1024):
    """For each origin, the number of points with x > px and y > py (strict)."""
    o = np.argsort(x, kind="mergesort")
    xs, ys, n, m = x[o], y[o], len(x), len(px)
    J = np.searchsorted(xs, px, side="right")
    nb = (n + B - 1) // B
    C = np.zeros((nb + 1, m), np.int64)
    for b in range(nb):
        yb = np.sort(ys[b * B:(b + 1) * B])
        C[b] = yb.size - np.searchsorted(yb, py, side="right")
    S = np.cumsum(C[::-1], axis=0)[::-1]
    bJ = J // B
    full = S[np.minimum(bJ + 1, nb), np.arange(m)]
    part = np.zeros(m, np.int64)
    for b in np.unique(bJ):
        if b >= nb:
            continue
        k = np.nonzero(bJ == b)[0]
        s0, s1 = b * B, min((b + 1) * B, n)
        idx = np.arange(s0, s1)
        part[k] = ((idx[None, :] >= J[k][:, None]) & (ys[s0:s1][None, :] > py[k][:, None])).sum(1)
    return full + part


def _quadrants(px, py, x, y):
    n = x.size
    a = _dominated(px, py, x, y)
    nx = n - np.searchsorted(np.sort(x), px, side="right")
    ny = n - np.searchsorted(np.sort(y), py, side="right")
    b, d = ny - a, nx - a
    c = n - a - b - d
    return a / n, b / n, c / n, d / n          # as validation._quadrant_fractions


def ks2d2s(x1, y1, x2, y2):
    """validation.ks2d2s with the counts above: (D, p as in the package, p with NR probks)."""
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))

    def maxdisc(px, py):
        f1, f2 = _quadrants(px, py, x1, y1), _quadrants(px, py, x2, y2)
        return max(float(np.max(np.abs(f1[k] - f2[k]))) for k in range(4))

    D = 0.5 * (maxdisc(x1, y1) + maxdisc(x2, y2))
    n1, n2 = x1.size, x2.size
    n = n1 * n2 / (n1 + n2)
    r1, r2 = np.corrcoef(x1, y1)[0, 1], np.corrcoef(x2, y2)[0, 1]
    rr = np.sqrt(1.0 - 0.5 * (r1 ** 2 + r2 ** 2))
    z = np.sqrt(n) * D / (1.0 + rr * (0.25 - 0.75 / np.sqrt(n)))
    return D, float(stats.kstwobign.sf(z)), probks(z)


def check2d():
    A, B = load("camsA"), load("camsB")
    worst = 0.0
    for k, (na, nb_) in enumerate([(1500, 1500), (2000, 2600), (3001, 2999)]):
        a = A.sample(na, random_state=10 + k)
        b = B.sample(nb_, random_state=20 + k)
        for cx, cy in PAIRS:
            t = time.time()
            D0, p0 = V.ks2d2s(a[cx].values, a[cy].values, b[cx].values, b[cy].values)
            t0 = time.time() - t
            t = time.time()
            D1, p1, p1nr = ks2d2s(a[cx].values, a[cy].values, b[cx].values, b[cy].values)
            t1 = time.time() - t
            worst = max(worst, abs(D0 - D1), abs(p0 - p1))
            print("%5d %5d %-8s D %.6f %.6f  p %.4f %.4f (NR %.4f)  %.2fs %.2fs"
                  % (na, nb_, cx + "-" + cy, D0, D1, p0, p1, p1nr, t0, t1))
    # ties: coarse rounding
    rng = np.random.default_rng(3)
    for _ in range(5):
        x1, y1 = np.round(rng.normal(size=800), 1), np.round(rng.normal(size=800), 1)
        x2, y2 = np.round(rng.normal(size=900), 1), np.round(rng.normal(size=900), 1)
        D0, p0 = V.ks2d2s(x1, y1, x2, y2)
        D1, p1, _ = ks2d2s(x1, y1, x2, y2)
        worst = max(worst, abs(D0 - D1), abs(p0 - p1))
    print("largest difference in D or p:", worst)


# ------------------------------------------------------------ generators
def gen(kind, ref):
    T = load("cams" + ref)
    t = time.time()
    if kind == "vera":
        from sporadic_bg.generator import SporadicBackground
        g = SporadicBackground(procs=C.PROCS, ckpt=path("ckpt_vera_%s" % ref)).fit(T, verbose=True)
        g.ckpt = None
        g.save(path("vera_%s.pkl" % ref))
        print("summary:", json.dumps(g.summary(), default=float), flush=True)
        seeds = SEEDS
    elif kind == "me4":
        import jopek
        g = jopek.JopekME4().fit(T)
        seeds = SEEDS
    elif kind == "boot":                     # post hoc benchmark: resampling of the training half
        class _Boot:
            def sample(self, n, rng):
                return T.iloc[rng.integers(0, len(T), n)].reset_index(drop=True)
        g = _Boot()
        seeds = SEEDS
    elif kind == "veraew":                   # post hoc variant: equal-width calibration bins (PROTOCOL_variant.md)
        import vera_variant
        from sporadic_bg.generator import load as gload
        g = vera_variant.equal_width_variant(gload(path("vera_%s.pkl" % ref)))
        seeds = SEEDS
    elif kind == "kdns":
        from sporadic_bg import baselines as B
        g = B.KDns(np.load(path("pos%s.npy" % ref)), kdns_dir=VIDA).fit(T)
        seeds = (0,)
    print("%s fitted on CAMS%s in %.0f s" % (kind, ref, time.time() - t), flush=True)
    for s in seeds:
        S = g.sample(N, np.random.default_rng(s))
        S.to_csv(path("%s_%s_s%d.csv" % (kind, ref, s)), index=False)
        print("sample seed %d: %d orbits" % (s, len(S)), flush=True)


# ------------------------------------------------------------ tests 1-4
def tests(S, R):
    out = dict(n=[len(S), len(R)], chi1={}, ks1={}, chi2d={}, ks2d={}, chi1_q={}, chi2d_q={})
    for c in ELEMS:
        chsq, df, p = chstwo(hist1(S[c], c), hist1(R[c], c))
        out["chi1"][c] = dict(chsq=chsq, df=df, p=p)
        chsq, df, p = chstwo(hist1(S[c], c, rng=RANGES_Q), hist1(R[c], c, rng=RANGES_Q))
        out["chi1_q"][c] = dict(chsq=chsq, df=df, p=p)
        D, p = kstwo(S[c], R[c])
        out["ks1"][c] = dict(D=D, p=p, p_scipy=float(stats.ks_2samp(S[c], R[c]).pvalue))
    for cx, cy in PAIRS:
        k = cx + "-" + cy
        hs, hr = hist2(S, cx, cy), hist2(R, cx, cy)
        chsq, df, p = chstwo(hs, hr)
        out["chi2d"][k] = dict(dist=0.5 * chsq, dist_pkg=V.chi2_distance(S, R, cols=(cx, cy)), df=df, p=p)
        chsq, df, p = chstwo(hist2(S, cx, cy, rng=RANGES_Q), hist2(R, cx, cy, rng=RANGES_Q))
        out["chi2d_q"][k] = dict(dist=0.5 * chsq, df=df, p=p)
        D, p, pnr = ks2d2s(S[cx].values, S[cy].values, R[cx].values, R[cy].values)
        out["ks2d"][k] = dict(D=D, p=p, p_nr=pnr)
    return out


def run_stats(name, ref):
    t = time.time()
    S, R = load(name), load("cams" + ref)
    res = tests(S, R)
    res["seconds"] = time.time() - t
    dump(res, path("stats_%s_vs_%s.json" % (name, ref)))
    print("%s vs CAMS%s: %.0f s" % (name, ref, res["seconds"]), flush=True)


# --------------------------------------------- nearest-neighbour statistics
FUN = dict(DSH=M.d_sh, DH=M.d_h, rho1=M.rho_1)
_G = {}


def _init(X, R, same, f):
    _G.update(X=X, R=R, same=same, f=f)


def _rows(se):
    s, e = se
    D = FUN[_G["f"]](_G["X"][s:e], _G["R"])
    if _G["same"]:
        D[np.arange(e - s), np.arange(s, e)] = np.inf
    return s, D.min(1)


def nearest(X, R, f, same=False, chunk=400):
    from multiprocessing import Pool
    X, R = np.ascontiguousarray(X, np.float64), np.ascontiguousarray(R, np.float64)
    jobs = [(s, min(s + chunk, len(X))) for s in range(0, len(X), chunk)]
    with Pool(PROCS, initializer=_init, initargs=(X, R, same, f)) as p:
        res = p.map(_rows, jobs)
    out = np.empty(len(X))
    for s, v in res:
        out[s:s + len(v)] = v
    return out


def run_nn(name):
    t = time.time()
    S = load(name)[V.ELEM].to_numpy(float)
    A = load("camsA")[V.ELEM].to_numpy(float)
    res = {}
    for f in FUN:
        d = nearest(S, S, f, same=True)
        good = np.isfinite(d) & (d > 0)
        res[f] = dict(NN=float(d[good].mean()), H=float(np.mean(np.log(len(d) * d[good])) + np.log(2) + np.euler_gamma),
                      zeros=int(np.sum(~good)), median=float(np.median(d)))
    if name != "camsA":
        d = nearest(S, A, "DSH")
        res["OSN_to_A"] = float(d.mean())
        res["OSN_to_A_median"] = float(np.median(d))
    res["seconds"] = time.time() - t
    dump(res, path("nn_%s.json" % name))
    print("nn %s: %.0f s" % (name, res["seconds"]), json.dumps(res, default=float), flush=True)


# ---------------------------------------------------------------- summary
def _get(name, ref):
    p = path("stats_%s_vs_%s.json" % (name, ref))
    return json.load(open(p)) if os.path.exists(p) else None


def _ratio(d, B, key, k):
    return d[key][k]["dist"] / B[key][k]["dist"]


def verdict(fit, ref, pr, quiet=False, kind="vera"):
    """Decision rule of the protocol for VERA (or its variant, kind "veraew") fitted on `fit`, compared with `ref`."""
    B = _get("camsB", "A")                    # the reference; every test is symmetric
    Vs = [_get("%s_%s_s%d" % (kind, fit, s), ref) for s in SEEDS]
    if B is None or any(v is None for v in Vs):
        return None
    fails = {}
    for chi1, chi2d, lab in (("chi1", "chi2d", "q to 1.068"), ("chi1_q", "chi2d_q", "q to 1.0167")):
        f = []
        for key in (chi1, "ks1"):
            for c in ELEMS:
                ps = [v[key][c]["p"] for v in Vs]
                if not quiet:
                    pr("  %-6s %-2s median p %.3f  range %.3f-%.3f  %s" % (key, LAB[c], np.median(ps), min(ps), max(ps),
                                                                       "pass" if np.median(ps) >= 0.05 else "FAIL"))
                f += [] if np.median(ps) >= 0.05 else ["%s %s" % (key, c)]
        for cx, cy in PAIRS:
            k = cx + "-" + cy
            ps = [v["ks2d"][k]["p"] for v in Vs]
            rs = [_ratio(v, B, chi2d, k) for v in Vs]
            ok1, ok2 = np.median(ps) >= 0.05, np.median(rs) <= 1.3
            if not quiet:
                pr("  2D %-5s K-S median p %.3f (%.3f-%.3f) %s   chi2 ratio %.2f (%.2f-%.2f) %s"
                   % (LAB[cx] + "-" + LAB[cy], np.median(ps), min(ps), max(ps), "pass" if ok1 else "FAIL",
                      np.median(rs), min(rs), max(rs), "pass" if ok2 else "FAIL"))
            f += ([] if ok1 else ["ks2d " + k]) + ([] if ok2 else [chi2d + " " + k])
        fails[lab] = f
        if not quiet:
            pr("  binning %s: %d of 30 tests failed %s" % (lab, len(f), f))
            pr("")
    return fails


def summary():
    lines = []

    def pr(s=""):
        lines.append(s)
        print(s)
    B = _get("camsB", "A")
    for fit in ("A", "B"):
        pr("=" * 30 + " generators fitted on CAMS%s, compared with CAMS%s %s" % (fit, fit, "(his design: his CAMSA is our CAMSB)" if fit == "B" else "(primary of the protocol)"))
        pr("p in per cent; 2D chi^2: distance (ratio to the reference); his values in brackets")
        cols = [("CAMSref", "camsB", "A"), ("ME4", "me4_%s_s0" % fit, fit), ("KDns", "kdns_%s_s0" % fit, fit)] + \
               [("VERA s%d" % s, "vera_%s_s%d" % (fit, s), fit) for s in SEEDS]
        data = {lab: _get(nm, rf) for lab, nm, rf in cols}
        hdr = "%-10s" % "" + "".join("%16s" % lab for lab, _, _ in cols)
        for test, key in (("1D chi^2 p (q to 1.068)", "chi1"), ("1D chi^2 p (q to 1.0167)", "chi1_q"), ("1D K-S p", "ks1")):
            pr(test)
            pr(hdr)
            for j, c in enumerate(ELEMS):
                s = "%-10s" % LAB[c]
                for lab, _, _ in cols:
                    d = data[lab]
                    v = "" if d is None else "%.1f" % (100 * d[key][c]["p"])
                    jv = JOPEK.get({"CAMSref": "CAMSB"}.get(lab, lab.split()[0]), {}).get(key.replace("_q", ""))
                    s += "%16s" % (v + (" [%.1f]" % jv[j] if jv else ""))
                pr(s)
        for test, key in (("2D chi^2 distance (q to 1.0167)", "chi2d_q"), ("2D K-S p", "ks2d")):
            pr(test)
            pr(hdr)
            for j, (cx, cy) in enumerate(PAIRS):
                k = cx + "-" + cy
                s = "%-10s" % (LAB[cx] + "-" + LAB[cy])
                for lab, _, _ in cols:
                    d = data[lab]
                    if d is None:
                        v = ""
                    elif key == "chi2d_q":
                        v = "%.0f" % d[key][k]["dist"] + ("" if lab == "CAMSref" else "(%.2f)" % _ratio(d, B, key, k))
                    else:
                        v = "%.1f" % (100 * d[key][k]["p"])
                    jv = JOPEK.get({"CAMSref": "CAMSB"}.get(lab, lab.split()[0]), {}).get(key.replace("_q", ""))
                    s += "%16s" % (v + (" [%g]" % jv[j] if jv else ""))
                pr(s)
        pr("")
        pr("Decision rule for VERA fitted on CAMS%s, compared with CAMS%s (median of five samples)" % (fit, fit))
        verdict(fit, fit, pr)
        other = "B" if fit == "A" else "A"
        f = verdict(fit, other, pr, quiet=True)
        if f is not None:
            pr("Secondary: the same samples compared with CAMS%s (independent of the fit): failed %s" % (other, f))
        pr("")
    nn = {}
    for nm in ["camsA", "camsB"] + ["%s_%s_s0" % (g, h) for h in "AB" for g in ("me4", "kdns")] + \
              ["vera_%s_s%d" % (h, s) for h in "AB" for s in SEEDS]:
        p = path("nn_%s.json" % nm)
        if os.path.exists(p):
            nn[nm] = json.load(open(p))
    if nn:
        pr("NN_N and H_N (D_SH, D_H, rho_1), OS_N to CAMSA (D_SH); his: CAMSA 0.097 0.098 0.106 / 9.077 9.087 9.161, "
           "ME4 0.113 0.114 0.121 / 9.245 9.243 9.324, KDns 0.097 0.096 0.104 / 9.098 9.090 9.172")
        for nm, r in nn.items():
            pr("  %-11s NN %.4f %.4f %.4f   H %.3f %.3f %.3f   OS_N %s"
               % (nm, r["DSH"]["NN"], r["DH"]["NN"], r["rho1"]["NN"], r["DSH"]["H"], r["DH"]["H"], r["rho1"]["H"],
                  "%.4f" % r["OSN_to_A"] if "OSN_to_A" in r else "-"))
    open(path("summary.txt"), "w").write("\n".join(lines) + "\n")


def posthoc():
    """Not in the protocol. Median p (or chi^2 distance ratio) over five samples of VERA and of a
    resampling of the training half ("boot"), against the training half and against the other half."""
    ref = _get("camsB", "A")
    lines = []

    def med(kind, fit, other, key, k, what="p"):
        return float(np.median([_get("%s_%s_s%d" % (kind, fit, s), other)[key][k][what] for s in SEEDS]))
    combos = [("vera", "A", "B"), ("boot", "A", "B"), ("vera", "B", "A"), ("boot", "B", "A"),
              ("vera", "A", "A"), ("boot", "A", "A"), ("vera", "B", "B"), ("boot", "B", "B")]
    lines.append("%-16s %7s " % ("test", "ref") + " ".join("%10s" % ("%s %s>%s" % c) for c in combos))
    nfail = {c: {"chi1": 0, "chi1_q": 0} for c in combos}
    for key in ("chi1", "chi1_q", "ks1"):
        for c in ELEMS:
            v = [med(*cb, key, c) for cb in combos]
            for cb, x in zip(combos, v):
                for b in (("chi1",) if key == "chi1" else ("chi1_q",) if key == "chi1_q" else ("chi1", "chi1_q")):
                    nfail[cb][b] += x < 0.05
            lines.append("%-16s %7.3f " % (key + " " + c, ref[key][c]["p"]) + " ".join("%9.3f%s" % (x, "*" if x < 0.05 else " ") for x in v))
    for cx, cy in PAIRS:
        k = cx + "-" + cy
        v = [med(*cb, "ks2d", k) for cb in combos]
        for cb, x in zip(combos, v):
            for b in ("chi1", "chi1_q"):
                nfail[cb][b] += x < 0.05
        lines.append("%-16s %7.3f " % ("ks2d " + k, ref["ks2d"][k]["p"]) + " ".join("%9.3f%s" % (x, "*" if x < 0.05 else " ") for x in v))
    for key, b in (("chi2d", "chi1"), ("chi2d_q", "chi1_q")):
        for cx, cy in PAIRS:
            k = cx + "-" + cy
            v = [med(*cb, key, k, "dist") / ref[key][k]["dist"] for cb in combos]
            for cb, x in zip(combos, v):
                nfail[cb][b] += x > 1.3
            lines.append("%-16s %7s " % (key + " " + k, "ratio") + " ".join("%9.2f%s" % (x, "*" if x > 1.3 else " ") for x in v))
    lines.append("tests failed of 30 (q to 1.068 / q to 1.0167): " +
                 ", ".join("%s %s>%s %d/%d" % (cb + (nfail[cb]["chi1"], nfail[cb]["chi1_q"])) for cb in combos))
    print("\n".join(lines))
    open(path("posthoc.txt"), "w").write("\n".join(lines) + "\n")


def run_close(name, ref):
    """R and D* in his design (PROTOCOL_variant.md, B): nearest-neighbour D_SH from the sample to the
    half `ref`, and the 5th percentile of the nearest-neighbour D_SH within the sample."""
    X = load("cams" + ref)[V.ELEM].to_numpy(float)
    S = load(name)[V.ELEM].to_numpy(float)
    res = dict(med_to_ref=float(np.median(nearest(S, X, "DSH"))),
               Dstar=float(np.percentile(nearest(S, S, "DSH", same=True), 5)))
    dump(res, path("close_%s_to_%s.json" % (name, ref)))
    print("close %s to CAMS%s:" % (name, ref), res, flush=True)


def variant_summary():
    """PROTOCOL_variant.md, A and B: the decision rule for the variant, and R and D* beside VERA."""
    lines = []

    def pr(s=""):
        lines.append(s)
        print(s)
    for fit in ("A", "B"):
        other = "B" if fit == "A" else "A"
        for kind in ("vera", "veraew"):
            pr("=== %s fitted on CAMS%s, compared with CAMS%s" % (kind, fit, fit))
            f = verdict(fit, fit, pr, quiet=True, kind=kind)
            pr("  failed: %s" % f)
            f2 = verdict(fit, other, pr, quiet=True, kind=kind)
            pr("  secondary, compared with CAMS%s: failed %s" % (other, {k: len(v) for k, v in f2.items()} if f2 else None))
            ref = json.load(open(path("close_cams%s_to_%s.json" % (other, fit))))
            Rs, Ds = [], []
            for s in SEEDS:
                p = path("close_%s_%s_s%d_to_%s.json" % (kind, fit, s, fit))
                if os.path.exists(p):
                    c = json.load(open(p))
                    Rs.append(c["med_to_ref"] / ref["med_to_ref"])
                    Ds.append(100 * (c["Dstar"] / ref["Dstar"] - 1))
            if Rs:
                pr("  R = %.3f (%.3f-%.3f); D* bias against CAMS%s %+.1f%% (%+.1f to %+.1f%%), %d samples"
                   % (np.mean(Rs), min(Rs), max(Rs), other, np.mean(Ds), min(Ds), max(Ds), len(Rs)))
    open(path("variant_summary.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "split":
        split()
    elif a[0] == "check2d":
        check2d()
    elif a[0] == "gen":
        gen(a[1], a[2])
    elif a[0] == "stats":
        run_stats(a[1], a[2])
    elif a[0] == "nn":
        run_nn(a[1])
    elif a[0] == "summary":
        summary()
    elif a[0] == "close":
        run_close(a[1], a[2])
    elif a[0] == "variant":
        variant_summary()
    elif a[0] == "posthoc":
        posthoc()
