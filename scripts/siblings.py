"""Synthetic orbits drawn from the same kernel ("siblings"), measured after the confirmation (post hoc).

A synthetic orbit is drawn from the kernel of a catalogue orbit chosen at random, so with N generated
and n input orbits each kernel gives on average N/n orbits of the sample, and some give two or more.
This script measures how much of the agreement of the thresholds comes from such pairs, by searching
the nearest neighbours of the synthetic orbits also among orbits of other kernels only. The samples
are those of the stored evaluations (same fits, same random numbers), drawn again with the kernel of
each orbit kept, and the stored ratios must be reproduced exactly. Nothing is refitted.

    python scripts/siblings.py round2 CAT K0 K1      round-2 splits: D*(4000) and D*(N) with and without siblings
    python scripts/siblings.py confirm YEAR [KEYS]   split 0 of the confirmation: the generator of split 0 (29 015
                                                     input orbits) and that of the scale test (the whole half, 91 659
                                                     in 2022) on the same comparison subsample, each with KEYS sets
                                                     of random numbers (default 5; the first is the stored one), and
                                                     the double-size test
    python scripts/siblings.py summary

Results in SPORADIC_RESULTS/siblings/. NN_PROCS processes (default 3) search the neighbours.
"""
import glob
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                   # noqa: E402
import confirm as CF                                                 # noqa: E402
from sporadic_bg import calibration as CB                            # noqa: E402
from sporadic_bg import geometry as G                                # noqa: E402
from sporadic_bg import metrics as M                                 # noqa: E402
from sporadic_bg import validation as V                              # noqa: E402
from sporadic_bg.density import vmf_sample                           # noqa: E402
from sporadic_bg.generator import load                               # noqa: E402

PROCS = int(os.environ.get("NN_PROCS", 3))
N4K, REPS = 4000, 4
POOL = None


def out(name):
    d = os.path.join(C.RESULTS, "siblings")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def saved_fit(tag, tr, mdir):
    """The fit that common.fitted would return for (tag, tr), read from mdir/fits; never refitted."""
    h = hashlib.sha1(np.ascontiguousarray(tr[["lam_sc", "beta_g", "vg", "sol"]].to_numpy(float)).tobytes())
    name = "".join(ch if ch.isalnum() else "_" for ch in tag) + "_" + h.hexdigest()[:12] + ".pkl"
    path = os.path.join(mdir, "fits", name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return load(path)


# ------------------------------------------------------------ sampling with the kernel of each orbit
def base_sample(b, n, rng):
    """density.SphereKDE.sample (exclude=None), with the same random calls, plus the kernel of each draw."""
    parts, got = [], 0
    while got < n:
        m = int(1.05 * (n - got)) + 500
        j = rng.integers(0, len(b.D), m)
        d = vmf_sample(b.D[j], b.kap[j], rng)
        s = b.S[j] + b.sig[j] * rng.standard_normal(m)
        sol = (b.sol[j] + b.sol_jitter * rng.standard_normal(m)) % 360.0
        lam, beta, vg = G.from_ds(d, s, sol)
        ok = np.isfinite(vg) & (vg >= b.vg_lim[0]) & (vg <= b.vg_lim[1])
        el = G.geo_to_elements(lam[ok], beta[ok], vg[ok], sol[ok])
        df = pd.DataFrame(dict(lam_sc=lam[ok], beta_g=beta[ok], vg=vg[ok], sol=sol[ok],
                               **{k: el[k] for k in G.ELEMENTS}))
        good = ((df.e < 1) & (df.e > 0) & (df.q > 0) & df.q.notna()).to_numpy()
        df["kernel"] = j[ok]
        parts.append(df[good])
        got += int(good.sum())
    return pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)


def raked_sample(r, n, rng):
    """calibration.Raked.sample, with the same random calls, keeping the kernel column."""
    P = base_sample(r.base, max(r.pool * n, CB.MIN_POOL), rng)
    idx = [np.searchsorted(e, P[c].to_numpy(float), side="right") for c, e in zip(r.cols, r.edges)]
    w, it, dev = CB.rake(idx, r.target)
    with np.errstate(divide="ignore"):
        keys = np.log(rng.random(len(w))) / w
    sel = np.sort(np.argpartition(keys, len(w) - n)[len(w) - n:])
    return P.iloc[sel].reset_index(drop=True)


def sample(m, n, key, check=False):
    S = raked_sample(m.model, n, np.random.default_rng(V.seed(*key)))
    if check:
        S0 = m.sample(n, np.random.default_rng(V.seed(*key)))
        if not S0.equals(S.drop(columns="kernel")):
            raise SystemExit("the sampler does not reproduce the package")
    return S


def share(S):
    """Share of the synthetic orbits whose kernel gave at least one other orbit of the sample."""
    _, inv, cnt = np.unique(S.kernel.to_numpy(), return_inverse=True, return_counts=True)
    return float(np.mean(cnt[inv] > 1))


# ------------------------------------------------------------ nearest neighbours
def _rows(task):
    X, ker, s, e = task
    D = M.d_sh(X[s:e], X)
    D[np.arange(e - s), np.arange(s, e)] = np.inf
    nn = D.min(1)
    if ker is None:
        return s, nn, nn, np.zeros(e - s, bool)
    sib = ker[np.argmin(D, 1)] == ker[s:e]
    D[ker[s:e, None] == ker[None, :]] = np.inf
    return s, nn, D.min(1), sib


def nn_within(X, ker=None, chunk=400):
    """Nearest-neighbour D_SH within X (validation.nearest(X, X, same=True)); the same among orbits of
    other kernels only; and whether the nearest neighbour comes from the same kernel."""
    X = np.ascontiguousarray(X, np.float32)
    res = POOL.map(_rows, [(X, ker, s, min(s + chunk, len(X))) for s in range(0, len(X), chunk)])
    a, b, c = np.empty(len(X), np.float32), np.empty(len(X), np.float32), np.empty(len(X), bool)
    for s, x, y, z in res:
        a[s:s + len(x)], b[s:s + len(x)], c[s:s + len(x)] = x, y, z
    return a, b, c


def dstar(X, ker, n, key, reps):
    """validation.dstar with the same subsamples; also without siblings, and the share of siblings among
    the closest 5 %."""
    v, w, f = [], [], []
    for r in range(reps):
        idx = (np.random.default_rng(V.seed(key, n, r)).choice(len(X), n, replace=False) if n < len(X)
               else np.arange(len(X)))
        a, b, c = nn_within(X[idx], None if ker is None else ker[idx])
        v.append(float(np.percentile(a.astype(float), 5)))
        w.append(float(np.percentile(b.astype(float), 5)))
        lo = a.astype(float) <= v[-1]
        f.append(float(c[lo].mean()) if lo.any() else 0.0)
        if n >= len(X):
            break
    return float(np.mean(v)), float(np.mean(w)), float(np.mean(f))


def bands(te, S, tag):
    """D*(4000) and D*(N) of S against te with the keys of validation.evaluate."""
    res = {}
    ker = S.kernel.to_numpy()
    for b, sel in V.BANDS.items():
        kt, ks = sel(te.i.values), sel(S.i.values)
        R, X, K = V.E(te[kt]), V.E(S[ks]), ker[ks]
        o4 = dstar(R, None, N4K, ("ref", b), REPS)[0]
        s4, s4n, f4 = dstar(X, K, N4K, (tag, b), REPS)
        n = min(len(R), len(X))
        oN = dstar(R, None, n, ("full", b), 1)[0]
        sN, sNn, fN = dstar(X, K, n, (tag + "/n", "big", b), 1)
        res[b] = dict(n=int(n), r4000=s4 / o4, r4000_nosib=s4n / o4, sib4000=f4, rN=sN / oN, rN_nosib=sNn / oN,
                      sibN=fN)
    return res


def fmt(r, key):
    return " ".join("%+.1f" % (100 * (r[b][key] - 1)) for b in V.BANDS)


# ------------------------------------------------------------ runs
def round2(cat, k0, k1):
    path = out("round2_%s_%d-%d.json" % (cat, k0, k1))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {r["tag"] for r in res}
    stored = {e["tag"]: e for e in json.load(open(os.path.join(C.RESULTS, "round2_%s_0-20.json" % cat)))}
    for tag, tr, te, fl in C.round2_cases(cat, k0, k1):
        if tag in done:
            continue
        t = time.time()
        m = saved_fit(tag, tr, C.MODELS)
        S = sample(m, len(te), (tag, "S"), check=not res)
        r = dict(tag=tag, n_input=len(tr), n_generated=len(S), share=share(S), bands=bands(te, S, tag))
        r["check_max_diff"] = float(max([abs(r["bands"][b]["r4000"] - stored[tag]["dstar4000"][b]) for b in V.BANDS] +
                                        [abs(r["bands"][b]["rN"] - stored[tag]["dstar_n"][b]) for b in V.BANDS]))
        res.append(r)
        C.dump(res, path)
        print("%s: %.0f s | check %.1e | share %.2f | D*(N) %s | without siblings %s" % (
            tag, time.time() - t, r["check_max_diff"], r["share"], fmt(r["bands"], "rN"), fmt(r["bands"], "rN_nosib")),
            flush=True)


def confirm(year, keys=5):
    path = out("confirm_gmn%s.json" % year)
    res = json.load(open(path)) if os.path.exists(path) else {}
    g = CF.catalogue(year)
    tr, te, fl, Th, rest = CF.split(g, year, 0)
    stored = {e["tag"]: e for e in json.load(open(os.path.join(CF.RDIR, "eval_gmn%s_0-20.json" % year)))}
    scale_stored = json.load(open(os.path.join(CF.RDIR, "scale_gmn%s.json" % year)))
    t0, ts = "c9 g%s k0" % year, "c9 g%s scale" % year
    m0, ms = saved_fit(t0, tr, CF.MDIR), saved_fit(ts, Th, CF.MDIR)
    runs = []
    for k in range(keys):
        for name, m, inp, tag, ref in (("k0", m0, tr, t0, stored[t0]), ("scale", ms, Th, ts, scale_stored)):
            runs.append(("%s %d" % (name, k), m, inp, tag if k == 0 else "%s rep%d" % (tag, k), ref if k == 0 else None))
    for name, m, inp, tag, ref in runs:
        if name in res:
            continue
        t = time.time()
        S = sample(m, len(te), (tag, "S"), check=(name == "k0 0"))
        r = dict(tag=tag, n_input=len(inp), n_generated=len(S), share=share(S), bands=bands(te, S, tag))
        if ref is not None:
            r["check_max_diff"] = float(max([abs(r["bands"][b]["r4000"] - ref["dstar4000"][b]) for b in V.BANDS] +
                                            [abs(r["bands"][b]["rN"] - ref["dstar_n"][b]) for b in V.BANDS]))
        res[name] = r
        C.dump(res, path)
        print("%-8s %.0f s | input %d | share %.2f | check %s | D*(4000) %s | D*(N) %s | without siblings %s %s" % (
            name, time.time() - t, len(inp), r["share"], "%.1e" % r["check_max_diff"] if ref is not None else "-",
            fmt(r["bands"], "r4000"), fmt(r["bands"], "rN"), fmt(r["bands"], "r4000_nosib"),
            fmt(r["bands"], "rN_nosib")), flush=True)
    if "double" not in res:                              # as confirm.double, with the kernels kept
        t = time.time()
        ref = rest.iloc[:2 * CF.N].reset_index(drop=True)
        big = sample(m0, len(ref), (CF.KEY, "double", year))
        tag = "%s double g%s" % (CF.KEY, year)
        sd = json.load(open(os.path.join(CF.RDIR, "double_gmn%s.json" % year)))["ratios"]
        ker = big.kernel.to_numpy()
        r = dict(n_input=len(tr), n_generated=len(big), share=share(big), bands={})
        for b, sel in V.BANDS.items():
            kf, kx = sel(ref.i.values), sel(big.i.values)
            F, X = V.E(ref[kf]), V.E(big[kx])
            n = min(len(F), len(X))
            o = V.dstar(F, n, ("full", b), reps=1)[0]
            s, sn, f = dstar(X, ker[kx], n, (tag, "big", b), 1)
            r["bands"][b] = dict(n=int(n), rN=s / o, rN_nosib=sn / o, sibN=f)
        r["check_max_diff"] = float(max(abs(r["bands"][b]["rN"] - sd[b]) for b in V.BANDS))
        res["double"] = r
        C.dump(res, path)
        print("double   %.0f s | share %.2f | check %.1e | D*(N) %s | without siblings %s" % (
            time.time() - t, r["share"], r["check_max_diff"], fmt(r["bands"], "rN"), fmt(r["bands"], "rN_nosib")),
            flush=True)


def summary():
    def ms(v):
        v = np.asarray(v, float)
        return "%+5.1f (%.1f)" % (v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)
    for cat in ("cams", "gmn2023"):
        ev = [e for f in sorted(glob.glob(out("round2_%s_*.json" % cat))) for e in json.load(open(f))]
        if ev:
            print("=== round 2, %s: %d splits, share of orbits with a sibling %.2f, largest difference from the "
                  "stored ratios %.1e" % (cat, len(ev), np.mean([e["share"] for e in ev]),
                                         max(e["check_max_diff"] for e in ev)))
            print("    mean bias in % (se); siblings: share among the closest 5 %")
            for k, kn, kf in (("r4000", "r4000_nosib", "sib4000"), ("rN", "rN_nosib", "sibN")):
                for b in V.BANDS:
                    print("    %-5s %-8s VERA %s | without siblings %s | siblings %2.0f %%" % (
                        k, b, ms([100 * (e["bands"][b][k] - 1) for e in ev]),
                        ms([100 * (e["bands"][b][kn] - 1) for e in ev]), 100 * np.mean([e["bands"][b][kf] for e in ev])))
    for f in sorted(glob.glob(out("confirm_gmn*.json"))):
        res = json.load(open(f))
        print("=== %s" % os.path.basename(f))
        for name in ("k0 0", "scale 0", "double"):
            if name in res:
                r = res[name]
                print("    %-8s input %6d, generated %6d, share %.2f, check %.1e | D*(N) %s | without siblings %s" % (
                    name, r["n_input"], r["n_generated"], r["share"], r["check_max_diff"], fmt(r["bands"], "rN"),
                    fmt(r["bands"], "rN_nosib")))
        g = {k: [r for n, r in res.items() if n.split()[0] == k] for k in ("k0", "scale")}
        if g["k0"] and g["scale"]:
            print("    mean over keys (k0: %d, scale: %d), bias in %% | without siblings; share %.2f and %.2f" % (
                len(g["k0"]), len(g["scale"]), np.mean([r["share"] for r in g["k0"]]),
                np.mean([r["share"] for r in g["scale"]])))
            d, dn = [], []
            for key, kn in (("r4000", "r4000_nosib"), ("rN", "rN_nosib")):
                for b in V.BANDS:
                    a0, a1 = (np.mean([100 * (r["bands"][b][key] - 1) for r in g[k]]) for k in ("k0", "scale"))
                    n0, n1 = (np.mean([100 * (r["bands"][b][kn] - 1) for r in g[k]]) for k in ("k0", "scale"))
                    d.append(a1 - a0)
                    dn.append(n1 - n0)
                    print("    %-5s %-8s k0 %+5.1f | %+5.1f   scale %+5.1f | %+5.1f   difference %+4.1f | %+4.1f" % (
                        key, b, a0, n0, a1, n1, a1 - a0, n1 - n0))
            print("    difference scale - k0 over the six values: %.1f to %.1f, mean %.1f; without siblings %.1f to %.1f,"
                  " mean %.1f" % (min(d), max(d), np.mean(d), min(dn), max(dn), np.mean(dn)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "summary":
        summary()
    else:
        if a[0] not in ("round2", "confirm"):
            raise SystemExit(__doc__)
        with Pool(PROCS) as POOL:
            if a[0] == "round2":
                round2(a[1], int(a[2]), int(a[3]))
            else:
                confirm(a[1], *[int(x) for x in a[2:3]])
