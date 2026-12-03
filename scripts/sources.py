"""The threshold per sporadic source, and the terms of D_SH between neighbours.

    python scripts/sources.py run CAT       results/sources_CAT.json
    python scripts/sources.py mask CAT      results/sourcesmask_CAT.json
    python scripts/sources.py speeds        results/sourcesspeeds.json
    python scripts/sources.py summary

Sources: antihelion and helion within 20 deg of (196, 0.2) and (342, 0.2),
north toroidal within 20 deg of (275, 56) and its mirror image in the south
(Sun-centred longitude and latitude; centres of the corrected CMOR sources of
Campbell-Brown 2008, Table 1), and apex within 30 deg of (270, 0), which holds
the north and south apex sources. The threshold D*(N) under D_SH is measured in
each source as application.py does in each inclination partition, in the
catalogue and in a sample of the whole-catalogue model (20 subsamples for
N <= 2000, 4 above), and k = 1 / alpha comes from the power law fitted to it.
The standard deviation of alpha is that of 200 refits with the subsamples
resampled. For the nearest neighbours closer than D*(5000) in each partition,
the fractions of D_SH^2 due to q, e, the mutual inclination and the
perihelion direction, and the difference in solar longitude.

mask repeats the threshold of each source with the windows of the listed
showers masked out in the catalogue and in the synthetic sample, and with the
same windows shifted by 120 and 240 deg, as showermask.py does per partition
(it needs JENNISKENS_LIST). speeds gives the median of v_g / |V| and the
fraction of retrograde orbits.
"""
import glob
import json
import os
import sys

import numpy as np

import application as APP
import common as C
from sporadic_bg import metrics as M
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

SOURCES = {"antihelion": ((196.0, 0.2), 20.0), "helion": ((342.0, 0.2), 20.0), "apex": ((270.0, 0.0), 30.0),
           "N toroidal": ((275.0, 56.0), 20.0), "S toroidal": ((275.0, -56.0), 20.0)}
EL = ["q", "e", "i", "node", "w"]
NMIN = 2000


def label(df):
    lam, beta = np.radians(df.lam_sc.to_numpy(float)), np.radians(df.beta_g.to_numpy(float))
    out = np.full(len(df), "other", dtype=object)
    for k, ((l0, b0), rad) in SOURCES.items():
        l0, b0 = np.radians(l0), np.radians(b0)
        c = np.sin(beta) * np.sin(b0) + np.cos(beta) * np.cos(b0) * np.cos(lam - l0)
        out[c > np.cos(np.radians(rad))] = k
    return out


def curve(X, key, ns=T.NS):
    out = {}
    for n in ns:
        if n > len(X):
            break
        out[str(n)] = [float(np.percentile(T.nn_within(
            X[np.random.default_rng(V.seed("sources", *key, n, r)).choice(len(X), n, replace=False)], "D_SH"), T.F))
            for r in range(20 if n <= 2000 else 4)]
    return out


def terms(df, key, n=5000):
    X = df[EL].to_numpy(float)
    idx = np.random.default_rng(V.seed("sources terms", *key)).choice(len(X), n, replace=False)
    X, sol = X[idx], df.sol.to_numpy(float)[idx]
    D = M.d_sh(X, X)
    np.fill_diagonal(D, np.inf)
    j = D.argmin(1)
    d = D[np.arange(n), j]
    c = d <= np.percentile(d, 5)
    a, b = X[c], X[j[c]]
    i1, i2, dn = np.radians(a[:, 2]), np.radians(b[:, 2]), np.radians(b[:, 3] - a[:, 3])
    ci = np.cos(i1) * np.cos(i2) + np.sin(i1) * np.sin(i2) * np.cos(dn)
    t = np.column_stack([(a[:, 0] - b[:, 0]) ** 2, (a[:, 1] - b[:, 1]) ** 2, 2 - 2 * np.clip(ci, -1, 1)])
    d2 = d[c] ** 2
    f = np.column_stack([t, d2 - t.sum(1)]).sum(0) / d2.sum()
    ds = np.abs((sol[c] - sol[j[c]] + 180) % 360 - 180)
    return dict(n=n, dstar=float(np.percentile(d, 5)), fractions=dict(zip(("q", "e", "inclination", "perihelion"), map(float, f))),
                dsol_median=float(np.median(ds)), dsol_p90=float(np.percentile(ds, 90)))


def run(cat):
    obs = C.catalogue(cat)
    syn = APP.synthetic(cat, len(obs), (APP.KEY_LAW, cat))
    res = {}
    for src, df in (("observed", obs), ("synthetic", syn)):
        lab, inc = label(df), df.i.to_numpy(float)
        res[src] = dict(n=len(df), fraction={k: float(np.mean(lab == k)) for k in list(SOURCES) + ["other"]},
                        fraction_in_partition={b: {k: float(np.mean(lab[sel(inc)] == k)) for k in list(SOURCES) + ["other"]}
                                               for b, sel in V.BANDS.items()},
                        curve={})
        for k in SOURCES:
            X = df[EL].to_numpy(float)[lab == k]
            if len(X) >= NMIN:
                res[src]["curve"][k] = curve(X, (cat, src, k))
                print(cat, src, k, len(X), flush=True)
        res[src]["terms"] = {b: terms(df[sel(inc)], (cat, src, b)) for b, sel in V.BANDS.items()}
        C.dump(res, C.out("sources_%s.json" % cat))


def mask(cat):
    import showermask as S
    sh = S.showers()
    obs = C.catalogue(cat)
    syn = APP.synthetic(cat, len(obs), (APP.KEY_LAW, cat))
    res = {}
    for name, shift in S.CONDS:
        res[name] = {}
        for src, df in (("observed", obs), ("synthetic", syn)):
            lab, hit = label(df), np.zeros(len(df), bool) if shift is None else S.mask(df, sh, shift=shift)
            res[name][src] = {}
            for k in SOURCES:
                X = df[EL].to_numpy(float)[(lab == k) & ~hit]
                if len(X) >= NMIN:
                    res[name][src][k] = dict(masked=float(hit[lab == k].mean()),
                                             curve=curve(X, (cat, src, k, name), ns=(2000, 5000, 10000)))
        print(cat, name, flush=True)
        C.dump(res, C.out("sourcesmask_%s.json" % cat))


def speeds():
    res = {}
    for cat in ("cams", "gmn2023", "gmn2024", "gmn2025"):
        df = C.catalogue(cat)
        lab, inc = label(df), df.i.to_numpy(float)
        q = df.vg.to_numpy(float) / (29.785 * np.sqrt(2 - df.inva.to_numpy(float)))
        res[cat] = dict(ratio={b: float(np.median(q[sel(inc)])) for b, sel in V.BANDS.items()},
                        retrograde={k: float(np.mean(inc[lab == k] > 90)) for k in SOURCES},
                        low_outside=float(np.mean((lab == "other") & (inc < 30))))
    C.dump(res, C.out("sourcesspeeds.json"))


def alpha(c, rng=None):
    n = np.array([int(k) for k in c], float)
    m = [np.mean(v if rng is None else rng.choice(v, len(v))) for v in c.values()]
    return -np.polyfit(np.log(n), np.log(m), 1)[0]


def summary():
    for path in sorted(glob.glob(C.out("sources_*.json"))):
        r = json.load(open(path))
        print("\n%s" % os.path.basename(path))
        for src in r:
            f = r[src]["fraction"]
            print("  %-9s fractions: %s" % (src, "  ".join("%s %.1f %%" % (k, 100 * f[k]) for k in f)))
            for b, g in r[src]["fraction_in_partition"].items():
                print("            %-8s %s" % (b, "  ".join("%s %.1f %%" % (k, 100 * g[k]) for k in g)))
            for b, t in r[src]["terms"].items():
                print("            %-8s D*(5000) %.4f  of D_SH^2: %s  difference in solar longitude: median %.1f, 90th pct %.1f deg" % (
                    b, t["dstar"], "  ".join("%s %.0f %%" % (k, 100 * v) for k, v in t["fractions"].items()),
                    t["dsol_median"], t["dsol_p90"]))
        for k in r["observed"]["curve"]:
            o, s = r["observed"]["curve"][k], r["synthetic"]["curve"].get(k, {})
            keys = [n for n in o if n in s]
            rng = np.random.default_rng(V.seed("sources boot", path.split("_")[-1], k))
            sd = np.std([alpha(o, rng) for _ in range(200)])
            a, as_ = alpha(o), alpha({n: s[n] for n in keys}) if len(keys) > 2 else np.nan
            print("  %-10s N <= %-5s alpha %.3f +- %.3f  k %.2f (%.2f-%.2f)  generator alpha %.3f | D*(2000) %.4f | generator / observed: %s" % (
                k, list(o)[-1], a, sd, 1 / a, 1 / (a + 2 * sd), 1 / (a - 2 * sd), as_, np.mean(o["2000"]),
                " ".join("%s:%+.1f%%" % (n, 100 * (np.mean(s[n]) / np.mean(o[n]) - 1)) for n in keys)))
    if os.path.exists(C.out("sourcesspeeds.json")):
        print("\nsourcesspeeds.json: median v_g / |V| per partition; retrograde fraction per source; i < 30 outside the sources")
        for cat, t in json.load(open(C.out("sourcesspeeds.json"))).items():
            print("  %-8s %s | %s | %.1f %%" % (cat, " ".join("%s %.2f" % x for x in t["ratio"].items()), " ".join(
                "%s %.0f %%" % (k, 100 * v) for k, v in t["retrograde"].items()), 100 * t["low_outside"]))
    for path in sorted(glob.glob(C.out("sourcesmask_*.json"))):
        r = json.load(open(path))
        print("\n%s: synthetic / observed - 1 (masked fraction observed / synthetic)" % os.path.basename(path))
        for name in r:
            o, s = r[name]["observed"], r[name]["synthetic"]
            for k in o:
                if k in s:
                    print("  %-12s %-10s (%.1f%% / %.1f%%) %s" % (name, k, 100 * o[k]["masked"], 100 * s[k]["masked"], " ".join(
                        "%s:%+.1f%%" % (n, 100 * (np.mean(s[k]["curve"][n]) / np.mean(o[k]["curve"][n]) - 1))
                        for n in o[k]["curve"] if n in s[k]["curve"])))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run(a[1]), "mask": lambda: mask(a[1]), "speeds": speeds, "summary": summary}[a[0]]()
