"""Measurement errors, cuts and the tails of the threshold.

    python scripts/errors.py twins YEAR
        twin trajectories of one meteor (begin within 2 s and 10 km, radiant
        < 3 deg, v_g < 10 %) in the summary of YEAR: D_SH between the two
        solutions (an empirical floor of measurement noise for D*), and the
        robust sd of the differences normalised by the quoted sigmas (1 if the
        sigmas were right), over all IAU codes. Written twice: for every pair
        (twins_YEAR.json, the first run, which despite this docstring did not
        filter the stations) and for pairs with disjoint station sets only
        (twins_disjoint_YEAR.json), the independent solutions
    python scripts/errors.py chance YEAR...
        twin pairs found by chance (the list shifted by 1000 s) with the
        one-sided window that matches the real test (the build
        reports counted a two-sided window, twice the chance rate)
    python scripts/errors.py cuts CAT
        how much the observed threshold moves with stricter cuts (>= 3
        stations; e < 0.95; both): D*(N) of each subset over the base
        catalogue; and the synthetic sample with the same e cut
    python scripts/errors.py tails CAT
        observed and synthetic 1st and 0.1th percentiles of the nearest-
        neighbour D_SH at N = 4000 and 20 000, besides the 5th; and the error
        of the expected number of chance pairs implied by a bias b of D*,
        (1 + b)^k - 1 with k = 1/alpha of the observed law
    python scripts/errors.py dupeffect CAT
        what duplicate trajectories do to the observed threshold: D*(N) of the
        catalogue with duplicates (cuts only, clean_gmn(keep_duplicates=True))
        against the v3.2 catalogue, N = 5000 to 50 000
    python scripts/errors.py summary
"""
import glob
import json
import os
import sys

import numpy as np

import common as C
from sporadic_bg import catalogues as CAT
from sporadic_bg import generator as GEN
from sporadic_bg import metrics as M
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

EL = ["q", "e", "i", "node", "w"]


def src_of(year):
    return os.environ["GMN2025_FILE"] if str(year) == "2025" else os.environ["GMN_ALL"]


def _twin_stats(d, a, b):
    X = d[EL].to_numpy(float)
    dsh = np.array([M.d_sh(X[i:i + 1], X[j:j + 1])[0, 0] for i, j in zip(a, b)])
    out = dict(pairs=int(len(a)), dsh_quantiles={str(q): float(np.percentile(dsh, q)) for q in (5, 16, 50, 84, 95)})
    norm = {}
    for c, sc in (("vg", "svg"), ("e", "se"), ("q", "sq"), ("beta_g", "sbeta")):
        s = np.sqrt(d[sc].to_numpy(float)[a] ** 2 + d[sc].to_numpy(float)[b] ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (d[c].to_numpy(float)[a] - d[c].to_numpy(float)[b]) / s
        z = z[np.isfinite(z) & (s > 0)]
        norm[c] = float(1.4826 * np.median(np.abs(z - np.median(z))))
    out["robust_sd_normalised"] = norm
    return out


def twins(year):
    raw = CAT.read_gmn_summary(src_of(year), years=[str(year)], stations=True)
    raw["t"] = CAT._seconds(raw.beg_utc)
    a, b = CAT.twin_pairs(raw.rename(columns={"bet_g": "beta_g"}))
    d = raw.rename(columns=CAT.RENAME)
    ok = CAT.gmn_quality(raw)
    sel = ok[a] & ok[b]
    a, b = a[sel], b[sel]
    st = [set(x.split(",")) for x in raw.stations]
    shared = np.array([len(st[i] & st[j]) > 0 for i, j in zip(a, b)], bool)
    out = dict(year=str(year), pairs_all=int(len(a)), pairs_sharing_a_station=int(shared.sum()),
               all_pairs=_twin_stats(d, a, b), **_twin_stats(d, a[~shared], b[~shared]))
    out["note"] = ("disjoint station sets only (independent solutions); pairs selected within 3 deg and 10 %: "
                   "the robust sds are lower bounds")
    C.dump(out, C.out("twins_disjoint_%s.json" % year))
    print({k: v for k, v in out.items() if k != "all_pairs"})


def chance(years):
    path = C.out("chance_twins.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for year in years:
        raw = CAT.read_gmn_summary(src_of(year), years=[str(year)])
        raw["t"] = CAT._seconds(raw.beg_utc)
        d = raw.rename(columns={"bet_g": "beta_g"})
        a, _ = CAT.twin_pairs(d)
        ca, _ = CAT.twin_pairs(d, off=1000.0)
        res[str(year)] = dict(rows=int(len(d)), pairs=int(len(a)), chance_pairs_shift_1000s=int(len(ca)))
        C.dump(res, path)
        print(year, res[str(year)], flush=True)


def dupeffect(cat):
    year = cat[3:]
    withdup, _ = CAT.clean_gmn(src_of(year), years=[year], keep_duplicates=True)
    res = {}
    for name, df in (("with duplicates", withdup), ("v3.2 catalogue", C.catalogue(cat))):
        X, inc = T.coords(df, "D_SH")
        res[name] = dict(n=int(len(df)), curve=T.dstar_curve(X, inc, ("dupeffect", "D_SH", cat, name),
                                                             ns=(5000, 10000, 20000, 50000)))
        C.dump(res, C.out("dupeffect_%s.json" % cat))


def cuts(cat):
    import application as APP
    obs = C.catalogue(cat)
    subsets = {"base": np.ones(len(obs), bool), "e<0.95": (obs.e < 0.95).to_numpy()}
    if "nstat" in obs:
        subsets["nstat>=3"] = (obs.nstat >= 3).to_numpy()
        subsets["both"] = subsets["nstat>=3"] & subsets["e<0.95"]
    syn = GEN.load(APP.model_path(cat)).sample(min(3 * len(obs), 400000), np.random.default_rng(V.seed("cuts", cat)))
    res = {}
    for name, m in subsets.items():
        X, inc = T.coords(obs[m], "D_SH")
        res[name] = dict(n=int(m.sum()), curve=T.dstar_curve(X, inc, ("cuts", "D_SH", cat, name), ns=(2000, 5000, 10000, 20000)))
    Xs, incs = T.coords(syn[syn.e < 0.95], "D_SH")
    res["synthetic e<0.95"] = dict(n=int(len(Xs)), curve=T.dstar_curve(Xs, incs, ("cuts", "D_SH", cat, "syn e"), ns=(2000, 5000, 10000, 20000)))
    C.dump(res, C.out("cuts_%s.json" % cat))


def tails(cat):
    import application as APP
    obs = C.catalogue(cat)
    syn = GEN.load(APP.model_path(cat)).sample(min(3 * len(obs), 400000), np.random.default_rng(V.seed("tails", cat)))
    res = {}
    for b, sel in V.BANDS.items():
        Xo, Xs = V.E(obs[sel(obs.i.values)]).astype(float), V.E(syn[sel(syn.i.values)]).astype(float)
        res[b] = {}
        for n in (4000, 20000):
            if n > min(len(Xo), len(Xs)):
                continue
            po, ps = {0.1: [], 1.0: [], 5.0: []}, {0.1: [], 1.0: [], 5.0: []}
            for r in range(4):
                io = np.random.default_rng(V.seed("tails", cat, b, n, r, "o")).choice(len(Xo), n, replace=False)
                is_ = np.random.default_rng(V.seed("tails", cat, b, n, r, "s")).choice(len(Xs), n, replace=False)
                do, ds = T.nn_within(Xo[io], "D_SH"), T.nn_within(Xs[is_], "D_SH")
                for f in po:
                    po[f].append(float(np.percentile(do, f)))
                    ps[f].append(float(np.percentile(ds, f)))
            res[b][str(n)] = {str(f): dict(observed=float(np.mean(po[f])), synthetic=float(np.mean(ps[f])),
                                           ratio=float(np.mean(ps[f]) / np.mean(po[f]))) for f in po}
    law = json.load(open(C.out("law_%s.json" % cat)))["D_SH"]["observed"]["law"]
    res["k"] = {b: (1.0 / law[b]["alpha"] if law.get(b) else None) for b in V.BANDS}
    C.dump(res, C.out("tails_%s.json" % cat))


def summary():
    def q(r):
        return " ".join("p%s %.4f" % (k, v) for k, v in r["dsh_quantiles"].items())
    for p in sorted(glob.glob(C.out("twins_disjoint_*.json"))):
        r = json.load(open(p))
        print("\ntwins %s, disjoint station sets: %d of %d pairs (%d share a station); D_SH between the two solutions %s;"
              " robust sd of normalised differences %s" % (r["year"], r["pairs"], r["pairs_all"], r["pairs_sharing_a_station"],
                                                          q(r), {k: round(v, 2) for k, v in r["robust_sd_normalised"].items()}))
        a = r["all_pairs"]
        print("  all pairs (as in twins_%s.json): %s; robust sd %s" % (r["year"], q(a),
              {k: round(v, 2) for k, v in a["robust_sd_normalised"].items()}))
    p = C.out("chance_twins.json")
    if os.path.exists(p):
        print("\ntwin pairs by chance (list shifted 1000 s, one-sided window as the real test):")
        for y, r in sorted(json.load(open(p)).items()):
            print("  %s  rows %7d  pairs %6d  by chance %3d (%.2f%% of the pairs)"
                  % (y, r["rows"], r["pairs"], r["chance_pairs_shift_1000s"], 100 * r["chance_pairs_shift_1000s"] / max(r["pairs"], 1)))
    for p in sorted(glob.glob(C.out("dupeffect_*.json"))):
        r = json.load(open(p))
        if len(r) < 2:
            continue
        a, b = r["v3.2 catalogue"]["curve"], r["with duplicates"]["curve"]
        print("\n%s: observed D*(N) without duplicates over with duplicates - 1 (%d and %d orbits)"
              % (os.path.basename(p), r["v3.2 catalogue"]["n"], r["with duplicates"]["n"]))
        for band in V.BANDS:
            print("  %-8s %s" % (band, " ".join("%s:%+.1f%%" % (n, 100 * (a[band][n]["mean"] / b[band][n]["mean"] - 1))
                                             for n in a[band] if n in b[band])))
    for p in sorted(glob.glob(C.out("cuts_*.json"))):
        r = json.load(open(p))
        print("\n%s: observed D*(N) of each subset over the base catalogue" % os.path.basename(p))
        for name, v in r.items():
            base = r["base"]["curve"]
            print("  %-18s n=%6d  %s" % (name, v["n"], "  ".join(
                "%s: %s" % (b, " ".join("%s:%+.1f%%" % (n, 100 * (v["curve"][b][n]["mean"] / base[b][n]["mean"] - 1))
                                        for n in v["curve"][b] if n in base[b])) for b in V.BANDS)))
        if "synthetic e<0.95" in r and "e<0.95" in r:
            s_, o_ = r["synthetic e<0.95"]["curve"], r["e<0.95"]["curve"]
            print("  synthetic e<0.95 over observed e<0.95:  %s" % "  ".join(
                "%s: %s" % (b, " ".join("%s:%+.1f%%" % (n, 100 * (s_[b][n]["mean"] / o_[b][n]["mean"] - 1))
                                        for n in s_[b] if n in o_[b])) for b in V.BANDS))
    for p in sorted(glob.glob(C.out("tails_*.json"))):
        r = json.load(open(p))
        print("\n%s: synthetic/observed percentile of the NN distance; chance-pair error (1+b)^k - 1 at the 5th,"
              " with k = 1/alpha of the law and with the local slope k1 = ln 5 / ln(p5/p1) of the observed NN distribution"
              % os.path.basename(p))
        for b in V.BANDS:
            k = r["k"][b]
            for n, v in r[b].items():
                b5 = v["5.0"]["ratio"] - 1
                k1 = np.log(5.0) / np.log(v["5.0"]["observed"] / v["1.0"]["observed"])
                print("  %-8s N=%5s  p0.1 %+.1f%%  p1 %+.1f%%  p5 %+.1f%%  -> chance pairs %+.0f%% (k=%.2f) | %+.0f%% (k1=%.2f)"
                      % (b, n, 100 * (v["0.1"]["ratio"] - 1), 100 * (v["1.0"]["ratio"] - 1), 100 * b5,
                         100 * ((1 + b5) ** k - 1) if k else float("nan"), k or float("nan"),
                         100 * ((1 + b5) ** k1 - 1), k1))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"twins": lambda: twins(a[1]), "chance": lambda: chance(a[1:]), "cuts": lambda: cuts(a[1]),
     "dupeffect": lambda: dupeffect(a[1]),
     "tails": lambda: tails(a[1]), "summary": summary}[a[0]]()
