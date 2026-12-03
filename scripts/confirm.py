"""Preregistered confirmation on GMN 2019-2022 (trabajo/v32/CRITERIOS_CONFIRMACION.md).

    python scripts/confirm.py build YEAR            catalogue from GMN_ALL -> SPORADIC_DATA/confirm/gmnYEAR.csv
    python scripts/confirm.py eval YEAR K0 K1        splits K0..K1-1 (and the positive control)
    python scripts/confirm.py negative YEAR         seed-based generator on splits 0-4
    python scripts/confirm.py scale YEAR            training on the whole training half of split 0
    python scripts/confirm.py double YEAR           29 015 training orbits, reference of 58 030 disjoint
    python scripts/confirm.py full YEAR             whole-catalogue model and its D_SH law (descriptive)
    python scripts/confirm.py functions YEAR        five functions on splits 0-4 (descriptive)
    python scripts/confirm.py verdict               applies the criteria -> SPORADIC_RESULTS/confirm/VEREDICTO.json

Nothing here may change once the data are open (see the protocol).
"""
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats

import common as C
from sporadic_bg import baselines as B
from sporadic_bg import catalogues as CAT
from sporadic_bg import generator as GEN
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

KEY = "confirm9"
PRIMARY, SECONDARY = ("2021", "2022"), ("2020",)
N = C.N_GMN
GMN_DESIGN_MIN = 4 * N
NEG_SPLITS = 5
DDIR = os.path.join(C.DATA, "confirm")
RDIR = os.path.join(C.RESULTS, "confirm")
MDIR = os.path.join(C.MODELS, "confirm")


def rpath(name):
    os.makedirs(RDIR, exist_ok=True)
    return os.path.join(RDIR, name)


def cat_path(year):
    return os.path.join(DDIR, "gmn%s.csv" % year)


def build(year):
    os.makedirs(DDIR, exist_ok=True)
    if os.path.exists(cat_path(year)):
        print("exists", cat_path(year))
        return
    src = os.environ["GMN_ALL"]
    import build_data
    d, rep = CAT.clean_gmn(src, years=[year])
    rep.update(source=src, sha256=build_data.sha256(src), design=design_of(len(d)))
    C.dump(rep, rpath("dedup_gmn%s.json" % year))
    d.to_csv(cat_path(year) + ".tmp", index=False)
    os.replace(cat_path(year) + ".tmp", cat_path(year))
    print("gmn%s: %d orbits, design %s (pairs %d, chance %d, removed %d + %d shower twins)"
          % (year, len(d), rep["design"], rep["pairs"], rep["chance_pairs_shift_1000s"],
             rep["removed_as_duplicates"], rep["removed_as_twins_of_shower_trajectories"]))


def design_of(n):
    return "gmn" if n >= GMN_DESIGN_MIN else "cams"


def catalogue(year):
    return CAT.load_catalogue(cat_path(year))


def split(g, year, k):
    """(train, test, floor reference, spare part of the training half, other half minus test)."""
    skey = (KEY + " g" + year, k)
    p = np.random.default_rng(V.seed(*skey)).permutation(len(g))
    h = len(g) // 2
    Th, Eh = g.iloc[p[:h]].reset_index(drop=True), g.iloc[p[h:]].reset_index(drop=True)
    if design_of(len(g)) == "cams":
        return Th, Eh, Th, None, None
    q = np.random.default_rng(V.seed(*skey, "sub")).permutation(len(Th))
    tr = Th.iloc[q[:N]].reset_index(drop=True)
    fl = Th.iloc[q[N:2 * N]].reset_index(drop=True)
    pe = np.random.default_rng(V.seed(*skey, "test")).permutation(len(Eh))
    te = Eh.iloc[pe[:N]].reset_index(drop=True)
    rest = Eh.iloc[pe[N:]].reset_index(drop=True)
    return tr, te, fl, Th, rest


def null(year, g):
    path = rpath("null_gmn%s.json" % year)
    if os.path.exists(path):
        return json.load(open(path))
    if design_of(len(g)) == "gmn":
        res = V.null_ks(g, N, "%s null g%s" % (KEY, year))
    else:
        rng = np.random.default_rng(V.seed(KEY, "null halves", year))
        D = {c: [] for c in V.COLS}
        n = len(g) // 2
        for _ in range(400):
            p = rng.permutation(len(g))
            a, b = g.iloc[p[:n]], g.iloc[p[n:]]
            for c in V.COLS:
                D[c].append(stats.ks_2samp(a[c], b[c]).statistic)
        res = {c: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95))) for c, v in D.items()}
    C.dump(res, path)
    return res


class RealSample:
    """Positive control: real orbits presented as a synthetic sample."""
    h = "real"

    def __init__(self, pool):
        self.pool = pool

    def sample(self, n, rng):
        idx = rng.choice(len(self.pool), min(n, len(self.pool)), replace=False)
        return self.pool.iloc[np.sort(idx)].reset_index(drop=True)


def fitted(tag, tr):
    old = C.MODELS
    C.MODELS = MDIR
    try:
        return C.fitted(tag, tr)
    finally:
        C.MODELS = old


def evaluate(year, k0, k1):
    g = catalogue(year)
    nl = null(year, g)
    path = rpath("eval_gmn%s_%d-%d.json" % (year, k0, k1))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {r["tag"] for r in res}
    for k in range(k0, k1):
        tag = "c9 g%s k%d" % (year, k)
        if tag in done:
            continue
        tr, te, fl, _, _ = split(g, year, k)
        t = time.time()
        m = fitted(tag, tr)
        r = V.evaluate(tag, tr, te, fl, nl, model=m)
        r.update(year=year, k=k, design=design_of(len(g)), widths=m.widths, optimum=m.optimum, path=m.path,
                 capped=getattr(m, "capped", None), version=getattr(m, "version", None),
                 fit_s=getattr(m, "fit_s", None), eval_s=time.time() - t, train_D=C.ks_train(te, tr))
        if design_of(len(g)) == "gmn":
            pc = V.evaluate(tag + " | positive", tr, te, fl, nl, model=RealSample(fl), seed_tag=tag + " positive")
            r["positive_control"] = {k2: pc[k2] for k2 in ("memorisation", "frac_below_p5", "chi2", "twod",
                                                           "dstar4000", "dstar_n", "marginals")}
        res.append(r)
        C.dump(res, path)


def negative(year):
    g = catalogue(year)
    nl = null(year, g)
    res = []
    for k in range(NEG_SPLITS):
        tr, te, fl, _, _ = split(g, year, k)
        m = B.SeedBased()
        m.fit(tr)
        r = V.evaluate("c9 g%s k%d | seed-based" % (year, k), tr, te, fl, nl, model=m, seed_tag="c9 g%s k%d" % (year, k))
        res.append(r)
        C.dump(res, rpath("negative_gmn%s.json" % year))


def scale(year):
    g = catalogue(year)
    nl = null(year, g)
    tr, te, fl, Th, rest = split(g, year, 0)
    if Th is None:
        print("design CAMS: the scale test is the round itself")
        return
    fl2 = rest.iloc[:N].reset_index(drop=True)          # floor reference disjoint from the whole training half
    m = fitted("c9 g%s scale" % year, Th)
    r = V.evaluate("c9 g%s scale" % year, Th, te, fl2, nl, model=m)
    r.update(n_train=len(Th), widths=m.widths, capped=getattr(m, "capped", None), path=m.path)
    C.dump(r, rpath("scale_gmn%s.json" % year))


def double(year):
    g = catalogue(year)
    tr, te, fl, Th, rest = split(g, year, 0)
    if Th is None:
        print("design CAMS: no double test")
        return
    ref = rest.iloc[:2 * N].reset_index(drop=True)
    m = fitted("c9 g%s k0" % year, tr)
    big = m.sample(len(ref), np.random.default_rng(V.seed(KEY, "double", year)))
    r = {b: v["ratio"] for b, v in V.scale(ref, big, "%s double g%s" % (KEY, year)).items()}
    C.dump(dict(ratios=r, n_train=len(tr), n_ref=len(ref)), rpath("double_gmn%s.json" % year))


def full(year):
    g = catalogue(year)
    os.makedirs(MDIR, exist_ok=True)
    mp = os.path.join(MDIR, "gmn%s_full.pkl" % year)
    if os.path.exists(mp):
        m = GEN.load(mp)
    else:
        m = GEN.SporadicBackground(procs=C.PROCS, ckpt=os.path.join(MDIR, "ckpt_gmn%s" % year)).fit(g, verbose=True)
        m.save(mp)
    syn = m.sample(min(3 * len(g), 400000), np.random.default_rng(V.seed(KEY, "law", year)))
    res = {"summary": m.summary()}
    for src, df in (("observed", g), ("synthetic", syn)):
        X, inc = T.coords(df, "D_SH")
        curve = T.dstar_curve(X, inc, (KEY + " g" + year, "D_SH", src))
        res[src] = dict(curve=curve, law={b: T.fit_law(c) for b, c in curve.items()}, n=len(X))
    C.dump(res, rpath("law_gmn%s.json" % year))


def functions(year):
    import extra_tests as XT
    g = catalogue(year)
    res = []
    for k in range(NEG_SPLITS):
        tag = "c9 g%s k%d" % (year, k)
        tr, te, fl, _, _ = split(g, year, k)
        old = C.MODELS
        C.MODELS = MDIR
        try:
            res.append(XT.one(tag, tr, te))
        finally:
            C.MODELS = old
        C.dump(res, rpath("functions_gmn%s.json" % year))


# ---------------------------------------------------------------- criteria
def _load(pattern):
    return [e for f in sorted(glob.glob(rpath(pattern))) for e in json.load(open(f))]


def judge(ev, nl):
    n = len(ev)
    cells = {}
    for kind in ("dstar4000", "dstar_n"):
        for b in V.BANDS:
            x = np.array([e[kind][b] - 1 for e in ev])
            m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))
            cells["%s %s" % (kind, b)] = dict(mean=m, se=se, ci=(m - 1.96 * se, m + 1.96 * se),
                                             ok=bool(abs(m) <= 0.07 and abs(m) + 1.96 * se <= 0.10))
    mem = np.array([e["memorisation"] for e in ev])
    close = np.array([e["frac_below_p5"] for e in ev])
    joint = float(np.mean([(e["chi2"] <= 1.3) and (max(e["twod"]) <= 1.5) for e in ev]))
    cols = list(ev[0]["marginals"])
    c1a = {c: float(np.mean([not ((e["marginals"][c]["D"] >= nl[c]["p95"]) and (e["marginals"][c]["D"] > e["train_D"][c]))
                             for e in ev])) for c in cols}
    P1 = all(c["ok"] for c in cells.values())
    P2 = bool(mem.mean() >= 0.90 and close.mean() <= 0.085 and mem.min() >= 0.85)
    P3 = bool(joint >= 0.80)
    return dict(n=n, P1=P1, P2=P2, P3=P3, confirmed=bool(P1 and P2 and P3), cells=cells,
                memorisation=dict(mean=float(mem.mean()), min=float(mem.min()), close_mean=float(close.mean())),
                joint_pass=joint, secondary=dict(C1a_prime=c1a, C1a_prime_ok=all(v >= 0.80 for v in c1a.values()),
                                                 nodes_min=float(min(e["nodes"] for e in ev))))


def verdict():
    out = {}
    for year in PRIMARY + SECONDARY:
        ev = _load("eval_gmn%s_*.json" % year)
        if not ev:
            continue
        nl = json.load(open(rpath("null_gmn%s.json" % year)))
        j = judge(ev, nl)
        j["role"] = "primary" if year in PRIMARY else "secondary"
        pcs = [e["positive_control"] for e in ev if "positive_control" in e]
        if pcs:
            j["positive_control"] = dict(memorisation=float(np.mean([p["memorisation"] for p in pcs])),
                                         dstar_bias={"%s %s" % (k, b): float(np.mean([p[k][b] for p in pcs]) - 1)
                                                     for k in ("dstar4000", "dstar_n") for b in V.BANDS})
        neg = rpath("negative_gmn%s.json" % year)
        if os.path.exists(neg):
            nm = float(np.mean([e["memorisation"] for e in json.load(open(neg))]))
            j["negative_control"] = dict(memorisation=nm, fails_P2=bool(nm < 0.5))
            j["protocol_valid"] = bool(nm < 0.5)
        sc = rpath("scale_gmn%s.json" % year)
        if os.path.exists(sc):
            s = json.load(open(sc))
            d = list(s["dstar4000"].values()) + list(s["dstar_n"].values())
            j["scale"] = dict(memorisation=s["memorisation"], dstar=d,
                              ok=bool(s["memorisation"] >= 0.90 and max(abs(x - 1) for x in d) <= 0.10))
        db = rpath("double_gmn%s.json" % year)
        if os.path.exists(db):
            r = json.load(open(db))["ratios"]
            j["double"] = dict(ratios=r, ok=bool(max(abs(v - 1) for k, v in r.items() if k != "all") <= 0.10))
        out[year] = j
        print("GMN %s (%s, %d evaluations): P1 %s  P2 %s  P3 %s  ->  %s"
              % (year, j["role"], j["n"], j["P1"], j["P2"], j["P3"],
                 "CONFIRMADO" if j["confirmed"] else "NO CONFIRMADO"))
        for c, v in j["cells"].items():
            print("    %-18s %+.1f%%  IC95 [%+.1f, %+.1f]%%  %s" % (c, 100 * v["mean"], 100 * v["ci"][0], 100 * v["ci"][1],
                                                                 "ok" if v["ok"] else "FALLA"))
        print("    memorisation %.3f (min %.3f), close %.1f%%, joint pass %.0f%%"
              % (j["memorisation"]["mean"], j["memorisation"]["min"], 100 * j["memorisation"]["close_mean"],
                 100 * j["joint_pass"]))
    C.dump(out, rpath("VEREDICTO.json"))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"build": lambda: build(a[1]), "eval": lambda: evaluate(a[1], int(a[2]), int(a[3])),
     "negative": lambda: negative(a[1]), "scale": lambda: scale(a[1]), "double": lambda: double(a[1]),
     "full": lambda: full(a[1]), "functions": lambda: functions(a[1]), "verdict": verdict}[a[0]]()
