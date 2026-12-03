"""Power of the validation tests: deliberately wrong generators
("straw men") on the splits of the second round, judged by the battery with
its fixed thresholds and, for GMN 2023, by every statistic calibrated against
its own null (real orbits presented as a synthetic sample).

    python scripts/power.py run cams|gmn2023 K0 K1      straw men on splits K0..K1-1
    python scripts/power.py null gmn2023 K0 K1          real-vs-real replicates (two per split)
    python scripts/power.py summary

Straw men, built from the generator fitted on the split (cached fit):
    generator            the generator itself (reference)
    no-raking            its density without the calibration
    width xF             all kernel widths (h_d and h_s) x F, F = 0.4, 0.67, 1.5, 2.5
    copies P + x1.5      a fraction P = 0.1, 0.2, 0.3 of exact training orbits, the rest
                         from the density with widths x1.5
    product-elements     independent marginals of q, e, i, node, w
    product-geocentric   independent marginals of lam_sc, beta_g, v_g, sol, raked
    sol-perm+raking      solar longitudes permuted, raked

Extra statistics: the memorisation ratio at the 1st, 5th, 10th and 50th
percentiles, and a classifier two-sample test (C2ST: gradient boosting, 5-fold
cross-validated ROC AUC, synthetic against the test half).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import common as C
import nulls
from sporadic_bg import calibration as CB
from sporadic_bg import density as GS
from sporadic_bg import geometry as G
from sporadic_bg import validation as V

QS = (1, 5, 10, 50)
WIDTHS = (0.4, 0.67, 1.5, 2.5)
COPIES = (0.1, 0.2, 0.3)


class Mixture:
    """A fraction p of exact training orbits, the rest from `model`."""

    def __init__(self, model, train, p):
        self.m, self.train, self.p = model, train, p
        self.h = "copies %.1f" % p

    def sample(self, n, rng):
        k = int(round(self.p * n))
        rep = k > len(self.train)
        cp = self.train.iloc[rng.choice(len(self.train), k, replace=rep)]
        S = self.m.sample(n - k, rng)
        cols = [c for c in S.columns if c in cp.columns]
        out = pd.concat([cp[cols], S[cols]], ignore_index=True)
        return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


class ProductElements:
    h = "product of element marginals"

    def fit(self, df):
        self.X = {c: df[c].to_numpy(float) for c in ("q", "e", "i", "node", "w")}
        return self

    def sample(self, n, rng):
        d = pd.DataFrame({c: x[rng.integers(0, len(x), n)] for c, x in self.X.items()})
        return d.assign(inva=(1 - d.e) / d.q, a=d.q / (1 - d.e))


class ProductGeo:
    h = "product of geocentric marginals"

    def fit(self, df):
        self.X = {c: df[c].to_numpy(float) for c in ("lam_sc", "beta_g", "vg", "sol")}
        return self

    def sample(self, n, rng):
        parts, got = [], 0
        while got < n:
            m = int(1.2 * (n - got)) + 200
            g = {c: x[rng.integers(0, len(x), m)] for c, x in self.X.items()}
            el = G.geo_to_elements(g["lam_sc"], g["beta_g"], g["vg"], g["sol"])
            d = pd.DataFrame(dict(**g, **{k: el[k] for k in G.ELEMENTS}))
            d = d[(d.e < 1) & (d.e > 0) & (d.q > 0) & d.q.notna()]
            parts.append(d)
            got += len(d)
        return pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)


def straw_men(m, tr):
    hd, hs, a = m.widths["hd"], m.widths["hs"], m.widths["alpha"]

    def dens(f):
        return CB.Raked(lambda: GS.SphereKDE(hd=hd * f, hs=hs * f, alpha=a, fast=True, sol_jitter=0.5,
                                            pilot_procs=C.PROCS)).fit(tr)
    out = [("generator", m), ("no-raking", m.model.base)]
    cache = {}
    for f in WIDTHS:
        cache[f] = dens(f)
        out.append(("width x%g" % f, cache[f]))
    for p in COPIES:
        out.append(("copies %.1f + x1.5" % p, Mixture(cache[1.5], tr, p)))
    out.append(("product-elements", ProductElements().fit(tr)))
    out.append(("product-geocentric", CB.Raked(lambda: ProductGeo()).fit(tr)))
    out.append(("sol-perm+raking", CB.Raked(lambda: nulls.SolNull("sol-perm")).fit(tr)))
    return out


def features(df):
    r = np.radians
    return np.column_stack([df.q, df.e, df.i, np.sin(r(df.node)), np.cos(r(df.node)),
                            np.sin(r(df.w)), np.cos(r(df.w))])


def c2st(S, te, key):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    n = min(len(S), len(te))
    rng = np.random.default_rng(V.seed(key, "c2st"))
    a = S.iloc[rng.choice(len(S), n, replace=False)]
    b = te.iloc[rng.choice(len(te), n, replace=False)]
    X = np.vstack([features(a), features(b)])
    y = np.r_[np.ones(n), np.zeros(n)]
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    return float(np.mean(cross_val_score(clf, X, y, cv=5, scoring="roc_auc")))


def extra(S, tr, te, key):
    ab = V.nearest(V.E(te), V.E(tr)).astype(float)
    sb = V.nearest(V.E(S), V.E(tr)).astype(float)
    return dict(mem_quantiles={str(q): float(np.percentile(sb, q) / np.percentile(ab, q)) for q in QS},
                c2st_auc=c2st(S, te, key))


def run(cat, k0, k1):
    null = C.null(cat)
    path = C.out("power_%s_%d-%d.json" % (cat, k0, k1))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["split"], r["strawman"]) for r in res}
    for tag, tr, te, fl in C.round2_cases(cat, k0, k1):
        m = C.fitted(tag, tr)
        for name, model in straw_men(m, tr):
            if (tag, name) in done:
                continue
            r = V.evaluate("%s | %s" % (tag, name), tr, te, fl, null, model=model, seed_tag=tag + " power " + name)
            S = model.sample(len(te), np.random.default_rng(V.seed(tag, "power extra", name)))
            r.update(split=tag, strawman=name, train_D=C.ks_train(te, tr), **extra(S, tr, te, (tag, name)))
            r.pop("calibration", None)
            res.append(r)
            C.dump(res, path)


def null_reps(cat, k0, k1):
    """Real-vs-real: for GMN splits, two samples of real orbits from the
    training half, disjoint from the training and floor orbits, evaluated as
    synthetic samples."""
    assert cat != "cams", "CAMS has no spare real orbits"
    null = C.null(cat)
    g = C.catalogue(cat)
    path = C.out("power_null_%s_%d-%d.json" % (cat, k0, k1))
    res = []
    for k in range(k0, k1):
        _, skey, Th, Eh = C.gmn_halves(g, k, False, "confirm8g23")[0]
        q = np.random.default_rng(V.seed(*skey, "sub")).permutation(len(Th))
        tr, fl = Th.iloc[q[:C.N_GMN]].reset_index(drop=True), Th.iloc[q[C.N_GMN:2 * C.N_GMN]].reset_index(drop=True)
        te = Eh.sample(C.N_GMN, random_state=V.seed(*skey, "test") % 2 ** 31).reset_index(drop=True)
        spare = Th.iloc[q[2 * C.N_GMN:]].reset_index(drop=True)
        for r_ in range(2):
            real = spare.iloc[r_ * C.N_GMN:(r_ + 1) * C.N_GMN].reset_index(drop=True)
            if len(real) < C.N_GMN:
                break

            class Real:
                h = "real"

                def sample(self, n, rng, _r=real):
                    return _r.iloc[np.sort(rng.choice(len(_r), min(n, len(_r)), replace=False))].reset_index(drop=True)
            tag = "g23 k%d" % k
            r = V.evaluate("%s | real %d" % (tag, r_), tr, te, fl, null, model=Real(), seed_tag="%s real %d" % (tag, r_))
            r.update(split=tag, strawman="real %d" % r_, train_D=C.ks_train(te, tr), **extra(real, tr, te, (tag, r_)))
            res.append(r)
            C.dump(res, path)


def stats_of(r):
    s = dict(memorisation=r["memorisation"], close=r["frac_below_p5"], chi2=r["chi2"], twod_max=max(r["twod"]),
             c2st=r["c2st_auc"], nodes=r["nodes"])
    s.update({"mem_q%s" % q: v for q, v in r["mem_quantiles"].items()})
    s.update({"dstar4000 %s" % b: v - 1 for b, v in r["dstar4000"].items()})
    s.update({"dstar_n %s" % b: v - 1 for b, v in r["dstar_n"].items()})
    s.update({"ks %s" % c: v["ratio"] for c, v in r["marginals"].items()})
    return s


def summary():
    for cat in ("cams", "gmn2023"):
        ev = [e for f in sorted(glob.glob(C.out("power_%s_*.json" % cat))) for e in json.load(open(f))
              if "null" not in f]
        if not ev:
            continue
        nul = [stats_of(e) for f in sorted(glob.glob(C.out("power_null_%s_*.json" % cat))) for e in json.load(open(f))]
        print("\n%s: straw men (mean over splits); fixed-threshold verdict (C3 = nodes: 1 by construction for any"
              " density sample, below 1 for real catalogue orbits); calibrated |z| > 3 against %d real-vs-real"
              % (cat, len(nul)))
        names = list(dict.fromkeys(e["strawman"] for e in ev))
        for nm in names:
            es = [e for e in ev if e["strawman"] == nm]
            st = {k: np.mean([stats_of(e)[k] for e in es]) for k in stats_of(es[0])}
            fails = []
            # C1a' per marginal: fails in an evaluation when D is above the null p95 and above the training
            # half's own D; with 3 splits, counts are shown
            nl = C.null(cat)
            c1a = {c: sum((e["marginals"][c]["D"] >= nl[c]["p95"]) and (e["marginals"][c]["D"] > e["train_D"][c])
                          for e in es) for c in es[0]["marginals"]}
            bad = ["%s %d/%d" % (c, k, len(es)) for c, k in c1a.items() if k]
            if any(k / len(es) > 0.20 for k in c1a.values()):
                fails.append("C1a'(" + ",".join(bad) + ")")
            if st["memorisation"] < 0.90:
                fails.append("C2")
            if np.mean([(e["chi2"] <= 1.3) and (max(e["twod"]) <= 1.5) for e in es]) < 0.8:
                fails.append("C1b")
            if st["nodes"] < 1.0:
                fails.append("C3")
            if max(abs(st[k]) for k in st if k.startswith("dstar")) > 0.10:
                fails.append("C4")
            z = []
            if nul:
                for k, v in st.items():
                    ref = np.array([x[k] for x in nul])
                    sd = ref.std(ddof=1)
                    if sd > 0 and abs(v - ref.mean()) / sd > 3:
                        z.append(k)
            print("  %-22s mem %.3f close %4.1f%% q1 %.2f chi2 %.2f 2D %.2f C2ST %.3f D*N %s | fixed: %-24s | z>3: %s"
                  % (nm, st["memorisation"], 100 * st["close"], st["mem_q1"], st["chi2"], st["twod_max"], st["c2st"],
                     " ".join("%+.0f" % (100 * st["dstar_n %s" % b]) for b in V.BANDS), ",".join(fails) or "-",
                     ",".join(z) if nul else "(no null)"))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run(a[1], int(a[2]), int(a[3])), "null": lambda: null_reps(a[1], int(a[2]), int(a[3])),
     "summary": summary}[a[0]]()
