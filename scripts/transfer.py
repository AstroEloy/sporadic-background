"""Out-of-sample threshold laws.

    python scripts/transfer.py years
        the whole-catalogue model of one GMN year predicting D*(N) of another
        year (synthetic A / observed B), beside the plain prediction by
        catalogue A itself (observed A / observed B); C2ST of each against B
    python scripts/transfer.py halves cams|gmn2023|gmn2024|gmn2025
        cross-fitted law: the generator fitted on one half of the catalogue,
        D*(N) of its synthetic sample against the other half (gmn2025 reuses the
        scale fit on half of split 0, CAMS the round-1 fit 'cams k0 d0')
    python scripts/transfer.py extrapolate
        the generator fitted on 10 % of GMN 2025 predicting D*(N) of the whole
        catalogue up to N = 200 000 (twenty times the training size of a band)
    python scripts/transfer.py extrapolate_heldout
        the observed curve of the extrapolation from the 90 % of
        GMN 2025 not used to fit (the first run used the whole catalogue,
        training orbits included) -> extrapolate_heldout_gmn2025.json
    python scripts/transfer.py years_c2st
        the year-to-year C2ST with and without the node, which
        for Earth-crossing orbits nearly fixes the date (Omega = sol or
        sol + 180 deg), so that the AUC is not only seasonal coverage
    python scripts/transfer.py summary
        tables, and laws D* = D0 (N / 5000)^-alpha with standard errors from the
        subsample scatter and a curvature test (quadratic term in log N); the
        standard errors are also given scaled by sqrt(chi2/dof) when the
        scatter about the law exceeds the subsample errors, and alpha of the
        other real samples of the same catalogue (the training half, the whole
        catalogue) is shown beside it (no bootstrap with refits was
        made, see DESVIACIONES)
"""
import glob
import json
import os
import sys

import numpy as np

import common as C
from sporadic_bg import generator as GEN
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

NS_BIG = T.NS + (100000, 200000)
GMN = ("gmn2023", "gmn2024", "gmn2025")


def model(cat):
    import application as APP
    return GEN.load(APP.model_path(cat))


def curve(df, key, ns=T.NS, reps=T.REPS):
    X, inc = T.coords(df, "D_SH")
    return T.dstar_curve(X, inc, (key[0], "D_SH") + tuple(key[1:]), ns=ns, reps=reps)   # key[1]: the function


def c2st(A, B, key, n=50000):
    import power
    return power.c2st(A.sample(min(n, len(A)), random_state=V.seed(key, "a") % 2 ** 31),
                      B.sample(min(n, len(B)), random_state=V.seed(key, "b") % 2 ** 31), key)


def years():
    path = C.out("transfer_years.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    obs = {c: C.catalogue(c) for c in GMN}
    law = {c: json.load(open(C.out("law_%s.json" % c)))["D_SH"]["observed"]["curve"] for c in GMN}
    for a in GMN:
        syn = None
        for b in GMN:
            k = "%s->%s" % (a, b)
            if a == b or k in res:
                continue
            if syn is None:
                syn = model(a).sample(min(3 * max(len(obs[x]) for x in GMN), 400000),
                                      np.random.default_rng(V.seed("transfer", a)))
            cs = curve(syn, ("transfer", a, "syn"))
            res[k] = dict(synthetic=cs, catalogue=law[a], target=law[b],
                          c2st_model=c2st(syn, obs[b], ("c2st model", a, b)),
                          c2st_catalogue=c2st(obs[a], obs[b], ("c2st cat", a, b)))
            C.dump(res, path)
            print(k, "done", flush=True)


def halves(cat):
    path = C.out("halves_%s.json" % cat)
    if os.path.exists(path):
        return
    full = C.catalogue(cat)
    if cat == "cams":
        tr, te = C.cams_halves(full, 0, "confirm7")[0]
        m = C.fitted("cams k0 d0", tr)
    elif cat == "gmn2025":
        _, skey, Th, Eh = C.gmn_halves(full, 0, False, "confirm7")[0]
        tr, te = Th.reset_index(drop=True), Eh.reset_index(drop=True)
        q = np.random.default_rng(V.seed(*skey, "sub")).permutation(len(Th))
        tr = Th.iloc[q[:len(Th)]].reset_index(drop=True)          # validate.py scale half: the same orbits, same order
        m = C.fitted("escala half", tr)
    else:
        p = np.random.default_rng(V.seed("law halves", cat)).permutation(len(full))
        h = len(full) // 2
        tr, te = full.iloc[p[:h]].reset_index(drop=True), full.iloc[p[h:]].reset_index(drop=True)
        m = C.fitted("law half %s" % cat, tr)
    syn = m.sample(min(3 * len(te), 400000), np.random.default_rng(V.seed("halves", cat)))
    C.dump(dict(n_train=len(tr), n_test=len(te), widths=m.widths,
                observed=curve(te, ("halves", cat, "obs")), synthetic=curve(syn, ("halves", cat, "syn")),
                training=curve(tr, ("halves", cat, "train"))), path)


def extrapolate():
    path = C.out("extrapolate_gmn2025.json")
    if os.path.exists(path):
        return
    full = C.catalogue("gmn2025")
    p = np.random.default_rng(V.seed("extrapolate", "gmn2025")).permutation(len(full))
    tr = full.iloc[p[:len(full) // 10]].reset_index(drop=True)
    m = C.fitted("extrapolate 10pc gmn2025", tr)
    syn = m.sample(min(len(full), 600000), np.random.default_rng(V.seed("extrapolate syn")))
    C.dump(dict(n_train=len(tr), n_full=len(full), widths=m.widths,
                observed=curve(full, ("extrap", "obs"), ns=NS_BIG, reps=2),
                synthetic=curve(syn, ("extrap", "syn"), ns=NS_BIG, reps=2)), path)


def extrapolate_heldout():
    path = C.out("extrapolate_heldout_gmn2025.json")
    if os.path.exists(path):
        return
    full = C.catalogue("gmn2025")
    p = np.random.default_rng(V.seed("extrapolate", "gmn2025")).permutation(len(full))
    rest = full.iloc[p[len(full) // 10:]].reset_index(drop=True)          # the orbits not used to fit
    C.dump(dict(n_train=len(full) // 10, n_heldout=len(rest),
                observed=curve(rest, ("extrap", "obs heldout"), ns=NS_BIG, reps=2)), path)


def features_no_node(df):
    r = np.radians
    return np.column_stack([df.q, df.e, df.i, np.sin(r(df.w)), np.cos(r(df.w))])


def _c2st(A, B, key, feats, n=50000):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    a = A.sample(min(n, len(A)), random_state=V.seed(key, "a") % 2 ** 31)
    b = B.sample(min(n, len(B)), random_state=V.seed(key, "b") % 2 ** 31)
    m = min(len(a), len(b))
    rng = np.random.default_rng(V.seed(key, "c2st"))
    a, b = a.iloc[rng.choice(len(a), m, replace=False)], b.iloc[rng.choice(len(b), m, replace=False)]
    X = np.vstack([feats(a), feats(b)])
    y = np.r_[np.ones(m), np.zeros(m)]
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    return float(np.mean(cross_val_score(clf, X, y, cv=5, scoring="roc_auc")))


def years_c2st():
    import power
    path = C.out("transfer_years_c2st.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    obs = {c: C.catalogue(c) for c in GMN}
    for a in GMN:
        syn = None
        for b in GMN:
            k = "%s->%s" % (a, b)
            if a == b or k in res:
                continue
            if syn is None:
                syn = model(a).sample(min(3 * max(len(obs[x]) for x in GMN), 400000),
                                      np.random.default_rng(V.seed("transfer", a)))
            res[k] = {name: dict(model=_c2st(syn, obs[b], ("c2st2 model", a, b, name), f),
                                 catalogue=_c2st(obs[a], obs[b], ("c2st2 cat", a, b, name), f))
                      for name, f in (("all", power.features), ("no node", features_no_node))}
            C.dump(res, path)
            print(k, res[k], flush=True)


def law_fit(c, n0=5000.0):
    """D* = D0 (N/n0)^-alpha by weighted least squares on the subsample means;
    standard errors from the subsample scatter; and the quadratic term."""
    n = np.array([int(k) for k in c], float)
    y = np.log([c[k]["mean"] for k in c])
    sd = np.array([max(c[k]["sd"], 1e-4) / c[k]["mean"] / np.sqrt(max(len(c[k]["reps"]), 1)) for k in c])
    x = np.log(n / n0)
    if len(n) < 4:
        return None
    W = 1 / sd ** 2
    X1 = np.column_stack([np.ones_like(x), x])
    cov1 = np.linalg.inv(X1.T @ (W[:, None] * X1))
    b1 = cov1 @ X1.T @ (W * y)
    X2 = np.column_stack([np.ones_like(x), x, x ** 2])
    cov2 = np.linalg.inv(X2.T @ (W[:, None] * X2))
    b2 = cov2 @ X2.T @ (W * y)
    chi1 = float(np.sum(W * (y - X1 @ b1) ** 2) / max(len(n) - 2, 1))
    chi2_ = float(np.sum(W * (y - X2 @ b2) ** 2) / max(len(n) - 3, 1))
    return dict(D0=float(np.exp(b1[0])), alpha=float(-b1[1]), se_alpha=float(np.sqrt(cov1[1, 1])),
                se_lnD0=float(np.sqrt(cov1[0, 0])), quad=float(b2[2]), se_quad=float(np.sqrt(cov2[2, 2])),
                chi2_dof=chi1, se_alpha_scaled=float(np.sqrt(cov1[1, 1] * max(1.0, chi1))),
                se_quad_scaled=float(np.sqrt(cov2[2, 2] * max(1.0, chi2_))))


def ratios(a, b):
    return {band: {k: a[band][k]["mean"] / b[band][k]["mean"] - 1 for k in a[band] if k in b[band]} for band in a}


def summary():
    p = C.out("transfer_years.json")
    if os.path.exists(p):
        res = json.load(open(p))
        print("\nYear to year: bias of D*(N) against the target year (model A | catalogue A)")
        for k, r in res.items():
            rm, rc = ratios(r["synthetic"], r["target"]), ratios(r["catalogue"], r["target"])
            print("  %s  C2ST model %.3f catalogue %.3f" % (k, r["c2st_model"], r["c2st_catalogue"]))
            for band in rm:
                print("    %-8s " % band + " ".join("%s:%+.0f|%+.0f" % (n, 100 * rm[band][n], 100 * rc[band].get(n, np.nan))
                                                    for n in rm[band]))
    p = C.out("transfer_years_c2st.json")
    if os.path.exists(p):
        print("\nYear to year C2ST (AUC), model A | catalogue A against catalogue B, with and without the node:")
        for k, r in json.load(open(p)).items():
            print("  %s  all %.3f | %.3f   no node %.3f | %.3f" % (k, r["all"]["model"], r["all"]["catalogue"],
                                                                r["no node"]["model"], r["no node"]["catalogue"]))
    files = sorted(glob.glob(C.out("halves_*.json"))) + [C.out("extrapolate_gmn2025.json")]
    for p in files:
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        cat = os.path.basename(p)[:-5].split("_")[-1]
        obs, label = r["observed"], "held-out"
        if os.path.basename(p).startswith("extrapolate"):
            hp = C.out("extrapolate_heldout_gmn2025.json")
            if os.path.exists(hp):
                obs, label = json.load(open(hp))["observed"], "held-out 90 %"
            else:
                label = "WHOLE catalogue, training orbits included (first run)"
        full = None
        lp = C.out("law_%s.json" % cat)
        if os.path.exists(lp):
            full = json.load(open(lp))["D_SH"]["observed"]["curve"]
        print("\n%s (train %d): synthetic / observed %s - 1, and the laws (standard errors from the subsample "
              "scatter; scaled by sqrt(chi2/dof) in brackets)" % (os.path.basename(p), r["n_train"], label))
        rr = ratios(r["synthetic"], obs)
        for band in rr:
            keys = [k for k in obs[band] if k in r["synthetic"][band]]
            lo = law_fit({k: obs[band][k] for k in keys})
            ls = law_fit({k: r["synthetic"][band][k] for k in keys})
            print("  %-8s %s" % (band, " ".join("%s:%+.1f%%" % (n, 100 * v) for n, v in rr[band].items())))
            if lo and ls:
                print("           alpha obs %.3f +- %.3f (%.3f), chi2/dof %.1f, quad %+.3f +- %.3f (%.3f) | syn %.3f +- %.3f (%.3f)"
                      " | D0 obs %.4f syn %.4f" % (lo["alpha"], lo["se_alpha"], lo["se_alpha_scaled"], lo["chi2_dof"],
                                                  lo["quad"], lo["se_quad"], lo["se_quad_scaled"], ls["alpha"],
                                                  ls["se_alpha"], ls["se_alpha_scaled"], lo["D0"], ls["D0"]))
                other = []
                if "training" in r:
                    lt = law_fit({k: r["training"][band][k] for k in keys if k in r["training"][band]})
                    if lt:
                        other.append("training half %.3f" % lt["alpha"])
                if full is not None:
                    lf = law_fit({k: full[band][k] for k in keys if k in full[band]})
                    if lf:
                        other.append("whole catalogue %.3f" % lf["alpha"])
                if other:
                    print("           alpha of the other real samples on the same N: " + ", ".join(other))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"years": years, "halves": lambda: halves(a[1]), "extrapolate": extrapolate,
     "extrapolate_heldout": extrapolate_heldout, "years_c2st": years_c2st, "summary": summary}[a[0]]()
