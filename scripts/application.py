"""The threshold law D*(N) = A N^-alpha, observed and synthetic, per
inclination band and dissimilarity function, with the generator fitted on
each whole catalogue.

    python scripts/application.py fit CAT          whole-catalogue model -> models/CAT.pkl (+ .json)
    python scripts/application.py law CAT [FUNC ...]
        N = 500 ... 50 000 per band, 4 subsamples; the synthetic sample is 3x the
        catalogue (at most 400 000) -> results/law_CAT.json
    python scripts/application.py smalln CAT [FUNC ...]
        N = 500, 1000, 2000 with 20 subsamples and two independent synthetic
        samples (the 5th percentile rests on few pairs there) -> results/smalln_CAT.json
    python scripts/application.py summary

CAT: cams, gmn2023, gmn2024, gmn2025. Fits of the full GMN catalogues take
hours; --checkpoint makes them resumable (models/ckpt_CAT).
"""
import glob
import json
import os
import sys
import time

import numpy as np

import common as C
from sporadic_bg import generator as GEN
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

SYN_MAX, FACTOR = 400000, 3
SMALL_NS, SMALL_REPS, SAMPLES = (500, 1000, 2000), 20, 2
# labels in the random keys of the published runs (kept for exact reproduction)
KEY_LAW, KEY_SMALL, SYN = "aplicacion", "ruido", "v3"


def model_path(cat):
    os.makedirs(C.MODELS, exist_ok=True)
    return os.path.join(C.MODELS, "%s.pkl" % cat)


def fit(cat):
    d = C.catalogue(cat)
    t = time.time()
    g = GEN.SporadicBackground(procs=C.PROCS, ckpt=os.path.join(C.MODELS, "ckpt_%s" % cat)).fit(d, verbose=True)
    g.save(model_path(cat))
    s = g.summary()
    s["fit_s"] = time.time() - t
    C.dump(s, model_path(cat)[:-4] + ".json")


def synthetic(cat, n, key):
    return GEN.load(model_path(cat)).sample(min(FACTOR * n, SYN_MAX), np.random.default_rng(V.seed(*key)))


def law(cat, funcs):
    obs = C.catalogue(cat)
    syn = synthetic(cat, len(obs), (KEY_LAW, cat))
    path = C.out("law_%s.json" % cat)
    res = json.load(open(path)) if os.path.exists(path) else {}
    for f in funcs:
        if f in res:
            continue
        res[f] = {}
        for src, df in (("observed", obs), ("synthetic", syn)):
            X, inc = T.coords(df, f)
            curve = T.dstar_curve(X, inc, (cat, f, src if src == "observed" else SYN))
            res[f][src] = dict(curve=curve, law={b: T.fit_law(c) for b, c in curve.items()}, n=len(X))
        C.dump(res, path)
        print(cat, f, " ".join("%s alpha %.3f/%.3f" % (b, res[f]["observed"]["law"][b]["alpha"],
                                                      res[f]["synthetic"]["law"][b]["alpha"])
                               for b in V.BANDS if res[f]["observed"]["law"][b]), flush=True)


def _small_curve(X, inc, key):
    out = {}
    for b, sel in V.BANDS.items():
        Xb = X[sel(inc)]
        out[b] = {}
        for n in SMALL_NS:
            if n > len(Xb):
                break
            out[b][str(n)] = [float(np.percentile(T.nn_within(
                Xb[np.random.default_rng(V.seed(KEY_SMALL, *key, b, n, r)).choice(len(Xb), n, replace=False)],
                key[1]), T.F)) for r in range(SMALL_REPS)]
    return out


def smalln(cat, funcs):
    obs = C.catalogue(cat)
    g = GEN.load(model_path(cat))
    syn = [g.sample(min(FACTOR * len(obs), SYN_MAX), np.random.default_rng(V.seed(KEY_SMALL, cat, s)))
           for s in range(SAMPLES)]
    path = C.out("smalln_%s.json" % cat)
    res = json.load(open(path)) if os.path.exists(path) else {}
    for f in funcs:
        if f in res:
            continue
        r = {"observed": _small_curve(*T.coords(obs, f), (cat, f, "observed"))}
        for s, df in enumerate(syn):
            r["synthetic_%d" % s] = _small_curve(*T.coords(df, f), (cat, f, SYN, s))
        res[f] = r
        C.dump(res, path)
        print(cat, f, "done", flush=True)


def summary():
    for path in sorted(glob.glob(C.out("law_*.json"))):
        cat = os.path.basename(path)[4:-5]
        res = json.load(open(path))
        print("\n%s" % cat)
        for f, r in res.items():
            for b in V.BANDS:
                o, s = r["observed"]["curve"][b], r["synthetic"]["curve"][b]
                lo, ls = r["observed"]["law"][b], r["synthetic"]["law"][b]
                print("  %-6s %-8s alpha obs %s syn %s | syn/obs at N: %s" % (
                    f, b, "%.3f" % lo["alpha"] if lo else "--", "%.3f" % ls["alpha"] if ls else "--",
                    " ".join("%s:%+.1f%%" % (k, 100 * (s[k]["mean"] / o[k]["mean"] - 1)) for k in o if k in s)))


if __name__ == "__main__":
    a = sys.argv[1:]
    funcs = a[2:] or list(T.FUNCS)
    {"fit": lambda: fit(a[1]), "law": lambda: law(a[1], funcs), "smalln": lambda: smalln(a[1], funcs),
     "summary": summary}[a[0]]()
