"""Shared pieces of the reproduction scripts: catalogues, splits and nulls.

Environment:
    SPORADIC_DATA     directory with the cleaned catalogues
                      cams.csv       sporadic clean-cams CAMS-v2-2013.csv -o cams.csv
                      gmn2023.csv    sporadic clean-gmn <summary> --year 2023 -o gmn2023.csv
                      gmn2024.csv, gmn2025.csv likewise (duplicates removed)
    SPORADIC_RESULTS  output directory (default ./results)
    SPORADIC_MODELS   fitted whole-catalogue models (default ./models)
    CV_PROCS          processes for fitting (default 4); NN_PROCS for the
                      nearest-neighbour searches (default 4)

Random draws are keyed by text (validation.seed). The keys are those of the
runs reported in the paper, so the scripts reproduce its numbers exactly.
"""
from __future__ import annotations

import json
import os

import numpy as np

from sporadic_bg import validation as V
from sporadic_bg.catalogues import load_catalogue
from sporadic_bg.generator import SporadicBackground

DATA = os.environ.get("SPORADIC_DATA", "data")
RESULTS = os.environ.get("SPORADIC_RESULTS", "results")
MODELS = os.environ.get("SPORADIC_MODELS", "models")
PROCS = int(os.environ.get("CV_PROCS", 4))
N_GMN = 29015
CATALOGUES = ("cams", "gmn2023", "gmn2024", "gmn2025")
NULL_NAME = {"gmn2025": "GMN2025", "gmn2024": "GMN2024", "gmn2023": "GMN2023"}


def out(name):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, name)


def catalogue(cat):
    return load_catalogue(os.path.join(DATA, "%s.csv" % cat))


def generator():
    return SporadicBackground(procs=PROCS)


def fitted(tag, tr):
    """The generator fitted on tr, cached under SPORADIC_MODELS/fits (keyed by
    the tag and a digest of the training orbits), so that every script working
    on the same split reuses one fit. The fit is deterministic."""
    import hashlib
    import pickle
    import time
    from sporadic_bg.generator import load
    h = hashlib.sha1(np.ascontiguousarray(tr[["lam_sc", "beta_g", "vg", "sol"]].to_numpy(float)).tobytes())
    name = "".join(ch if ch.isalnum() else "_" for ch in tag) + "_" + h.hexdigest()[:12] + ".pkl"
    d = os.path.join(MODELS, "fits")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    if os.path.exists(path):
        return load(path)
    t = time.time()
    m = SporadicBackground(procs=PROCS, ckpt=os.path.join(MODELS, "ckpt_fits", name[:-4])).fit(tr)
    m.fit_s = time.time() - t
    m.ckpt = None
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(m, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return m


def cams_halves(full, k, key):
    """[(train half, test half)] of CAMS split k, in both directions."""
    p = np.random.default_rng(V.seed(key + " cams", k)).permutation(len(full))
    H1 = full.iloc[p[:len(full) // 2]].reset_index(drop=True)
    H2 = full.iloc[p[len(full) // 2:]].reset_index(drop=True)
    return [(H1, H2), (H2, H1)]


def gmn_halves(g, k, both, key):
    """[(direction, seed key, training half, test half)] of GMN split k."""
    p = np.random.default_rng(V.seed(key + " gmn", k)).permutation(len(g))
    h = len(g) // 2
    Ah, Bh = g.iloc[p[:h]], g.iloc[p[h:]]
    res = []
    for d, (Th, Eh) in enumerate([(Bh, Ah), (Ah, Bh)][:2 if both else 1]):
        res.append((d, (key + " gmn", k) if d == 0 else (key + " gmn", k, "d1"), Th, Eh))
    return res


def gmn_case(skey, Th, Eh, n):
    """train (n orbits of the training half), test (N_GMN of the other half),
    floor reference (N_GMN more of the training half, disjoint from train)."""
    q = np.random.default_rng(V.seed(*skey, "sub")).permutation(len(Th))
    test = Eh.sample(N_GMN, random_state=V.seed(*skey, "test") % 2 ** 31).reset_index(drop=True)
    return (Th.iloc[q[:n]].reset_index(drop=True), test, Th.iloc[q[n:n + N_GMN]].reset_index(drop=True))


def round2_cases(cat, k0, k1):
    """The independent splits of the second confirmation round:
    (tag, train, test, floor reference)."""
    if cat == "cams":
        full = catalogue("cams")
        for k in range(k0, k1):
            tr, te = cams_halves(full, k, "confirm8")[0]
            yield "cams k%d" % k, tr, te, tr
    else:
        g = catalogue(cat)
        for k in range(k0, k1):
            _, skey, Th, Eh = gmn_halves(g, k, False, "confirm8g23")[0]
            tr, te, fl = gmn_case(skey, Th, Eh, N_GMN)
            yield "g23 k%d" % k, tr, te, fl


def null(cat):
    """The K-S null of a catalogue (computed once, then read from results/)."""
    path = out("null_%s.json" % cat)
    if os.path.exists(path):
        return json.load(open(path))
    full = catalogue(cat)
    if cat == "cams":                 # 400 random halvings
        from scipy import stats
        rng = np.random.default_rng(V.seed("null splits"))
        D = {c: [] for c in V.COLS}
        n = len(full) // 2
        for _ in range(400):
            p = rng.permutation(len(full))
            a, b = full.iloc[p[:n]], full.iloc[p[n:]]
            for c in V.COLS:
                D[c].append(stats.ks_2samp(a[c], b[c]).statistic)
        res = {c: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95))) for c, v in D.items()}
    else:                             # 200 pairs of disjoint samples of N_GMN orbits
        res = V.null_ks(full, N_GMN, "%s nullDD" % NULL_NAME[cat])
    json.dump(res, open(path, "w"), indent=1)
    return res


def dump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)


def ks_train(te, tr):
    from scipy import stats
    return {c: float(stats.ks_2samp(te[c], tr[c]).statistic) for c in V.COLS}

