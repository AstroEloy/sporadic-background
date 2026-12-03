"""The association threshold D*(N).

D* is the f-th percentile (f = 5 by default) of the nearest-neighbour
distance among N orbits of one inclination band: the distance below which a
fraction f of unrelated orbits find a partner. Measured as a function of N
for each band and dissimilarity function, it follows D* = A N^-alpha.

    curve = dstar_curve(X, inc, key)        # X from coords(df, "D_SH")
    law = fit_law(curve["i<30"])            # {"A": ..., "alpha": ...}
"""
from __future__ import annotations

import os
import tempfile
from multiprocessing import Pool

import numpy as np

from . import metrics as M
from .validation import BANDS, seed

NS = (500, 1000, 2000, 5000, 10000, 20000, 50000)
REPS, F = 4, 5.0
FUNCS = ("D_SH", "D_H", "rho_1", "rho_2", "D_N")
PROCS = int(os.environ.get("NN_PROCS", 4))

_G = {}
_POOL = None


def _rows(task):
    path, fname, s, e = task
    if _G.get("path") != path:                       # each worker maps the current sample once
        _G.update(path=path, X=np.load(path, mmap_mode="r"), f=M.FUNCS[fname])
    X = _G["X"]
    D = _G["f"](np.asarray(X[s:e]), np.asarray(X))
    D[np.arange(e - s), np.arange(s, e)] = np.inf
    return s, D.min(1)


def nn_within(X, fname, chunk=300, procs=None):
    """Nearest-neighbour distance of every orbit to the others under fname,
    over one persistent pool reading X from a memory-mapped file."""
    global _POOL
    if _POOL is None:
        _POOL = Pool(procs or PROCS)
    # rows per task so that a block holds <= 3e6 pairs (the metrics keep ~15
    # temporaries of that size); the distances do not depend on the blocking
    chunk = max(8, min(chunk, 3_000_000 // max(len(X), 1)))
    fd, path = tempfile.mkstemp(suffix=".npy")
    os.close(fd)
    np.save(path, np.ascontiguousarray(X, float))
    res = _POOL.map(_rows, [(path, fname, s, min(s + chunk, len(X))) for s in range(0, len(X), chunk)])
    os.remove(path)
    out = np.empty(len(X))
    for s, v in res:
        out[s:s + len(v)] = v
    return out


def coords(df, fname):
    """Element array (q, e, i, node, w), or the encounter variables for D_N
    (with the orbits whose node is within 0.05 au of the Earth's orbit), and
    the inclinations."""
    if fname == "D_N":
        U, c, ph, lam, ok = M.encounter_variables(df.q, df.e, df.i, df.w, df.node)
        return np.column_stack([U, c, ph, lam])[ok], df.i.to_numpy(float)[ok]
    return df[["q", "e", "i", "node", "w"]].to_numpy(float), df.i.to_numpy(float)


def dstar_curve(X, inc, key, ns=NS, reps=REPS, f=F):
    """{band: {N: dict(mean, sd, reps)}} for N in ns up to the band's size.
    key: a tuple (catalogue, function, source) keying the random subsamples."""
    out = {}
    for b, sel in BANDS.items():
        Xb = X[sel(inc)]
        out[b] = {}
        for n in ns:
            if n > len(Xb):
                break
            v = []
            for r in range(reps):
                idx = np.random.default_rng(seed(key, b, n, r)).choice(len(Xb), n, replace=False)
                v.append(float(np.percentile(nn_within(Xb[idx], key[1]), f)))
            out[b][str(n)] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if reps > 1 else 0.0, reps=v)
    return out


def fit_law(curve):
    """Least-squares D* = A N^-alpha in log-log over the points of one band."""
    n = np.array([int(k) for k in curve], float)
    d = np.array([curve[k]["mean"] for k in curve])
    if len(n) < 3:
        return None
    slope, icpt = np.polyfit(np.log(n), np.log(d), 1)
    return dict(A=float(np.exp(icpt)), alpha=float(-slope), n_max=int(n.max()))
