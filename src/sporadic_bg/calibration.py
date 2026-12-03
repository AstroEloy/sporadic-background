"""Calibration of the one-dimensional distributions by raking.

A joint density smoothed at the scale of the nearest-neighbour spacing blurs
the one-dimensional distributions, which the data pin down far more finely
(by about 1 % of the cumulative distribution in e, i and 1/a). Raking -- the
calibration step of survey sampling (Deming & Stephan 1940) -- corrects this:
a pool `pool` times larger than the request is drawn from the density, each
pool orbit is weighted so that the weighted distributions of COLS match the
catalogue on `bins` quantile bins (iterative proportional fitting), and n
orbits are kept without replacement with probability proportional to the
weight (Efraimidis & Spirakis 2006).

Every kept orbit is still a draw from the density, so memorisation, joint
distributions and thresholds remain genuine tests; the one-dimensional tests
of COLS pass largely by construction.
"""
from __future__ import annotations

import copy

import numpy as np

COLS = ("q", "e", "i", "node", "w", "vg", "inva")
MIN_POOL = 200000   # v3.2: small requests are raked on a pool of at least this size


def rake(idx, target, max_iter=300, tol=2e-4):
    """Weights matching every set of bin proportions; returns w, iterations, max deviation."""
    w = np.ones(len(idx[0]))
    for it in range(1, max_iter + 1):
        dev = 0.0
        for ix, t in zip(idx, target):
            cur = np.bincount(ix, weights=w, minlength=len(t))
            cur = cur / cur.sum()
            dev = max(dev, float(np.abs(cur - t).max()))
            w *= np.where(cur > 0, t / np.where(cur > 0, cur, 1.0), 1.0)[ix]
        if dev < tol:
            break
    return w, it, dev


class Raked:
    """A density generator (built by `base`, a factory) with raked marginals."""

    def __init__(self, base, cols=COLS, bins=100, pool=20):
        self.base_factory, self.cols, self.bins, self.pool = base, cols, bins, pool

    def fit(self, df):
        self.base = self.base_factory().fit(df)
        self.h = self.base.h
        self._train = {c: df[c].to_numpy(float) for c in self.cols}
        self._targets()
        self.diag = []
        return self

    def _targets(self):
        self.edges, self.target = [], []
        for c in self.cols:
            x = self._train[c]
            e = np.unique(np.quantile(x, np.linspace(0, 1, self.bins + 1)[1:-1]))
            self.edges.append(e)
            self.target.append(np.bincount(np.searchsorted(e, x, side="right"),
                                           minlength=len(e) + 1) / len(x))

    def variant(self, bins=None, pool=None, sol_jitter=None):
        """The same fitted density with other calibration or date settings
        (sensitivity study); the original is left untouched."""
        v = copy.copy(self)
        v.base = copy.copy(self.base)
        v.diag = []
        if bins is not None:
            v.bins = bins
            v._targets()
        if pool is not None:
            v.pool = pool
        if sol_jitter is not None:
            v.base.sol_jitter = sol_jitter
        return v

    def sample(self, n, rng, exclude=None):
        P = (self.base.sample(max(self.pool * n, MIN_POOL), rng) if exclude is None
             else self.base.sample(max(self.pool * n, MIN_POOL), rng, exclude=exclude))
        idx = [np.searchsorted(e, P[c].to_numpy(float), side="right") for c, e in zip(self.cols, self.edges)]
        w, it, dev = rake(idx, self.target)
        keys = np.log(rng.random(len(w))) / w
        sel = np.sort(np.argpartition(keys, len(w) - n)[len(w) - n:])
        self.diag.append(dict(n=n, pool=len(w), iterations=it, max_dev=dev,
                              ess_frac=float(w.sum() ** 2 / (w ** 2).sum() / len(w)),
                              w_max_over_mean=float(w.max() / w.mean())))
        return P.iloc[sel].reset_index(drop=True)
