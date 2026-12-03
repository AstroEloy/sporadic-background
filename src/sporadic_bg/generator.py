"""The synthetic sporadic background generator.

    gen = SporadicBackground(procs=4).fit(catalogue)     # a pandas DataFrame
    synthetic = gen.sample(100_000, np.random.default_rng(1))
    gen.save("model.pkl");  gen = load("model.pkl")

The catalogue needs the geocentric columns lam_sc (Sun-centred ecliptic
longitude of the radiant, deg), beta_g (deg), vg (km/s) and sol (solar
longitude, deg), and the elements q, e, i, node, w and inva = 1/a used by
the calibration.

Fitting, all of it on the training catalogue alone:

1. (h_d, h_s, alpha) by 5-fold held-out likelihood over GRID (GRID_LARGE
   above LARGE orbits, where the validation runs at the catalogue's full size
   on blocks of N_VAL orbits with pilots against CV_REF orbits).
2. No-memorisation constraint. The training orbits are split once more:
   80 % to fit, 20 % (at most N_VAL) held out. A generator fitted on the 80 %
   produces as many orbits as were held out, and the internal memorisation
   ratio -- median nearest-neighbour D_SH from them to the 80 %, over the
   same from the held-out orbits -- is averaged over N_INT repetitions. If it
   is below TAU (TAU_LARGE above LARGE orbits), h_d rises in steps of 5 %
   (h_s and alpha at their optimum) until it is not, up to MAX_FACTOR.
3. The final density with those widths, its one-dimensional distributions
   calibrated by raking (calibration.Raked), dates jittered by DATE deg.
"""
from __future__ import annotations

import functools
import json
import os
import pickle
import warnings

import numpy as np

from . import calibration as CB
from . import density as GS
from . import validation as V

GRID = dict(nfold=5, grid_d=(0.04, 0.05, 0.065, 0.08, 0.1, 0.12), grid_s=(0.12, 0.18, 0.27, 0.4),
            grid_a=(0.0, 0.125, 0.25, 0.375, 0.5))
GRID_LARGE = dict(nfold=5, grid_d=(0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.065, 0.08),
                  grid_s=(0.06, 0.08, 0.12, 0.18, 0.27), grid_a=(0.25, 0.375, 0.5, 0.625, 0.75))
LARGE, N_VAL, CV_REF = 60000, 6000, 50000
TAU, N_INT, STEP, MAX_FACTOR = 0.90, 10, 1.05, 2.0   # v3.2: N_INT 3 -> 10
TAU_LARGE = 0.92     # above LARGE the held-out part is a small fraction of the catalogue
                     # and the internal estimate loses the margin it otherwise has
DATE = 0.5
VERSION = "v3.2 (2026-11-21)"
# text keys of the random draws of the internal memorisation estimate; kept
# as they are so that published fits are reproduced exactly
_KEY_SPLIT, _KEY_SAMPLE = "v3 internal", "v3 internal sample"


class SporadicBackground:
    def __init__(self, procs=4, seed=0, tau=None, ckpt=None):
        """procs: processes for the cross-validation and the pilot densities;
        tau: override the memorisation threshold; ckpt: a directory where every
        expensive step is saved as it finishes, so an interrupted fit resumes."""
        self.procs, self.seed, self.tau, self.ckpt = procs, seed, tau, ckpt

    def _kde(self, large, **fixed):
        kw = dict(fast=True, sol_jitter=DATE, pilot_procs=self.procs, ckpt=self.ckpt)
        if fixed:
            kw.update(fixed)
        else:
            kw.update(alpha=None, procs=self.procs, **(GRID_LARGE if large else GRID))
            if large:
                kw.update(cv_full=True, n_val=N_VAL, cv_ref=CV_REF)
        # a partial, not a lambda: the fitted generator must pickle (v3.2)
        return functools.partial(GS.SphereKDE, **kw)

    def _internal_memorisation(self, df, large, **widths):
        cache, key = {}, None
        if self.ckpt:
            os.makedirs(self.ckpt, exist_ok=True)
            cpath = os.path.join(self.ckpt, "internal.json")
            cache = json.load(open(cpath)) if os.path.exists(cpath) else {}
            key = GS._digest(df.lam_sc.to_numpy(float), df.beta_g.to_numpy(float), df.vg.to_numpy(float),
                             df.sol.to_numpy(float), extra=repr((sorted(widths.items()), self.seed, N_VAL, DATE)))
        out = []
        for r in range(N_INT):
            if key and "%s/%d" % (key, r) in cache:
                out.append(cache["%s/%d" % (key, r)])
                continue
            idx = np.random.default_rng(V.seed(_KEY_SPLIT, self.seed, r)).permutation(len(df))
            nv = min(len(df) // 5, N_VAL)
            hold, fit = df.iloc[idx[:nv]], df.iloc[idx[nv:]]
            g = CB.Raked(self._kde(large, **widths)).fit(fit)
            S = g.sample(len(hold), np.random.default_rng(V.seed(_KEY_SAMPLE, self.seed, r)))
            a = V.nearest(V.E(hold), V.E(fit), processes=self.procs).astype(float)
            s = V.nearest(V.E(S), V.E(fit), processes=self.procs).astype(float)
            out.append(float(np.median(s) / np.median(a)))
            if key:
                cache["%s/%d" % (key, r)] = out[-1]
                tmp = cpath + ".tmp"
                json.dump(cache, open(tmp, "w"), indent=1)
                os.replace(tmp, cpath)
        return float(np.mean(out)), out

    def fit(self, df, verbose=False):
        large = len(df) > LARGE
        tau = self.tau if self.tau is not None else (TAU_LARGE if large else TAU)
        base = self._kde(large)().fit(df)
        self.optimum = dict(hd=base.hd, hs=base.hs, alpha=base.alpha)
        if verbose:
            print("likelihood optimum:", self.optimum, flush=True)
        self.path = []
        f = 1.0
        while True:
            w = dict(hd=base.hd * f, hs=base.hs, alpha=base.alpha)
            m, reps = self._internal_memorisation(df, large, **w)
            self.path.append(dict(w, factor=f, memorisation=m, repeats=reps))
            if verbose:
                print("h_d %.4f: internal memorisation %.3f (tau %.2f)" % (w["hd"], m, tau), flush=True)
            if m >= tau or f * STEP > MAX_FACTOR + 1e-9:
                break
            f *= STEP
        self.capped = bool(m < tau)
        if self.capped:
            warnings.warn("internal memorisation %.3f below tau %.2f at the largest width allowed "
                          "(h_d x %.2f)" % (m, tau, f))
        self.widths = w
        self.version = VERSION
        self.model = CB.Raked(self._kde(large, **w)).fit(df)
        self.h = (w["hd"], w["hs"], w["alpha"], DATE)
        self.diag = self.model.diag
        self.n_fit = len(df)
        return self

    def sample(self, n, rng=None, exclude=None):
        """n synthetic orbits (DataFrame: lam_sc, beta_g, vg, sol, q, e, i, w, node, a, inva).
        exclude: positions, in the fitted catalogue, of orbits whose kernels are
        left out (leave-group-out null of a candidate group)."""
        if rng is None or isinstance(rng, (int, np.integer)):
            rng = np.random.default_rng(rng)
        if exclude is None:
            return self.model.sample(n, rng)
        return self.model.sample(n, rng, exclude=exclude)

    def summary(self):
        return dict(version=getattr(self, "version", "v3.0"), capped=getattr(self, "capped", None),
                    n=self.n_fit, widths=self.widths, optimum=self.optimum,
                    path=[{k: v for k, v in p.items() if k != "repeats"} for p in self.path])

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
