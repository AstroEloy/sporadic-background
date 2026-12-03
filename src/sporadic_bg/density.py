"""Adaptive kernel density over the direction and energy of the heliocentric
velocity at the Earth.

Each catalogue orbit j carries a von Mises-Fisher kernel on the direction d
(angular width theta_j = h_d * lambda_j, concentration kappa_j = 1/theta_j^2)
times a Gaussian on the energy s (sd h_s * sd(s) * lambda_j). The Abramson
factors lambda_j = (f_j / g)^(-alpha) make the kernels narrow where orbits
are dense: f_j is a pilot density at orbit j with fixed widths (h_d, h_s) and
g the geometric mean of the f_j.

(h_d, h_s, alpha) are chosen by held-out likelihood over a grid, with
n-fold cross-validation. For large catalogues (cv_full=True) the validation
runs at the catalogue's full size: nfold disjoint blocks of n_val orbits,
each scored against all the other orbits, with one pilot per width pair
computed against cv_ref orbits drawn outside every block (the pilot of an
orbit outside that reference includes its own kernel, so an isolated orbit
does not receive an absurd Abramson factor).

A draw takes an orbit at random, moves its direction inside the vMF kernel
(Wood 1994) and its energy inside the Gaussian, keeps its solar longitude
jittered by sol_jitter (deg), and converts back to a radiant, a speed and
orbital elements. Draws outside the observed range of v_g are rejected.

Expensive steps can be checkpointed (ckpt: a directory): the score of every
grid point and every pilot density are saved as they finish, so an
interrupted fit resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import geometry as G

LOG2PI = np.log(2 * np.pi)


def _logk_fast(Dq, Sq, D, S, kap, sig, chunk=64):
    """log of the mean product kernel (vMF x Gaussian) at the query points,
    every step in place on one cache-sized block."""
    lc = (np.log(kap) - LOG2PI - np.log1p(-np.exp(-2 * kap)) - np.log(sig) - 0.5 * LOG2PI)
    isig = 1.0 / sig
    out = np.empty(len(Dq))
    for a in range(0, len(Dq), chunk):
        lk = Dq[a:a + chunk] @ D.T
        lk -= 1.0
        lk *= kap
        z = Sq[a:a + chunk, None] - S[None]
        z *= isig
        z *= z
        z *= 0.5
        lk -= z
        lk += lc
        m = lk.max(1, keepdims=True)
        lk -= m
        np.exp(lk, out=lk)
        out[a:a + chunk] = m[:, 0] + np.log(lk.mean(1))
    return out


def _logk(Dq, Sq, D, S, kap, sig, chunk=256, fast=False):
    if fast:
        return _logk_fast(Dq, Sq, D, S, kap, sig)
    lc = (np.log(kap) - LOG2PI - np.log1p(-np.exp(-2 * kap)) - np.log(sig) - 0.5 * LOG2PI)
    out = np.empty(len(Dq))
    for a in range(0, len(Dq), chunk):
        dot = Dq[a:a + chunk] @ D.T
        z = (Sq[a:a + chunk, None] - S[None]) / sig[None]
        lk = lc[None] + kap[None] * (dot - 1.0) - 0.5 * z * z
        m = lk.max(1, keepdims=True)
        out[a:a + chunk] = m[:, 0] + np.log(np.exp(lk - m).mean(1))
    return out


def vmf_sample(mu, kap, rng):
    """Wood (1994) on the 2-sphere: one draw around each row of mu."""
    n = len(kap)
    u = rng.random(n)
    w = 1.0 + np.log(u + (1.0 - u) * np.exp(-2 * kap)) / kap
    phi = 2 * np.pi * rng.random(n)
    a = np.where(np.abs(mu[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    e1 = a - np.sum(a * mu, 1, keepdims=True) * mu
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(mu, e1)
    sv = np.sqrt(np.clip(1.0 - w ** 2, 0, None))
    return (w[:, None] * mu + sv[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))


def _pilot_lf(D, S, hd, hs, sd_s, ref=None, fast=False, self_term=False, n_total=None):
    """Centred log pilot density at fixed widths, against the orbits in ref
    (all of them if None).

    self_term (full-size validation): the pilot of every orbit is the one it
    would have against n_total training orbits, its own kernel included at
    weight 1/n_total -- the mean kernel of the other orbits is estimated from
    the reference set. (v3.0 gave the own kernel weight 1/(n_ref + 1), so the
    validated pilot differed from the final model's for isolated orbits.)"""
    Dr, Sr = (D, S) if ref is None else (D[ref], S[ref])
    k0, s0 = 1.0 / hd ** 2, hs * sd_s
    lf = _logk(D, S, Dr, Sr, np.full(len(Dr), k0), np.full(len(Dr), s0), fast=fast)
    if self_term and ref is not None:
        n = len(Dr)
        N = n_total if n_total is not None else len(D)
        inref = np.zeros(len(D), bool)
        inref[ref] = True
        lself = np.log(k0) - LOG2PI - np.log1p(-np.exp(-2 * k0)) - np.log(s0) - 0.5 * LOG2PI
        # log mean kernel of the OTHER orbits: the reference mean as it is for orbits
        # outside the reference, without the own kernel for orbits inside it
        others = lf.copy()
        x = np.minimum(lself - lf[inref] - np.log(n), 0.0)
        with np.errstate(divide="ignore"):
            others[inref] = lf[inref] + np.log(n / (n - 1.0)) + np.log1p(-np.exp(x))
        lf = np.logaddexp(others + np.log(N - 1.0), lself) - np.log(N)
    return lf - lf.mean()


def _widths_of(hd, hs, alpha, lf, sd_s, cap):
    lam = np.exp(-alpha * lf)
    if cap is not None:
        lam = np.minimum(lam, cap)
    return 1.0 / (hd * lam) ** 2, hs * sd_s * lam


_P = {}


def _pilot_init(D, S, Dr, Sr, kap, sig, fast):
    _P.update(D=D, S=S, Dr=Dr, Sr=Sr, kap=kap, sig=sig, fast=fast)


def _pilot_block(ab):
    a, b = ab
    return _logk(_P["D"][a:b], _P["S"][a:b], _P["Dr"], _P["Sr"], _P["kap"], _P["sig"], fast=_P["fast"])


def _pilot_parallel(D, S, hd, hs, sd_s, procs, fast=True):
    """_pilot_lf against all orbits, the query orbits split over processes."""
    k0, s0 = np.full(len(D), 1.0 / hd ** 2), np.full(len(D), hs * sd_s)
    edges = np.linspace(0, len(D), 4 * procs + 1).astype(int)
    with Pool(procs, initializer=_pilot_init, initargs=(D, S, D, S, k0, s0, fast)) as p:
        lf = np.concatenate(p.map(_pilot_block, list(zip(edges[:-1], edges[1:]))))
    return lf - lf.mean()


def _digest(*arrays, extra=""):
    """Short content hash naming checkpoint files after the data and settings."""
    h = hashlib.sha1(extra.encode())
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def _save_npy(path, x):
    tmp = path + ".tmp.npy"
    np.save(tmp, x)
    os.replace(tmp, path)


_W = {}


def _cv_init(D, S, sd_s, cap, alphas, folds, ref, fast=False):
    _W.update(D=D, S=S, sd_s=sd_s, cap=cap, alphas=alphas, folds=folds, ref=ref, fast=fast)


def _cv_task(task):
    """Held-out scores of one width pair: (h_d, h_s, [(alpha, fold, mean log-likelihood)])."""
    hd, hs, fold_ids = task
    D, S, sd_s, cap, ref, fast = _W["D"], _W["S"], _W["sd_s"], _W["cap"], _W["ref"], _W["fast"]
    n_t = len(_W["folds"][fold_ids[0]][0])           # training size of a fold (all equal)
    lf_all = None if ref is None else _pilot_lf(D, S, hd, hs, sd_s, ref, fast, self_term=True, n_total=n_t)
    out = []
    for f in fold_ids:
        t, v = _W["folds"][f]
        lf = (_pilot_lf(D[t], S[t], hd, hs, sd_s, None, fast) if lf_all is None
              else lf_all[t] - lf_all[t].mean())
        for a in _W["alphas"]:
            kap, sig = _widths_of(hd, hs, a, lf, sd_s, cap)
            out.append((a, f, float(_logk(D[v], S[v], D[t], S[t], kap, sig, fast=fast).mean())))
    return hd, hs, out


class SphereKDE:
    """Adaptive vMF x Gaussian density of (d, s); widths fixed (hd, hs, alpha)
    or chosen by cross-validation over (grid_d, grid_s, grid_a)."""

    def __init__(self, hd=None, hs=None, alpha=None, cap=None,
                 grid_d=(0.04, 0.05, 0.065, 0.08, 0.1, 0.12), grid_s=(0.12, 0.18, 0.27, 0.4),
                 grid_a=(0.0, 0.125, 0.25, 0.375, 0.5), nfold=5, seed=0, sol_jitter=0.5,
                 cv_full=False, n_val=6000, cv_ref=None, procs=None, pilot_procs=None, fast=True, ckpt=None):
        self.hd, self.hs, self.alpha, self.cap = hd, hs, alpha, cap
        self.grid_d, self.grid_s, self.grid_a = grid_d, grid_s, grid_a
        self.nfold, self.seed, self.sol_jitter = nfold, seed, sol_jitter
        self.cv_full, self.n_val, self.cv_ref = cv_full, n_val, cv_ref
        self.procs, self.pilot_procs, self.fast, self.ckpt = procs, pilot_procs, fast, ckpt

    def _pilot(self, D, S, hd, hs, ref=None):
        return _pilot_lf(D, S, hd, hs, self.sd_s, ref, self.fast, self_term=self.cv_full)

    def _widths(self, hd, hs, alpha, lf):
        return _widths_of(hd, hs, alpha, lf, self.sd_s, self.cap)

    def _select(self, D, S):
        """Held-out likelihood over the grid; returns the best (h_d, h_s, alpha)."""
        idx = np.random.default_rng(self.seed).permutation(len(D))
        ref = None
        if self.cv_full:
            chunks = [idx[f * self.n_val:(f + 1) * self.n_val] for f in range(self.nfold)]
            folds = [(np.setdiff1d(idx, c, assume_unique=True), c) for c in chunks]
            rest = idx[self.nfold * self.n_val:]
            ref = rest[:self.cv_ref] if self.cv_ref is not None else rest
        else:
            parts = np.array_split(idx, self.nfold)
            folds = [(np.concatenate(parts[:f] + parts[f + 1:]), parts[f]) for f in range(self.nfold)]
        alphas = self.grid_a if self.alpha is None else (self.alpha,)
        if ref is None:
            tasks = [(hd, hs, [f]) for hd in self.grid_d for hs in self.grid_s for f in range(len(folds))]
        else:
            tasks = [(hd, hs, list(range(len(folds)))) for hd in self.grid_d for hs in self.grid_s]
        args = (D, S, self.sd_s, self.cap, alphas, folds, ref, self.fast)
        done, path = {}, None
        if self.ckpt:
            os.makedirs(self.ckpt, exist_ok=True)
            # the key layout is kept so that existing checkpoints remain valid
            key = _digest(D, S, extra=repr((self.grid_d, self.grid_s, tuple(alphas), self.nfold, self.n_val,
                                             self.cv_full, self.cv_ref, self.seed, None,
                                             0.15, self.cap, self.fast, self.sd_s)))
            path = os.path.join(self.ckpt, "cv_%s.jsonl" % key)
            if os.path.exists(path):
                for line in open(path):
                    try:
                        rec = json.loads(line)
                        done[(rec["hd"], rec["hs"], tuple(rec["folds"]))] = [tuple(x) for x in rec["out"]]
                    except (ValueError, KeyError):
                        pass                         # a line cut short by an interruption
        todo = [t for t in tasks if (t[0], t[1], tuple(t[2])) not in done]

        def keep(r, t):
            done[(t[0], t[1], tuple(t[2]))] = r[2]
            if path:
                with open(path, "a") as fh:
                    fh.write(json.dumps(dict(hd=t[0], hs=t[1], folds=list(t[2]), out=r[2])) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
        if todo and self.procs and self.procs > 1:
            with Pool(self.procs, initializer=_cv_init, initargs=args) as p:
                for t, r in zip(todo, p.imap(_cv_task, todo, chunksize=1)):
                    keep(r, t)
        elif todo:
            _cv_init(*args)
            for t in todo:
                keep(_cv_task(t), t)
        scores = {}
        for t in tasks:
            for a, f, sc in done[(t[0], t[1], tuple(t[2]))]:
                scores.setdefault((t[0], t[1], a), {})[f] = sc
        self.cv_folds = {k: [v[f] for f in sorted(v)] for k, v in scores.items()}
        self.cv = {k: float(np.mean(v)) for k, v in self.cv_folds.items()}
        valid = [k for k in self.cv if np.isfinite(self.cv[k])]
        return max(valid, key=self.cv.get)

    def fit(self, df):
        D, S, ok = G.to_ds(df.lam_sc, df.beta_g, df.vg, df.sol)
        self.dropped = int((~ok).sum())
        D, S = D[ok], S[ok]
        self.sd_s = float(S.std())
        if self.hd is None:
            self.hd, self.hs, self.alpha = self._select(D, S)
        self.h = (self.hd, self.hs, self.alpha)
        self.D, self.S = D, S
        self.rows = np.flatnonzero(ok)          # catalogue position of every kernel
        self.sol = df.sol.to_numpy(float)[ok]
        pfile = None
        if self.ckpt:
            os.makedirs(self.ckpt, exist_ok=True)
            pfile = os.path.join(self.ckpt, "pilot_%s.npy" % _digest(
                D, S, np.zeros(0), extra=repr((self.hd, self.hs, self.cv_full, self.fast, self.sd_s))))
        if pfile and os.path.exists(pfile):
            lf = np.load(pfile)
        else:
            if self.pilot_procs and self.pilot_procs > 1:
                lf = _pilot_parallel(D, S, self.hd, self.hs, self.sd_s, self.pilot_procs, self.fast)
            else:
                lf = self._pilot(D, S, self.hd, self.hs)
            if pfile:
                _save_npy(pfile, lf)
        self.kap, self.sig = self._widths(self.hd, self.hs, self.alpha, lf)
        self.vg_lim = (float(df.vg.min()), float(df.vg.max()))
        return self

    def sample(self, n, rng, exclude=None):
        """n draws; exclude: catalogue positions (of the fitted DataFrame) whose
        kernels are left out -- the null of a candidate group without the group
        itself (leave-group-out). With exclude=None the draws are unchanged."""
        allowed = None
        if exclude is not None and len(exclude):
            rows = getattr(self, "rows", np.arange(len(self.D)))
            allowed = np.flatnonzero(~np.isin(rows, np.asarray(exclude)))
        parts, got, tried = [], 0, 0
        while got < n:
            m = int(1.05 * (n - got)) + 500
            j = (rng.integers(0, len(self.D), m) if allowed is None
                 else allowed[rng.integers(0, len(allowed), m)])
            d = vmf_sample(self.D[j], self.kap[j], rng)
            s = self.S[j] + self.sig[j] * rng.standard_normal(m)
            sol = (self.sol[j] + self.sol_jitter * rng.standard_normal(m)) % 360.0
            lam, beta, vg = G.from_ds(d, s, sol)
            ok = np.isfinite(vg) & (vg >= self.vg_lim[0]) & (vg <= self.vg_lim[1])
            el = G.geo_to_elements(lam[ok], beta[ok], vg[ok], sol[ok])
            df = pd.DataFrame(dict(lam_sc=lam[ok], beta_g=beta[ok], vg=vg[ok], sol=sol[ok],
                                   **{k: el[k] for k in G.ELEMENTS}))
            good = (df.e < 1) & (df.e > 0) & (df.q > 0) & df.q.notna()
            parts.append(df[good])
            got += int(good.sum())
            tried += m
        self.acceptance = got / tried
        return pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)
