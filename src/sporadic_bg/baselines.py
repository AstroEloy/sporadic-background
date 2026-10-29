"""Generators the paper compares with, behind the same fit / sample interface.

SeedBased      each synthetic orbit is a catalogue orbit, drawn without
               replacement, whose geocentric radiant, speed and date are
               perturbed by a fraction of the mean measurement uncertainty
               (variance factors 0.5, 0.5, 0.001 on lam_sc, beta_g, v_g; a
               date sd of sqrt(0.1) x 0.02 deg), the speed then solved so that
               the eccentricity of the seed is restored. Representative of
               generators that build each orbit from a catalogue orbit.
ElementKDE     a Gaussian KDE in (q, e, i, node, w) with the bandwidth of Vida
               et al. (2017): variance h x mean(sigma)^2 with h = (0.01, 10,
               10, 10, 6), seeds drawn with replacement, draws outside the
               observed q and 1/a ranges rejected.
KDns           Vida et al.'s own code (GenMeteorSporadics), unmodified, on a
               CAMS training half; needs their repository (KDNS_DIR).
ShoberKDE      the geocentric KDE of Shober (2026, ApJ 1000, 254): a 6D
               Gaussian KDE in (U, atanh cos theta, cos phi, sin phi,
               cos lambda_sun, sin lambda_sun), the encounter variables of
               D_N, with a diagonal bandwidth and draws = data point (with
               replacement) + Gaussian noise. Bandwidth "silverman": the
               published scale -- the bandwidth vectors tabulated by Shober
               (2025, A&A 702, A36, Table 1, standard-score units) equal
               Silverman's rule 0.9 min(1, IQR/1.34) n^(-1/5); "isj": the
               improved Sheather-Jones selector named in the paper (Botev et
               al. 2010). The final visual rescaling of all widths described
               in the paper is not reproducible and is left out.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import fft, optimize

from . import geometry as G

GEO_COLS = ["lam_sc", "beta_g", "vg", "sol"]
ORB_COLS = ["q", "e", "i", "node", "w"]


class SeedBased:
    h = "seed-based"

    def __init__(self, bandwidth=None, e_bandwidth=0.0):
        self.hw = bandwidth or dict(lam_sc=0.5, beta_g=0.5, vg=0.001, sol=0.1)
        self.he = e_bandwidth

    def fit(self, df):
        self.pts = df[GEO_COLS].to_numpy(float)
        self.sig = np.array([df.slam.mean(), df.sbeta.mean(), df.svg.mean(), 0.02])
        self.lim = dict(vg=(df.vg.min(), df.vg.max()))
        self.e0 = df.e.to_numpy(float)
        self.se = df.se.mean()
        self.N = len(df)
        return self

    def _sample(self, n, rng):
        idx = (rng.permutation(len(self.pts))[:n] if n <= len(self.pts) else rng.integers(0, len(self.pts), n))
        h = np.array([self.hw[c] for c in GEO_COLS])
        d = self.pts[idx] + rng.normal(size=(len(idx), 4)) * self.sig * np.sqrt(h)
        lam = d[:, 0] % 360.0
        beta = np.clip(d[:, 1], -89.9, 89.9)
        sol = d[:, 3] % 360.0
        vg_seed = np.clip(d[:, 2], *self.lim["vg"])
        e_t = self.e0[idx]
        if self.he > 0:
            e_t = e_t + rng.normal(size=len(idx)) * self.se * np.sqrt(self.he)
        e_t = np.clip(e_t, 1e-4, 0.9999)
        vg, ok = G.solve_vg_for_e(lam, beta, sol, e_t, vg_seed)
        vg = np.clip(vg, *self.lim["vg"])
        el = G.geo_to_elements(lam, beta, vg, sol)
        out = pd.DataFrame(dict(lam_sc=lam, beta_g=beta, vg=vg, sol=sol,
                                **{k: el[k] for k in ("q", "e", "i", "w", "node", "a", "inva")}))
        good = (out.e < 1.0) & (out.e > 0) & (out.q > 0) & out.q.notna()
        return out[good].reset_index(drop=True)

    def sample(self, n, rng):
        """Without replacement up to the training size; a larger request is
        served in blocks of at most the training size."""
        if n <= self.N:
            return self._sample(n, rng)
        parts, left = [], n
        while left > 0:
            k = min(left, self.N)
            parts.append(self._sample(k, rng))
            left -= k
        return pd.concat(parts, ignore_index=True)


class ElementKDE:
    h = "element KDE"

    def __init__(self, bandwidth=None):
        self.hw = bandwidth or dict(q=0.01, e=10.0, i=10.0, node=10.0, w=6.0)

    def fit(self, df):
        self.pts = df[ORB_COLS].to_numpy(float)
        self.sig = np.array([df.sq.mean(), df.se.mean(), df.si.mean(), df.snode.mean(), df.sw.mean()])
        self.lim = dict(q=(df.q.min(), df.q.max()), inva=(df.inva.min(), df.inva.max()))
        return self

    def sample(self, n, rng):
        h = np.array([self.hw[c] for c in ORB_COLS])
        keep, need = [], n
        while need > 0:
            idx = rng.integers(0, len(self.pts), need * 2)
            d = self.pts[idx] + rng.normal(size=(len(idx), 5)) * self.sig * np.sqrt(h)
            q, e, i, O, w = d.T
            i = np.abs(i) % 360.0
            i = np.where(i > 180, 360 - i, i)
            inva = (1 - e) / np.clip(q, 1e-6, None)
            ok = ((q >= self.lim["q"][0]) & (q <= self.lim["q"][1]) & (e > 0.012) & (e < 1.0)
                  & (inva >= self.lim["inva"][0]) & (inva <= self.lim["inva"][1]))
            sel = np.column_stack([q, e, i, O % 360, w % 360])[ok]
            keep.append(sel)
            need -= len(sel)
        d = np.vstack(keep)[:n]
        return pd.DataFrame(d, columns=["q", "e", "i", "node", "w"]).assign(
            inva=lambda t: (1 - t.e) / t.q, a=lambda t: t.q / (1 - t.e))


class KDns:
    """Vida et al. (2017), their generateKDEOrbits, on the training half of
    a CAMS split. Their loader reads CAMS only; `rows` are the positions, in
    the loader's order, of the training orbits (scripts/compare.py computes
    them from the split)."""
    h = "KDns"

    def __init__(self, rows, kdns_dir=None):
        self.rows = rows
        self.dir = kdns_dir or os.environ.get("KDNS_DIR")

    def fit(self, df):
        import scipy.stats as st
        cwd = os.getcwd()
        os.chdir(self.dir)
        sys.path.insert(0, self.dir)

        class _SettableKDE(st.gaussian_kde):           # their code assigns the covariance (2017 scipy)
            @property
            def covariance(self):
                return self._cov_override

            @covariance.setter
            def covariance(self, v):
                self._cov_override = np.asarray(v, float)
                self._cho_cov_override = np.linalg.cholesky(self._cov_override).astype(np.float64)

            @property
            def inv_cov(self):
                return np.linalg.inv(self._cov_override)

            @inv_cov.setter
            def inv_cov(self, v):
                pass

            @property
            def cho_cov(self):
                return self._cho_cov_override

            @cho_cov.setter
            def cho_cov(self, v):
                self._cho_cov_override = v
        st.gaussian_kde = _SettableKDE
        import matplotlib
        matplotlib.use("Agg")
        import SporadicsGenerateSynthetic as V
        from LoadData import loadDataCAMS
        d = loadDataCAMS("CAMS-v2-2013.csv", 0, 360, 15.0, 0.1, shower_num=0).astype(np.float64)
        os.chdir(cwd)
        d = d[d[:, V.ECC_INDX] < 1.0]
        ids = np.ascontiguousarray(d[:, 8:13])
        _, idx = np.unique(ids.view(np.dtype((np.void, ids.dtype.itemsize * ids.shape[1]))), return_index=True)
        d = d[np.sort(idx)]
        dB = d[self.rows]
        assert np.allclose(np.sort(dB[:, V.ECC_INDX]), np.sort(df.e.to_numpy(float)), atol=1e-6)
        self.V, self.dB = V, dB
        self.std = [np.mean(dB[:, j]) for j in (V.Q_STD_INDX, V.NODE_STD_INDX, V.ECC_STD_INDX,
                                                V.PERI_STD_INDX, V.INCL_STD_INDX)]
        bw = 10
        self.M = np.array([[0.01, 0, 0, 0, 0], [0, bw, 0, 0, 0], [0, 0, bw, 0, 0], [0, 0, 0, 6, 0], [0, 0, 0, 0, bw]])
        return self

    def sample(self, n, rng):
        np.random.seed(int(rng.integers(2 ** 31)))
        q_std, n_std, e_std, w_std, i_std = self.std
        inv_a, q, e, peri, node, incl = self.V.generateKDEOrbits(self.dB, n, self.M, q_std, n_std, e_std,
                                                                 w_std, i_std, show_plots=False)
        return pd.DataFrame(dict(q=np.ravel(q), e=np.ravel(e), i=np.ravel(incl), node=np.ravel(node),
                                 w=np.ravel(peri), inva=np.ravel(inv_a)))


# ------------------------------------------------------------- Shober (2026)
V_EARTH = 29.78                   # km/s, U = v_g / V_EARTH


def isj_bandwidth(x, n_grid=2 ** 14):
    """Improved Sheather-Jones bandwidth of a 1D sample (Botev, Grotowski &
    Kroese 2010, Ann. Stat. 38, 2916), after their reference code."""
    x = np.asarray(x, float)
    n = len(x)
    lo, hi = x.min(), x.max()
    rng = hi - lo
    lo, hi = lo - rng / 10, hi + rng / 10
    R = hi - lo
    hist, _ = np.histogram(x, bins=n_grid, range=(lo, hi))
    a = fft.dct(hist / n, type=2)
    I = np.arange(1, n_grid, dtype=float) ** 2
    a2 = (a[1:] / 2) ** 2

    def fixed_point(t):
        ell = 7
        f = 2 * np.pi ** (2 * ell) * np.sum(I ** ell * a2 * np.exp(-I * np.pi ** 2 * t))
        for s in range(ell - 1, 1, -1):
            K0 = np.prod(np.arange(1, 2 * s, 2)) / np.sqrt(2 * np.pi)
            const = (1 + 0.5 ** (s + 0.5)) / 3
            time = (2 * const * K0 / n / f) ** (2 / (3 + 2 * s))
            f = 2 * np.pi ** (2 * s) * np.sum(I ** s * a2 * np.exp(-I * np.pi ** 2 * time))
        return t - (2 * n * np.sqrt(np.pi) * f) ** (-2 / 5)

    for top in (0.1, 0.2, 0.4, 0.8):
        try:
            return float(np.sqrt(optimize.brentq(fixed_point, 1e-12, top)) * R)
        except ValueError:
            continue
    raise RuntimeError("ISJ: no root")


def _axes(sol):
    """x radial (orthogonalised), y along the Earth's velocity, z = x cross y."""
    rhat, _, _, vel, _ = G.frame(sol)
    y = vel / np.linalg.norm(vel, axis=0)
    x = rhat - np.sum(rhat * y, 0) * y
    x /= np.linalg.norm(x, axis=0)
    return x, y, np.cross(x.T, y.T).T


def encounter(lam_sc, beta, vg, sol):
    """(U, cos theta, phi, lambda_sun) from the geocentric radiant, speed and date."""
    lam = np.radians((np.asarray(lam_sc, float) + np.asarray(sol, float)) % 360.0)
    b = np.radians(np.asarray(beta, float))
    g = -np.stack([np.cos(b) * np.cos(lam), np.cos(b) * np.sin(lam), np.sin(b)])
    x, y, z = _axes(np.asarray(sol, float))
    return (np.asarray(vg, float) / V_EARTH, np.sum(g * y, 0), np.arctan2(np.sum(g * x, 0), np.sum(g * z, 0)),
            np.radians(np.asarray(sol, float)))


def encounter_to_orbits(U, cos_th, phi, lam):
    sol = np.degrees(lam) % 360.0
    x, y, z = _axes(sol)
    sin_th = np.sqrt(np.clip(1 - cos_th ** 2, 0, None))
    g = sin_th * np.sin(phi) * x + cos_th * y + sin_th * np.cos(phi) * z
    rad = -g
    lam_r = np.degrees(np.arctan2(rad[1], rad[0])) % 360.0
    beta = np.degrees(np.arcsin(np.clip(rad[2], -1, 1)))
    vg = U * V_EARTH
    lam_sc = (lam_r - sol) % 360.0
    el = G.geo_to_elements(lam_sc, beta, vg, sol)
    df = pd.DataFrame(dict(lam_sc=lam_sc, beta_g=beta, vg=vg, sol=sol, **{k: el[k] for k in G.ELEMENTS}))
    df["inva"] = (1 - df.e) / df.q
    return df


def _encode(U, cos_th, phi, lam):
    c = np.clip(cos_th, -1 + 1e-9, 1 - 1e-9)
    return np.column_stack([U, np.arctanh(c), np.cos(phi), np.sin(phi), np.cos(lam), np.sin(lam)])


def _decode(X):
    return X[:, 0], np.tanh(X[:, 1]), np.arctan2(X[:, 3], X[:, 2]), np.arctan2(X[:, 5], X[:, 4])


def silverman_z(x):
    """Silverman's rule in standard-score units (the width relative to sd)."""
    z = (x - x.mean()) / x.std()
    iqr = np.subtract(*np.percentile(z, [75, 25]))
    return 0.9 * min(1.0, iqr / 1.34) * len(x) ** -0.2


class ShoberKDE:
    def __init__(self, bandwidth="silverman"):
        self.bandwidth = bandwidth
        self.h = "Shober (%s)" % bandwidth

    def fit(self, df):
        U, c, phi, lam = encounter(df.lam_sc, df.beta_g, df.vg, df.sol)
        self.X = _encode(U, c, phi, lam)
        if self.bandwidth == "silverman":
            self.bw = np.array([silverman_z(col) * col.std() for col in self.X.T])
        else:
            self.bw = np.array([isj_bandwidth(col) for col in self.X.T])
        return self

    def sample(self, n, rng):
        parts, got = [], 0
        while got < n:
            m = int(1.1 * (n - got)) + 100
            X = self.X[rng.integers(0, len(self.X), m)] + rng.standard_normal((m, 6)) * self.bw
            U, c, phi, lam = _decode(X)
            keep = U > 0
            df = encounter_to_orbits(U[keep], c[keep], phi[keep], lam[keep])
            df = df[(df.e < 1) & (df.e > 0) & (df.q > 0) & df.q.notna()]
            parts.append(df)
            got += len(df)
        return pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)


GENERATORS = {"seed-based": SeedBased, "element-kde": ElementKDE,
              "shober": lambda: ShoberKDE("silverman"), "shober-isj": lambda: ShoberKDE("isj")}
