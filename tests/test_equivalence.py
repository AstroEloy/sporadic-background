"""Equivalence with the original research code, number by number.

Needs SPORADIC_ORIG_CODE (and the data variables named in each test)."""
import os

import pytest

# These tests pin the generator of the paper's first version (v3.0, commit e892c8a) to the
# research code bit by bit. v3.2 corrects D_SH, the duplicate criterion, the full-size pilot,
# the raking pool and the number of internal repetitions, so the equality no longer holds;
# check out e892c8a to run them.
pytestmark = pytest.mark.skip(reason="v3.0 equivalence (commit e892c8a); v3.2 changes the numbers")

import numpy as np
import pandas as pd
import pytest

from conftest import path
from sporadic_bg import calibration as CB
from sporadic_bg import catalogues as CAT
from sporadic_bg import density as DEN
from sporadic_bg import geometry as G
from sporadic_bg import metrics as M


def _cams():
    return pd.read_csv(path("SPORADIC_CAMS"))


def test_geometry_matches(orig):
    geo = orig("mstream.geo")
    d = _cams()
    a = G.geo_to_elements(d.lam_sc, d.beta_g, d.vg, d.sol)
    b = geo.geo_to_elements(d.lam_sc, d.beta_g, d.vg, d.sol)
    for k in ("q", "e", "i", "node", "w", "inva"):
        assert np.array_equal(a[k], b[k]), k
    GS = orig("geosphere")
    Da, Sa, oka = G.to_ds(d.lam_sc, d.beta_g, d.vg, d.sol)
    Db, Sb, okb = GS.to_ds(d.lam_sc, d.beta_g, d.vg, d.sol)
    assert np.array_equal(Da, Db, equal_nan=True) and np.array_equal(Sa, Sb, equal_nan=True)
    assert np.array_equal(oka, okb)


def test_metrics_match(orig):
    mm = orig("mstream.metrics")
    dn = orig("mstream.dn")
    d = _cams().sample(400, random_state=3)
    X = d[["q", "e", "i", "node", "w"]].to_numpy()
    for f in ("D_SH", "D_H", "rho_1", "rho_2"):
        assert np.array_equal(M.FUNCS[f](X, X), mm.FUNCS[f](X, X)), f
    Ea = M.encounter_variables(d.q, d.e, d.i, d.w, d.node)
    Eb = dn.encounter_variables(d.q, d.e, d.i, d.w, d.node)
    for x, y in zip(Ea, Eb):
        assert np.array_equal(x, y)
    A = np.column_stack(Ea[:4])[Ea[4]]
    assert np.array_equal(M.d_n(A, A), dn.d_n(A, A))


def test_density_sampling_matches(orig):
    """Fixed widths: the same pilot, widths and draws, bit for bit."""
    GS = orig("geosphere")
    d = _cams().iloc[:3000]
    a = DEN.SphereKDE(hd=0.08, hs=0.18, alpha=0.25, fast=True, sol_jitter=0.5).fit(d)
    b = GS.SphereKDE(hd=0.08, hs=0.18, alpha=0.25, fast=True, sol_jitter=0.5).fit(d)
    assert np.array_equal(a.kap, b.kap) and np.array_equal(a.sig, b.sig)
    Sa = a.sample(5000, np.random.default_rng(7))
    Sb = b.sample(5000, np.random.default_rng(7))
    cols = ["lam_sc", "beta_g", "vg", "sol", "q", "e", "i", "node", "w", "inva"]
    assert np.array_equal(Sa[cols].to_numpy(), Sb[cols].to_numpy())


def test_cross_validation_matches(orig):
    """The held-out likelihood of every grid point and the chosen widths."""
    GS = orig("geosphere")
    d = _cams().iloc[:2500]
    grid = dict(nfold=5, grid_d=(0.065, 0.1), grid_s=(0.18, 0.27), grid_a=(0.0, 0.25, 0.5))
    a = DEN.SphereKDE(alpha=None, fast=True, sol_jitter=0.5, **grid).fit(d)
    b = GS.SphereKDE(alpha=None, fast=True, sol_jitter=0.5, **grid).fit(d)
    assert a.cv == b.cv
    assert (a.hd, a.hs, a.alpha) == (b.hd, b.hs, b.alpha)


def test_raking_matches(orig):
    GS, CBo = orig("geosphere"), orig("calibra")
    d = _cams().iloc[:3000]
    a = CB.Raked(lambda: DEN.SphereKDE(hd=0.08, hs=0.18, alpha=0.25, fast=True, sol_jitter=0.5)).fit(d)
    b = CBo.Raked(lambda: GS.SphereKDE(hd=0.08, hs=0.18, alpha=0.25, fast=True, sol_jitter=0.5)).fit(d)
    Sa, Sb = a.sample(2000, np.random.default_rng(11)), b.sample(2000, np.random.default_rng(11))
    cols = ["q", "e", "i", "node", "w", "vg", "inva"]
    assert np.array_equal(Sa[cols].to_numpy(), Sb[cols].to_numpy())


def test_clean_cams_reproduces_the_sample():
    raw = path("SPORADIC_CAMS_RAW")
    ref = _cams()
    d = CAT.clean_cams(raw)
    assert len(d) == 58029
    for c in ("q", "e", "i", "node", "w", "vg", "sol", "lam_sc", "beta_g", "svg", "slam", "sbeta"):
        assert np.allclose(d[c].to_numpy(float), ref[c].to_numpy(float), rtol=0, atol=1e-12), c


def test_dedup_gmn2023():
    g = CAT.standardise_gmn(pd.read_csv(path("SPORADIC_GMN2023")))
    assert len(g) == 263154
    out, gone = CAT.dedup(g)
    assert len(gone) == 2304 and len(out) == 260850
