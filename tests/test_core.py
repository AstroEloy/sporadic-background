"""Self-contained checks that need no data."""
import numpy as np
import pandas as pd

from sporadic_bg import geometry as G
from sporadic_bg import metrics as M
from sporadic_bg import validation as V
from sporadic_bg.density import SphereKDE


def _fake_catalogue(n, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(dict(lam_sc=rng.uniform(0, 360, n), beta_g=rng.uniform(-60, 60, n),
                          vg=rng.uniform(15, 60, n), sol=rng.uniform(0, 360, n)))
    el = G.geo_to_elements(d.lam_sc, d.beta_g, d.vg, d.sol)
    for k in G.ELEMENTS:
        d[k] = el[k]
    return d[(d.e < 1) & (d.q > 0)].reset_index(drop=True)


def test_round_trip():
    d = _fake_catalogue(2000)
    D, S, ok = G.to_ds(d.lam_sc, d.beta_g, d.vg, d.sol)
    lam, beta, vg = G.from_ds(D[ok], S[ok], d.sol.to_numpy()[ok])
    assert np.max(np.abs(((lam - d.lam_sc.to_numpy()[ok] + 180) % 360) - 180)) < 1e-8
    assert np.max(np.abs(beta - d.beta_g.to_numpy()[ok])) < 1e-8
    assert np.max(np.abs(vg - d.vg.to_numpy()[ok])) < 1e-9


def test_every_synthetic_orbit_crosses_the_earth():
    d = _fake_catalogue(1500)
    S = SphereKDE(hd=0.08, hs=0.18, alpha=0.25).fit(d).sample(3000, np.random.default_rng(1))
    assert V.nodal(S)["f05"] == 1.0


def test_metrics_are_symmetric_and_zero_on_the_diagonal():
    d = _fake_catalogue(300)
    X = d[["q", "e", "i", "node", "w"]].to_numpy()
    for f in ("D_SH", "D_H", "rho_1", "rho_2"):
        D = M.FUNCS[f](X, X)
        assert np.allclose(D, D.T, atol=1e-7) and np.allclose(np.diag(D), 0, atol=1e-6)


def test_seed_keys():
    assert V.seed("cams k0", "S") == V.seed("cams k0", "S") != V.seed("cams k1", "S")
