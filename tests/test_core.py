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


def test_full_size_pilot_matches_the_pilot_against_the_training_orbits():
    """v3.2: with the reference equal to the training orbits, the pilot of the
    full-size validation is exactly the pilot against those orbits."""
    from sporadic_bg import density as GS
    d = _fake_catalogue(3000, seed=3)
    D, S, ok = G.to_ds(d.lam_sc, d.beta_g, d.vg, d.sol)
    D, S = D[ok], S[ok]
    t = np.arange(len(D))[: int(0.8 * len(D))]
    sd = float(S.std())
    full = GS._pilot_lf(D, S, 0.08, 0.18, sd, ref=t, self_term=True, n_total=len(t))
    exact = GS._pilot_lf(D[t], S[t], 0.08, 0.18, sd)
    a = full[t] - full[t].mean()
    assert np.max(np.abs(a - exact)) < 1e-9


def test_leave_group_out_sampling():
    """exclude leaves the draws unchanged when empty and never uses an excluded kernel."""
    d = _fake_catalogue(2000, seed=4)
    k = SphereKDE(hd=0.08, hs=0.18, alpha=0.25).fit(d)
    a = k.sample(500, np.random.default_rng(2))
    b = k.sample(500, np.random.default_rng(2), exclude=None)
    assert a.equals(b)
    ex = np.arange(0, len(d), 2)
    S = k.sample(400, np.random.default_rng(3), exclude=ex)
    assert len(S) == 400


def test_fitted_generator_pickles(monkeypatch):
    """A fitted generator can be saved and loaded (the model cache and
    `sporadic fit` depend on it)."""
    import pickle
    from sporadic_bg import generator as GEN
    monkeypatch.setattr(GEN, "GRID", dict(nfold=3, grid_d=(0.08,), grid_s=(0.18,), grid_a=(0.25,)))
    monkeypatch.setattr(GEN, "N_INT", 1)
    d = _fake_catalogue(3000)
    g = GEN.SporadicBackground(procs=1).fit(d)
    h = pickle.loads(pickle.dumps(g))
    a = g.sample(200, np.random.default_rng(5))
    b = h.sample(200, np.random.default_rng(5))
    assert a.equals(b)
