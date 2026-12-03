"""Twin linking with the four conditions and its chance rate, the cap flag,
the raking pool, N_INT and the choice of tau (TAU / TAU_LARGE)."""
import functools
import warnings

import numpy as np
import pandas as pd
import pytest

from sporadic_bg import calibration as CB
from sporadic_bg import catalogues as CAT
from sporadic_bg import generator as GEN
from sporadic_bg.density import SphereKDE

from test_core import _fake_catalogue


def _point(t, lam=100.0, bet=10.0, vg=30.0, lat=45.0, lon=10.0, ht=100.0):
    return dict(t=t, lam_sc=lam, beta_g=bet, vg=vg, latb=lat, lonb=lon, htb=ht)


def _km_to_deg(km):
    return np.degrees(km / (CAT.R_EARTH + 100.0))


def test_twin_pairs_need_all_four_conditions():
    rows = [_point(0.0), _point(1.5),                                   # twins
            _point(100.0), _point(103.0),                               # 3 s apart
            _point(200.0), _point(200.5, lat=45.0 + _km_to_deg(20)),    # 20 km apart
            _point(300.0), _point(300.5, bet=14.0),                     # radiants 4 deg apart
            _point(400.0), _point(400.5, vg=34.0)]                      # v_g 12.5 % of their mean apart
    a, b = CAT.twin_pairs(pd.DataFrame(rows))
    assert sorted(zip(a.tolist(), b.tolist())) == [(0, 1)]


def test_twins_are_linked_transitively():
    d = pd.DataFrame([_point(0.0), _point(1.5), _point(3.0)])           # 0-2 are 3 s apart, linked through 1
    a, b = CAT.twin_pairs(d)
    assert len(set(CAT._groups(len(d), a, b))) == 1


def test_chance_pairs_use_the_same_window_as_the_real_test():
    """With the list shifted by 1000 s, a coincidence at 1000-1002 s is counted
    once, as a real pair within 0-2 s is (the build reports of the first run
    used a two-sided window, which doubles the chance rate)."""
    d = pd.DataFrame([_point(0.0), _point(1001.0), _point(5000.0), _point(5998.5),
                      _point(9000.0), _point(10003.0)])
    a, b = CAT.twin_pairs(d, off=1000.0)
    assert sorted(zip(a.tolist(), b.tolist())) == [(0, 1)]
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 3e6, 4000))                              # Poisson times, identical meteors otherwise
    d = pd.DataFrame([_point(x) for x in t])
    real = len(CAT.twin_pairs(d)[0])
    chance = len(CAT.twin_pairs(d, off=1000.0)[0])
    assert real > 0 and 0.6 < chance / real < 1.6


def test_shower_groups_leave_and_the_best_solution_is_kept():
    base = dict(lam_sc=100.0, bet_g=10.0, vg=30.0, latb=45.0, lonb=10.0, htb=100.0, e=0.5, vg_sig=0.5)
    rows = [dict(base, id="a1", beg_utc="2023-01-01 00:00:00.0", iau_no=-1, nstat=2, qc=20.0),
            dict(base, id="a2", beg_utc="2023-01-01 00:00:01.0", iau_no=-1, nstat=4, qc=18.0),   # kept
            dict(base, id="a3", beg_utc="2023-01-01 00:00:01.5", iau_no=-1, nstat=4, qc=16.0),
            dict(base, id="b1", beg_utc="2023-01-01 01:00:00.0", iau_no=-1, nstat=3, qc=30.0),
            dict(base, id="b2", beg_utc="2023-01-01 01:00:01.0", iau_no=7, nstat=2, qc=20.0),    # shower group
            dict(base, id="c1", beg_utc="2023-01-01 02:00:00.0", iau_no=-1, nstat=2, qc=20.0)]  # alone, kept
    d = pd.DataFrame(rows)
    keep, rep = CAT.sporadic_after_twins(d)
    assert d.id.to_numpy()[keep].tolist() == ["a2", "c1"]
    assert rep["removed_as_duplicates"] == 2 and rep["removed_as_twins_of_shower_trajectories"] == 1


def test_raking_pool_has_a_minimum():
    d = _fake_catalogue(3000, seed=5)
    d["inva"] = (1 - d.e) / d.q
    m = CB.Raked(lambda: SphereKDE(hd=0.08, hs=0.18, alpha=0.25)).fit(d)
    m.sample(500, np.random.default_rng(2))
    assert CB.MIN_POOL >= 200000 and m.diag[-1]["pool"] == CB.MIN_POOL


def test_constants_of_v32():
    assert GEN.N_INT == 10 and GEN.TAU == 0.90 and GEN.TAU_LARGE == 0.92 and GEN.LARGE == 60000


class _Stub(GEN.SporadicBackground):
    """The generator with a fixed cheap density and a given internal memorisation."""

    def __init__(self, mem, **kw):
        super().__init__(**kw)
        self.mem = mem

    def _kde(self, large, **fixed):
        w = dict(hd=0.08, hs=0.18, alpha=0.25)
        w.update(fixed)
        return functools.partial(SphereKDE, fast=True, **w)

    def _internal_memorisation(self, df, large, **widths):
        return self.mem, [self.mem]


@pytest.fixture
def small_catalogue():
    d = _fake_catalogue(2000, seed=6)
    d["inva"] = (1 - d.e) / d.q
    return d


def test_tau_large_applies_above_large(monkeypatch, small_catalogue):
    """0.91 passes tau = 0.90 at once; above LARGE (tau = 0.92) the widths grow
    to the cap, which is flagged (E5)."""
    assert len(small_catalogue) > 100
    g = _Stub(0.91, procs=1).fit(small_catalogue)
    assert len(g.path) == 1 and not g.capped
    monkeypatch.setattr(GEN, "LARGE", 100)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = _Stub(0.91, procs=1).fit(small_catalogue)
    assert g.capped and g.path[-1]["factor"] <= GEN.MAX_FACTOR + 1e-9
    assert any("below tau" in str(x.message) for x in w)
    assert g.summary()["capped"] is True
