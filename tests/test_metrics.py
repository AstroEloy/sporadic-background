"""Dissimilarity functions: invariances, the vector definition of Pi_21, and
agreement with WMPL (wmpl.Utils.Dcriteria, the version with the
Southworth-Hawkins sign rule) when WMPL_DIR points to a WMPL checkout."""
import importlib.util
import math
import os
import sys

import numpy as np
import pytest

from sporadic_bg import metrics as M


def _pairs(n=4000, seed=20261121):
    rng = np.random.default_rng(seed)
    def orbits():
        return np.column_stack([rng.uniform(0.05, 1.0, n), rng.uniform(0.02, 0.98, n),
                                np.degrees(np.arccos(rng.uniform(-1, 1, n))),
                                rng.uniform(0, 360, n), rng.uniform(0, 360, n)])
    return orbits(), orbits()


def _diag(f, a, b):
    return np.array([f(a[k:k + 1], b[k:k + 1])[0, 0] for k in range(len(a))])


@pytest.mark.parametrize("fname", ["D_SH", "D_H", "rho_1", "rho_2"])
def test_invariant_under_a_common_rotation_of_the_nodes(fname):
    a, b = _pairs()
    f = M.FUNCS[fname]
    base = _diag(f, a, b)
    for rot in (37.0, 180.0, 359.0):
        a2, b2 = a.copy(), b.copy()
        a2[:, 3] = (a2[:, 3] + rot) % 360
        b2[:, 3] = (b2[:, 3] + rot) % 360
        assert np.max(np.abs(_diag(f, a2, b2) - base)) < 1e-9


@pytest.mark.parametrize("fname", ["D_SH", "D_H"])
def test_node_written_with_an_extra_turn(fname):
    a, b = _pairs(500)
    f = M.FUNCS[fname]
    b2 = b.copy()
    b2[:, 3] -= 360.0
    assert np.max(np.abs(_diag(f, a, b2) - _diag(f, a, b))) < 1e-9


def test_worked_example_straddling_the_branch_cut():
    # one pair, nodes 359 and 1 deg; the same pair rotated to 179 and 181 deg
    a = np.array([[0.9, 0.7, 10.0, 359.0, 100.0]])
    b = np.array([[0.9, 0.7, 10.0, 1.0, 98.0]])
    a2, b2 = a.copy(), b.copy()
    a2[0, 3], b2[0, 3] = 179.0, 181.0
    assert abs(M.d_sh(a, b)[0, 0] - M.d_sh(a2, b2)[0, 0]) < 1e-12
    assert M.d_sh(a, b)[0, 0] < 0.01


def _pi_vector(i1, O1, w1, i2, O2, w2):
    """Pi_21 from the mutual node (Jopek & Bronikowska 2017), radians."""
    def h(i, O):
        return np.array([math.sin(i) * math.sin(O), -math.sin(i) * math.cos(O), math.cos(i)])

    def p(i, O, w):
        return np.array([math.cos(w) * math.cos(O) - math.cos(i) * math.sin(w) * math.sin(O),
                         math.cos(w) * math.sin(O) + math.cos(i) * math.sin(w) * math.cos(O),
                         math.sin(i) * math.sin(w)])
    h1, h2 = h(i1, O1), h(i2, O2)
    nv = np.cross(h1, h2)
    if np.linalg.norm(nv) < 1e-6:
        return None
    nv /= np.linalg.norm(nv)
    e1, e2 = p(i1, O1, w1), p(i2, O2, w2)
    a1 = math.atan2(np.dot(np.cross(nv, e1), h1), np.dot(nv, e1))
    a2 = math.atan2(np.dot(np.cross(nv, e2), h2), np.dot(nv, e2))
    return a1 - a2


def test_pi21_matches_the_vector_definition():
    a, b = _pairs(3000)
    q, e = 0.7, 0.6
    a[:, 0], b[:, 0], a[:, 1], b[:, 1] = q, q, e, e
    worst, straddle = 0.0, 0
    for k in range(len(a)):
        i1, O1, w1 = np.radians(a[k, 2:5])
        i2, O2, w2 = np.radians(b[k, 2:5])
        pv = _pi_vector(i1, O1, w1, i2, O2, w2)
        if pv is None:
            continue
        straddle += abs(a[k, 3] - b[k, 3]) > 180
        d = M.d_sh(a[k:k + 1], b[k:k + 1])[0, 0]
        cosI = math.cos(i1) * math.cos(i2) + math.sin(i1) * math.sin(i2) * math.cos(O2 - O1)
        inc = 2 * math.sin(math.acos(max(-1.0, min(1.0, cosI))) / 2)
        got = (d ** 2 - inc ** 2) / (4 * e ** 2)
        worst = max(worst, abs(got - math.sin(pv / 2) ** 2))
    assert straddle > 100
    assert worst < 1e-9


def _wmpl():
    root = os.environ.get("WMPL_DIR")
    if not root or not os.path.exists(os.path.join(root, "wmpl", "Utils", "Dcriteria.py")):
        pytest.skip("WMPL_DIR not set")
    # load Dcriteria.py and the constants module it imports, without the rest of
    # the wmpl package (whose __init__ pulls in plotting dependencies)
    import types
    for name in ("wmpl", "wmpl.Utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    if "wmpl.Utils.OrbitConstants" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "wmpl.Utils.OrbitConstants", os.path.join(root, "wmpl", "Utils", "OrbitConstants.py"))
        oc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(oc)
        sys.modules["wmpl.Utils.OrbitConstants"] = oc
    spec = importlib.util.spec_from_file_location("wmpl_dcrit", os.path.join(root, "wmpl", "Utils", "Dcriteria.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_agrees_with_wmpl():
    """10^5 pairs, the four element functions ."""
    W = _wmpl()
    a, b = _pairs(100000, seed=7)
    r = [np.radians(x) for x in (a[:, 2], a[:, 3], a[:, 4], b[:, 2], b[:, 3], b[:, 4])]
    args = (a[:, 0], a[:, 1], r[0], r[1], r[2], b[:, 0], b[:, 1], r[3], r[4], r[5])
    for name, ref in (("D_SH", W.calcDSH), ("D_H", W.calcDH), ("rho_1", getattr(W, "calcRho1", None)),
                      ("rho_2", getattr(W, "calcRho2", None))):
        if ref is None:
            continue
        mine = _diag(M.FUNCS[name], a, b)
        theirs = np.array([ref(*[x[k] for x in args]) for k in range(len(a))], float) if name.startswith("rho") \
            else np.asarray(ref(*args), float)
        # pairs with antiparallel planes to within 1e-6 deg have no mutual node; they never are neighbours
        ok = np.isfinite(theirs)
        assert np.max(np.abs(mine[ok] - theirs[ok])) < 1e-9, name


def test_d_n_formula_agrees_with_wmpl():
    """D_N: the same formula as wmpl's calcDN given the same encounter variables (here
    taken from wmpl's own Vg components; the package derives them from the elements
    with a circular Earth orbit, which is declared in metrics.py)."""
    W = _wmpl()
    rng = np.random.default_rng(11)
    n = 20000
    ra, dec = rng.uniform(0, 2 * np.pi, (2, n)), np.arcsin(rng.uniform(-1, 1, (2, n)))
    sol, vg = rng.uniform(0, 2 * np.pi, (2, n)), rng.uniform(11, 72, (2, n))

    def enc(k, j):
        x, y, z = W.calcVgComponents(ra[k, j], dec[k, j], sol[k, j], vg[k, j])
        U = vg[k, j] / W.SPEED_EARTH
        return [U, y / U, math.atan2(x, z), sol[k, j]]
    worst = 0.0
    for j in range(n):
        A, B = np.array([enc(0, j)]), np.array([enc(1, j)])
        ref = W.calcDN(ra[0, j], dec[0, j], sol[0, j], vg[0, j], ra[1, j], dec[1, j], sol[1, j], vg[1, j])
        worst = max(worst, abs(M.d_n(A, B)[0, 0] - ref))
    assert worst < 1e-9
