"""Orbital dissimilarity functions.

v3.2: D_SH and D_H wrap the node difference (sign rule of Southworth &
Hawkins); v3.0 did not, which changed 25 % of random pairs.

  D_SH   Southworth & Hawkins (1963)
  D_H    Jopek (1993), as written in Galligan (2001) Eq. 9: D_SH with the
         perihelion term (dq / (q1 + q2))^2
  rho_1  Kholshevnikov et al. (2016) Eq. 11, with L = 1 au
  rho_2  ibid. Eq. 15
  D_N    Valsecchi et al. (1999), as written in Galligan (2001) Eqs. 10-16,
         all weights 1; a function of the encounter variables (U, cos theta,
         phi, lambda), computed from the elements at the node with the Earth
         circular at 1 au and unit speed (encounter_variables)

D_SH, D_H, rho_1 and rho_2 take (n, 5) and (m, 5) arrays of (q, e, i, node,
w) in au and degrees and return an (n, m) matrix; d_n takes (n, 4) and (m, 4)
arrays of encounter variables. cos P in the rho functions is the angle
between the Laplace-Runge-Lenz vectors (Kholshevnikov et al. Eq. 8), not the
Pi_21 of D_SH.
"""
from __future__ import annotations

import numpy as np


def _common(a, b):
    """Shared trigonometry: mutual inclination and the two pericentre angles."""
    q1, e1, i1, O1, w1 = (a[:, k][:, None] for k in range(5))
    q2, e2, i2, O2, w2 = (b[:, k][None, :] for k in range(5))
    ri1, ri2 = np.radians(i1), np.radians(i2)
    rw1, rw2 = np.radians(w1), np.radians(w2)
    # node difference wrapped to (-180, 180] deg. Pi_21 below uses sin(dO / 2), which
    # is not 360-periodic: without the wrap a pair whose nodes straddle 0/360 deg takes
    # the wrong arcsine branch (the sign rule of Southworth & Hawkins 1963; corrected
    # in v3.2, see tests/test_metrics.py)
    dO = np.radians((O1 - O2 + 180.0) % 360.0 - 180.0)
    c1, c2 = np.cos(ri1), np.cos(ri2)
    s1, s2 = np.sin(ri1), np.sin(ri2)

    cosI = c1 * c2 + s1 * s2 * np.cos(dO)
    I21 = np.arccos(np.clip(cosI, -1, 1))

    # Pi_21, measured from the mutual node (Southworth & Hawkins)
    half = np.cos((ri1 + ri2) / 2.0) * np.sin(dO / 2.0) / np.clip(
        np.cos(I21 / 2.0), 1e-12, None)
    pi21 = (rw1 - rw2) + 2.0 * np.arcsin(np.clip(half, -1, 1))

    # cos P, angle between Laplace-Runge-Lenz vectors (Kholshevnikov Eq. 8)
    cosP = (s1 * s2 * np.sin(rw1) * np.sin(rw2)
            + (np.cos(rw1) * np.cos(rw2)
               + c1 * c2 * np.sin(rw1) * np.sin(rw2)) * np.cos(dO)
            + (c2 * np.cos(rw1) * np.sin(rw2)
               - c1 * np.sin(rw1) * np.cos(rw2)) * np.sin(dO))
    cosP = np.clip(cosP, -1, 1)
    return q1, e1, q2, e2, cosI, I21, pi21, cosP


def d_sh(a, b):
    """Southworth & Hawkins (1963). Kept here so all four share one path."""
    q1, e1, q2, e2, cosI, I21, pi21, cosP = _common(a, b)
    return np.sqrt((e1 - e2) ** 2 + (q1 - q2) ** 2
                   + (2 * np.sin(I21 / 2.0)) ** 2
                   + (((e1 + e2) / 2.0) ** 2) * (2 * np.sin(pi21 / 2.0)) ** 2)


def d_h(a, b):
    """Jopek (1993), as written in Galligan (2001) Eq. 9."""
    q1, e1, q2, e2, cosI, I21, pi21, cosP = _common(a, b)
    dq = (q2 - q1) / np.clip(q1 + q2, 1e-12, None)
    return np.sqrt((e1 - e2) ** 2 + dq ** 2
                   + (2 * np.sin(I21 / 2.0)) ** 2
                   + (((e1 + e2) / 2.0) ** 2) * (2 * np.sin(pi21 / 2.0)) ** 2)


def rho_1(a, b, L=1.0):
    """Kholshevnikov et al. (2016) Eq. 11, L in au."""
    q1, e1, q2, e2, cosI, I21, pi21, cosP = _common(a, b)
    p1, p2 = q1 * (1.0 + e1), q2 * (1.0 + e2)
    t = (p1 + p2 - 2.0 * np.sqrt(p1 * p2) * cosI) / L \
        + (e1 ** 2 + e2 ** 2 - 2.0 * e1 * e2 * cosP)
    return np.sqrt(np.clip(t, 0.0, None))


def rho_2(a, b):
    """Kholshevnikov et al. (2016) Eq. 15. No arbitrary scale factor."""
    q1, e1, q2, e2, cosI, I21, pi21, cosP = _common(a, b)
    p1, p2 = q1 * (1.0 + e1), q2 * (1.0 + e2)
    t = ((1.0 + e1 ** 2) * p1 + (1.0 + e2 ** 2) * p2
         - 2.0 * np.sqrt(p1 * p2) * (cosI + e1 * e2 * cosP))
    return np.sqrt(np.clip(t, 0.0, None))


def r_node(q, e, w, ascending=True):
    """Heliocentric distance of the orbit's node, in au.

    A meteoroid can only be observed if a node sits at Earth's orbit, so
    r_node = 1 is the Earth-crossing condition. Valsecchi et al.'s D_N is
    built on the encounter geometry at that crossing and is therefore
    only defined where this holds; D_SH, D_H and the rho functions are
    defined for any pair of orbits, crossing or not.
    """
    p = q * (1.0 + e)
    s = 1.0 if ascending else -1.0
    return p / (1.0 + s * e * np.cos(np.radians(w)))


# ---------------------------------------------------------------- D_N
R = np.radians


def encounter_variables(q, e, i_deg, w_deg, node_deg, node_tol=0.05):
    """Return (U, cos_theta, phi, lambda) with angles in radians, and a mask."""
    q = np.asarray(q, float)
    e = np.asarray(e, float)
    i = R(np.asarray(i_deg, float))
    w = np.asarray(w_deg, float)
    nd = np.asarray(node_deg, float)

    a = q / (1.0 - e)
    h = np.sqrt(np.clip(a * (1.0 - e ** 2), 0.0, None))

    # the observed node is the one nearer Earth's orbit
    cw = np.cos(R(w))
    p = q * (1.0 + e)
    r_asc, r_desc = p / (1.0 + e * cw), p / (1.0 - e * cw)
    asc = np.abs(r_asc - 1.0) <= np.abs(r_desc - 1.0)
    r_node = np.where(asc, r_asc, r_desc)

    nu = R(np.where(asc, -w, 180.0 - w))

    # The radial component is taken from the energy AT r = 1, not from
    # e sin(nu)/h at the true node. The two differ by O(|r_node - 1|), and
    # taking the second breaks the identity U^2 = 3 - T by up to 0.1 in
    # cos theta, because the transverse part h/r is being evaluated at
    # r = 1 while the radial part is not. Valsecchi's formulation places
    # the encounter at 1 au, so both parts must be evaluated there.
    # vr^2 >= 0 is exactly the condition q <= 1 <= Q.
    vr2 = 2.0 - 1.0 / a - h ** 2
    crosses = vr2 >= 0.0
    Ux = np.sign(e * np.sin(nu)) * np.sqrt(np.clip(vr2, 0.0, None))
    Uy = h * np.cos(i) - 1.0
    Uz = np.where(asc, 1.0, -1.0) * h * np.sin(i)

    U = np.sqrt(Ux ** 2 + Uy ** 2 + Uz ** 2)
    cos_th = Uy / np.clip(U, 1e-12, None)
    phi = np.arctan2(Ux, Uz)
    lam = R((nd + np.where(asc, 0.0, 180.0)) % 360.0)

    ok = (np.isfinite(U) & (U > 1e-6) & (e < 1.0) & (a > 0) & crosses
          & np.isfinite(cos_th) & (np.abs(r_node - 1.0) < node_tol))
    return U, cos_th, phi, lam, ok


def d_n(A, B):
    """D_N between (n,4) and (m,4) arrays of (U, cos_theta, phi, lambda).

    Returns (n,m), with the same signature as the element functions.
    """
    U1, c1, p1, l1 = (A[:, k][:, None] for k in range(4))
    U2, c2, p2, l2 = (B[:, k][None, :] for k in range(4))

    dp, dl = p2 - p1, l2 - l1
    xi_A = (2.0 * np.sin(dp / 2.0)) ** 2 + (2.0 * np.sin(dl / 2.0)) ** 2
    xi_B = ((2.0 * np.sin((np.pi + dp) / 2.0)) ** 2
            + (2.0 * np.sin((np.pi + dl) / 2.0)) ** 2)

    return np.sqrt((U2 - U1) ** 2 + (c2 - c1) ** 2
                   + np.minimum(xi_A, xi_B))


FUNCS = {"D_SH": d_sh, "D_H": d_h, "rho_1": rho_1, "rho_2": rho_2, "D_N": d_n}
