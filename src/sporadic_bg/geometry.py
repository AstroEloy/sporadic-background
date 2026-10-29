"""Geometry of an encounter with the Earth.

An observed meteoroid was at the Earth when it was seen. Its heliocentric
velocity there,

    V = v_g * u + V_Earth(lambda_sun),

with u the direction of motion (opposite to the geocentric radiant), fixes
the orbit together with the Earth's position. The generator works with V in
the local frame of radial, transverse and normal unit vectors, split into a
direction on the unit sphere and an energy

    d = V / |V|,     s = logit(|V|^2 / V_esc^2) = ln(2a/r - 1),

so every (d, s, lambda_sun) is a bound orbit that crosses the Earth's orbit.

The Earth's orbit is an ellipse (e = 0.0167086, longitude of perihelion
102.94719 deg); treating it as a circle biases q by up to 0.017 au.
"""
from __future__ import annotations

import numpy as np

GM_SUN = 1.32712440018e11          # km^3 s^-2
AU = 1.495978707e8                 # km
PERIHELION_LON_EARTH = 102.94719   # deg
ECC_EARTH = 0.0167086
ELEMENTS = ("q", "e", "i", "w", "node", "a", "inva")


def earth_state(sol_lon_deg):
    """Earth's heliocentric position (au), velocity (km/s) and distance (au)
    at a solar longitude (deg); the Earth is at heliocentric longitude
    lambda_sun + 180."""
    L = np.radians(np.asarray(sol_lon_deg, float) + 180.0)
    nu = L - np.radians(PERIHELION_LON_EARTH)
    e = ECC_EARTH
    p = 1.0 - e ** 2
    r = p / (1.0 + e * np.cos(nu))
    pos = np.stack([r * np.cos(L), r * np.sin(L), np.zeros_like(r)])
    h = np.sqrt(GM_SUN * p * AU)
    vr = GM_SUN / h * e * np.sin(nu)
    vt = h / (r * AU)
    rad = np.stack([np.cos(L), np.sin(L), np.zeros_like(L)])
    tan = np.stack([-np.sin(L), np.cos(L), np.zeros_like(L)])
    vel = vr * rad + vt * tan
    return pos, vel, r


def frame(sol):
    """Radial, transverse and normal unit vectors at the Earth, the Earth's
    velocity (km/s) and the solar escape speed there (km/s)."""
    pos, vel, r = earth_state(sol)
    rhat = pos / np.linalg.norm(pos, axis=0)
    nhat = np.zeros_like(rhat)
    nhat[2] = 1.0
    that = np.cross(nhat.T, rhat.T).T
    vesc = np.sqrt(2.0 * GM_SUN / (r * AU))
    return rhat, that, nhat, vel, vesc


def geo_to_elements(lam_sun_centred, beta_g, v_g, sol_lon):
    """(Sun-centred radiant longitude, latitude, geocentric speed, solar
    longitude) -> orbital elements. v_g is the speed outside the Earth's
    sphere of influence (no zenith-attraction correction is applied)."""
    lam_sc = np.asarray(lam_sun_centred, float)
    beta = np.radians(np.asarray(beta_g, float))
    vg = np.asarray(v_g, float)
    sol = np.asarray(sol_lon, float)

    lam = np.radians((lam_sc + sol) % 360.0)
    vhat = -np.stack([np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam), np.sin(beta)])
    pos, vel_e, r_e = earth_state(sol)
    v = vg * vhat + vel_e
    rvec = pos * AU

    rmag = np.linalg.norm(rvec, axis=0)
    vmag = np.linalg.norm(v, axis=0)
    hvec = np.cross(rvec.T, v.T).T
    hmag = np.linalg.norm(hvec, axis=0)

    energy = vmag ** 2 / 2.0 - GM_SUN / rmag
    a = -GM_SUN / (2.0 * energy) / AU
    evec = np.cross(v.T, hvec.T).T / GM_SUN - rvec / rmag
    ecc = np.linalg.norm(evec, axis=0)
    q = a * (1.0 - ecc)

    inc = np.degrees(np.arccos(np.clip(hvec[2] / hmag, -1, 1)))
    nvec = np.stack([-hvec[1], hvec[0], np.zeros_like(hvec[0])])
    nmag = np.linalg.norm(nvec, axis=0)
    node = np.degrees(np.arctan2(nvec[1], nvec[0])) % 360.0
    cosw = np.sum(nvec * evec, axis=0) / np.clip(nmag * ecc, 1e-12, None)
    w = np.degrees(np.arccos(np.clip(cosw, -1, 1)))
    w = np.where(evec[2] < 0, 360.0 - w, w) % 360.0
    return dict(q=q, e=ecc, i=inc, w=w, node=node, a=a, inva=1.0 / a, r_earth=r_e)


def solve_vg_for_e(lam_sun_centred, beta_g, sol_lon, e_target, v_g_start, n_iter=40, tol=1e-9):
    """Geocentric speed giving a prescribed eccentricity with the radiant held
    fixed (Newton from the starting speed; falls back to it where it fails).
    Used by the seed-based comparison generator."""
    v = np.array(v_g_start, float).copy()
    tgt = np.asarray(e_target, float)

    def ecc(vv):
        return geo_to_elements(lam_sun_centred, beta_g, vv, sol_lon)["e"]

    for _ in range(n_iter):
        f = ecc(v) - tgt
        if np.all(np.abs(f) < tol):
            break
        dv = np.maximum(1e-4, 1e-4 * v)
        slope = (ecc(v + dv) - tgt - f) / dv
        slope = np.where(np.abs(slope) < 1e-10, np.nan, slope)
        step = np.clip(f / slope, -5.0, 5.0)
        v = np.clip(np.where(np.isfinite(step), v - step, v), 0.5, 90.0)
    resid = np.abs(ecc(v) - tgt)
    bad = ~np.isfinite(v) | (resid > 1e-4)
    if np.any(bad):
        v[bad] = np.asarray(v_g_start, float)[bad]
    return v, ~bad


def to_ds(lam_sc, beta, vg, sol):
    """Direction d (n, 3) and energy s of the heliocentric velocity at the
    Earth, and a mask of the bound orbits."""
    lam = np.radians((np.asarray(lam_sc, float) + np.asarray(sol, float)) % 360.0)
    b = np.radians(np.asarray(beta, float))
    vhat = -np.stack([np.cos(b) * np.cos(lam), np.cos(b) * np.sin(lam), np.sin(b)])
    rhat, that, nhat, vel, vesc = frame(sol)
    V = np.asarray(vg, float) * vhat + vel
    comp = np.stack([np.sum(V * x, 0) for x in (rhat, that, nhat)])
    sp = np.linalg.norm(comp, axis=0)
    rho2 = (sp / vesc) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.log(rho2 / (1.0 - rho2))
    ok = (rho2 < 1.0) & np.isfinite(s)
    return (comp / sp).T, s, ok


def from_ds(d, s, sol):
    """Inverse of to_ds: Sun-centred radiant longitude, latitude (deg) and
    geocentric speed (km/s)."""
    rhat, that, nhat, vel, vesc = frame(sol)
    sp = np.sqrt(1.0 / (1.0 + np.exp(-s))) * vesc
    V = sp * (d[:, 0] * rhat + d[:, 1] * that + d[:, 2] * nhat)
    g = V - vel
    vg = np.linalg.norm(g, axis=0)
    rad = -g / vg
    lam = np.degrees(np.arctan2(rad[1], rad[0])) % 360.0
    beta = np.degrees(np.arcsin(np.clip(rad[2], -1, 1)))
    return (lam - np.asarray(sol, float)) % 360.0, beta, vg
