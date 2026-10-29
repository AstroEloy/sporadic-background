"""Sporadic catalogues: CAMS v2 and the Global Meteor Network (GMN).

Every catalogue is returned with the same columns:

    id, lam_sc, beta_g, vg, sol, q, e, i, node, w, inva
    (+ uncertainties slam, sbeta, svg, sq, se, si, snode, sw where available,
     and for GMN beg_utc, nstat, qc, needed to find duplicate trajectories)

CAMS v2 (Jenniskens et al. 2016). The sporadic sample of Vida et al. (2017),
rebuilt with their loader's rules: convergence angle Qc >= 15 deg, sigma_vg <
0.1 vg, no shower association (code 0), then e < 1, then rows whose
(a, q, e, i, node) repeat an earlier row's dropped -- 58 029 orbits from
CAMS-v2-2013.csv. In the paper the rows are in a fixed random order
(np.random.default_rng(0).permutation), which the cross-fitting splits refer
to; clean_cams(..., canonical_order=True) returns that order.

GMN (Vida et al. 2021). Sporadic meteors from a trajectory summary file
(yearly, monthly or the multi-year file): no IAU shower (code -1), Qc >= 15
deg, e < 1, at least two stations, then sigma_vg > 0 (solutions with
sigma_vg = 0 are not true solutions).

Duplicate trajectories. GMN summaries contain the same meteor solved twice
or more from different station sets. Twins: begin times within 2 s,
Sun-centred radiants within 3 deg and v_g within 10 %; each group of twins
keeps the solution with most stations, then the largest Qc. Chance
coincidences at these tolerances occur at a rate of ~3e-5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

STANDARD = ["id", "lam_sc", "beta_g", "vg", "sol", "q", "e", "i", "node", "w", "inva"]

# ------------------------------------------------------------------ CAMS
# 0-based columns of CAMS-v2-2013.csv (as read by Vida et al.'s LoadData.py)
CAMS_COL = dict(id=0, date=2, shower=37, vg=45, svg=46, lam_g=47, slam=48, beta_g=49, sbeta=50, sol=57,
                q=59, sq=60, a=63, e=64, se=65, i=66, si=67, w=68, sw=69, node=70, snode=71, qc=28)


def clean_cams(path, canonical_order=True, q_thresh=15.0, vg_err_frac=0.1):
    """The CAMS v2 sporadic sample (58 029 orbits from CAMS-v2-2013.csv)."""
    rows = []
    with open(path) as fh:
        lines = fh.readlines()[6:]
    for line in lines:
        p = line.split(",")
        if p[0] == "" or p[1] == "":
            continue
        sol = float(p[CAMS_COL["sol"]])
        if not sol > 0:                  # the loader's solar-longitude window (0, 360]
            continue
        if p[CAMS_COL["date"]] == "":
            continue
        if int(p[CAMS_COL["shower"]]) != 0:
            continue
        vg, svg = float(p[CAMS_COL["vg"]]), float(p[CAMS_COL["svg"]])
        if svg >= vg * vg_err_frac:
            continue
        if float(p[CAMS_COL["qc"]]) < q_thresh:
            continue
        rows.append({k: p[c] for k, c in CAMS_COL.items() if k not in ("date", "shower")})
    d = pd.DataFrame(rows)
    for c in d.columns:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d.e < 1.0]
    d = d.loc[~d[["a", "q", "e", "i", "node"]].duplicated(keep="first")].reset_index(drop=True)
    out = pd.DataFrame(dict(
        id=d.id.astype(np.int64), q=d.q, e=d.e, i=d.i % 360, node=d.node % 360, w=d.w % 360, a=d.a,
        inva=1.0 / d.a, vg=d.vg, lam_g=d.lam_g % 360, beta_g=np.clip(d.beta_g, -90, 90), sol=d.sol % 360,
        sq=d.sq, se=d.se, si=d.si, snode=d.snode, sw=d.sw, svg=d.svg, slam=d.slam, sbeta=d.sbeta))
    out["lam_sc"] = (out.lam_g - out.sol) % 360.0
    out = out.dropna(subset=["lam_g", "beta_g", "vg", "sol", "q", "e", "i", "w", "node"]).reset_index(drop=True)
    if canonical_order:
        out = out.iloc[np.random.default_rng(0).permutation(len(out))].reset_index(drop=True)
    return out


# ------------------------------------------------------------------- GMN
# 0-based columns of a GMN trajectory summary (header line 3)
GMN_COL = dict(id=0, beg_utc=2, iau_no=3, sol=5, lam_g=11, lam_g_sig=12, bet_g=13, bet_g_sig=14, vg=15,
               vg_sig=16, a=23, e=25, e_sig=26, i=27, i_sig=28, peri=29, peri_sig=30, node=31, node_sig=32,
               q=37, q_sig=38, peakmag=76, qc=80, fiterr=81, nstat=84)
RENAME = {"bet_g": "beta_g", "peri": "w", "lam_g_sig": "slam", "bet_g_sig": "sbeta", "vg_sig": "svg",
          "q_sig": "sq", "e_sig": "se", "i_sig": "si", "node_sig": "snode", "peri_sig": "sw"}


def read_gmn_summary(path, years=None):
    """Rows of a GMN trajectory summary; years: keep only ids starting with
    one of these (e.g. {"2024"})."""
    years = {str(y) for y in years} if years else None
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or len(line) < 20:
                continue
            if years is not None and line[:4] not in years:
                continue
            p = line.split(";")
            if len(p) <= max(GMN_COL.values()):
                continue
            rows.append([p[k].strip() for k in GMN_COL.values()])
    d = pd.DataFrame(rows, columns=list(GMN_COL))
    for c in d.columns:
        if c not in ("id", "beg_utc"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["sol", "lam_g", "bet_g", "vg", "q", "e"])
    d["lam_sc"] = (d.lam_g - d.sol) % 360.0
    return d.reset_index(drop=True)


def gmn_cuts(d):
    """Sporadic, Qc >= 15 deg, e < 1, at least two stations."""
    return d[(d.iau_no == -1) & (d.qc >= 15) & (d.e < 1) & (d.nstat >= 2)].reset_index(drop=True)


def standardise_gmn(d):
    """Pipeline columns from the GMN ones, inva = (1-e)/q, angles in range,
    and the sigma_vg > 0 cut."""
    d = d.rename(columns=RENAME).copy()
    d["inva"] = (1.0 - d["e"]) / d["q"]
    for c in ("lam_sc", "sol", "node", "w"):
        d[c] = d[c] % 360.0
    assert d["beta_g"].between(-90, 90).all() and d["i"].between(0, 180).all()
    return d[d.svg > 0].reset_index(drop=True)


def clean_gmn(path, years=None):
    """GMN sporadic catalogue from a trajectory summary file."""
    return standardise_gmn(gmn_cuts(read_gmn_summary(path, years)))


def load_catalogue(path):
    """A cleaned catalogue written by this package (or any csv with the
    standard columns); GMN files written before standardisation are
    standardised."""
    d = pd.read_csv(path)
    if "bet_g" in d.columns or "peri" in d.columns:
        d = standardise_gmn(d)
    if "inva" not in d.columns:
        d["inva"] = (1.0 - d.e) / d.q
    if "lam_sc" not in d.columns and "lam_g" in d.columns:
        d["lam_sc"] = (d.lam_g - d.sol) % 360.0
    return d


# ------------------------------------------------------ duplicate trajectories
W, R, DV = 2.0, 3.0, 0.10


def _seconds(beg_utc):
    return pd.to_datetime(beg_utc, format="mixed").to_numpy().astype("datetime64[ns]").astype("int64") / 1e9


def twin_pairs(d, w=W, r=R, dv=DV, off=0.0):
    """Index pairs of twins: begin times within w s, radiants within r deg,
    v_g within dv (fraction). off > 0 runs the same test against the list
    shifted by off s (a measure of chance coincidences)."""
    t = d["t"].to_numpy() if "t" in d else _seconds(d.beg_utc)
    lam, bet, vg = np.radians(d.lam_sc.to_numpy(float)), np.radians(d.beta_g.to_numpy(float)), d.vg.to_numpy(float)
    o = np.argsort(t)
    ts = t[o]
    lo, hi = np.searchsorted(ts, ts + off - w, "left"), np.searchsorted(ts, ts + off + w, "right")
    A, B = [], []
    for k in range(int((hi - lo).max())):
        j = lo + k
        a = np.flatnonzero(j < hi)
        b = j[a]
        if off == 0:
            a, b = a[b > a], b[b > a]
        A.append(a)
        B.append(b)
    a, b = o[np.concatenate(A)], o[np.concatenate(B)]
    cosd = np.sin(bet[a]) * np.sin(bet[b]) + np.cos(bet[a]) * np.cos(bet[b]) * np.cos(lam[a] - lam[b])
    m = (cosd >= np.cos(np.radians(r))) & (np.abs(vg[a] - vg[b]) < dv * vg[a])
    return a[m], b[m]


def dedup_index(d):
    """Positions kept: one per group of twins, most stations, then largest Qc."""
    a, b = twin_pairs(d)
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(d), len(d))), directed=False)
    order = np.lexsort((-d.qc.to_numpy(float), -d.nstat.to_numpy(float), lab))
    first = np.r_[True, lab[order][1:] != lab[order][:-1]]
    return np.sort(order[first])


def dedup(d):
    """(catalogue without duplicate trajectories, ids dropped)."""
    keep = dedup_index(d)
    dropped = np.ones(len(d), bool)
    dropped[keep] = False
    return d.iloc[keep].reset_index(drop=True), d.id.to_numpy()[dropped]
