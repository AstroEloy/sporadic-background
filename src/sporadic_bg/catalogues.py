"""Sporadic catalogues: CAMS v2 and the Global Meteor Network (GMN).

Every catalogue is returned with the same columns:

    id, lam_sc, beta_g, vg, sol, q, e, i, node, w, inva
    (+ uncertainties slam, sbeta, svg, sq, se, si, snode, sw where available,
     and for GMN beg_utc, nstat, qc and the begin point latb, lonb, htb,
     needed to find duplicate trajectories)

CAMS v2 (Jenniskens et al. 2016). The sporadic sample of Vida et al. (2017),
rebuilt with their loader's rules: convergence angle Qc >= 15 deg, sigma_vg <
0.1 vg, no shower association (code 0), then e < 1, then rows whose
(a, q, e, i, node) repeat an earlier row's dropped -- 58 029 orbits from
CAMS-v2-2013.csv, in the order of that loader. In the paper the rows are in
a fixed random order (np.random.default_rng(0).permutation), which the
cross-fitting splits refer to; clean_cams(..., canonical_order=True) returns
that order. (A csv written in the loader's order gives other splits.) CAMS
contains about 20 pairs of near-identical solutions, more than the few
expected by chance at the GMN tolerances below; they are left in.

GMN (Vida et al. 2021). Sporadic meteors from a trajectory summary file
(yearly, monthly or the multi-year file; columns are found by their header
names): no IAU shower (code -1), Qc >= 15 deg, e < 1, at least two stations
(no effect on current summaries), sigma_vg finite and > 0 (solutions with
sigma_vg = 0 are not true solutions).

Duplicate trajectories (v3.2). GMN summaries contain the same meteor solved
twice or more from different station sets. Two trajectories are twins when
all four hold: begin times within 2 s, begin points within 10 km, Sun-centred
radiants within 3 deg, v_g within 10 % of their mean. Twins are linked into
groups over ALL trajectories of the summary, before any cut. A group that
contains a trajectory assigned to a shower is a shower meteor and leaves the
sporadic catalogue; otherwise the group keeps, among its members that pass
the cuts, the one with most stations, then the largest Qc. clean_gmn returns
the catalogue and a report (pairs found, pairs found by chance against the
list shifted by 1000 s, removals, the fraction removed per month).

v3.0 linked twins with the first three conditions only and only among the
sporadic orbits that passed the cuts. Without the begin-point condition the
test also links simultaneous members of a strong shower (a problem for
catalogues with showers) and its chance rate is ~5e-4, not ~3e-5.
"""
from __future__ import annotations

import warnings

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
# columns of a GMN trajectory summary, by (name, unit) of its two header lines;
# an uncertainty column ("+/-") is named after the column before it
GMN_HEADER = dict(id=("Unique trajectory", None), beg_utc=("Beginning", "UTC Time"), iau_no=("IAU", "No"),
                  sol=("Sol lon", None), lam_g=("LAMgeo", None), lam_g_sig=("LAMgeo+/-", None),
                  bet_g=("BETgeo", None), bet_g_sig=("BETgeo+/-", None), vg=("Vgeo", None), vg_sig=("Vgeo+/-", None),
                  a=("a", None), e=("e", None), e_sig=("e+/-", None), i=("i", None), i_sig=("i+/-", None),
                  peri=("peri", None), peri_sig=("peri+/-", None), node=("node", None), node_sig=("node+/-", None),
                  q=("q", None), q_sig=("q+/-", None), latb=("LatBeg", None), lonb=("LonBeg", None),
                  htb=("HtBeg", None), peakmag=("Peak", None), qc=("Qc", None), fiterr=("MedianFitErr", None),
                  nstat=("Num", None))
# the positions in the summaries of 2025 (multi-year file of 2025-04-23)
GMN_COL = dict(id=0, beg_utc=2, iau_no=3, sol=5, lam_g=11, lam_g_sig=12, bet_g=13, bet_g_sig=14, vg=15,
               vg_sig=16, a=23, e=25, e_sig=26, i=27, i_sig=28, peri=29, peri_sig=30, node=31, node_sig=32,
               q=37, q_sig=38, latb=63, lonb=65, htb=67, peakmag=76, qc=80, fiterr=81, nstat=84)
RENAME = {"bet_g": "beta_g", "peri": "w", "lam_g_sig": "slam", "bet_g_sig": "sbeta", "vg_sig": "svg",
          "q_sig": "sq", "e_sig": "se", "i_sig": "si", "node_sig": "snode", "peri_sig": "sw"}


def gmn_columns(path):
    """Column positions from the header of a GMN summary (checked against GMN_COL's names)."""
    head = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue                     # summaries put blank lines between the header lines
            if not line.startswith("#"):
                break
            head.append(line[1:].rstrip("\r\n").split(";"))
    names = next(h for h in head if h and h[0].strip() == "Unique trajectory")
    units = head[head.index(names) + 1]
    keys, prev = [], None
    for n, u in zip(names, units):
        n, u = n.strip(), u.strip()
        if n == "+/-":
            n = prev + "+/-"
        else:
            prev = n
        keys.append((n, u))
    cols = {}
    for k, (name, unit) in GMN_HEADER.items():
        hit = [j for j, (n, u) in enumerate(keys) if n == name and (unit is None or u == unit)]
        if not hit:
            raise ValueError("GMN summary %s: no column %r" % (path, name))
        cols[k] = hit[0]
    return cols


def read_gmn_summary(path, years=None, stations=False):
    """All rows of a GMN trajectory summary (every IAU code); years: keep only
    ids starting with one of these (e.g. {"2024"}); stations: add the list of
    participating stations (the last column) as a text column."""
    years = {str(y) for y in years} if years else None
    col = gmn_columns(path)
    names = list(col) + (["stations"] if stations else [])
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or len(line) < 20:
                continue
            if years is not None and line[:4] not in years:
                continue
            p = line.split(";")
            if len(p) <= max(col.values()):
                continue
            rows.append([p[k].strip() for k in col.values()] + ([p[-1].strip()] if stations else []))
    d = pd.DataFrame(rows, columns=names)
    for c in d.columns:
        if c not in ("id", "beg_utc", "stations"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["sol", "lam_g", "bet_g", "vg", "q", "e"])
    d["lam_sc"] = (d.lam_g - d.sol) % 360.0
    return d.reset_index(drop=True)


def gmn_quality(d):
    """Mask of the solutions that pass the cuts (shower code aside)."""
    sv = d["vg_sig"] if "vg_sig" in d else d["svg"]
    return ((d.qc >= 15) & (d.e < 1) & (d.nstat >= 2) & sv.notna() & (sv > 0)).to_numpy()


def gmn_cuts(d):
    """Sporadic, Qc >= 15 deg, e < 1, at least two stations, sigma_vg > 0."""
    return d[(d.iau_no == -1).to_numpy() & gmn_quality(d)].reset_index(drop=True)


def standardise_gmn(d):
    """Pipeline columns from the GMN ones, inva = (1-e)/q, angles in range."""
    d = d.rename(columns=RENAME).copy()
    d["inva"] = (1.0 - d["e"]) / d["q"]
    for c in ("lam_sc", "sol", "node", "w"):
        d[c] = d[c] % 360.0
    assert d["beta_g"].between(-90, 90).all() and d["i"].between(0, 180).all()
    return d[d.svg.notna() & (d.svg > 0)].reset_index(drop=True)


def clean_gmn(path, years=None, keep_duplicates=False):
    """(GMN sporadic catalogue, report) from a trajectory summary file."""
    raw = read_gmn_summary(path, years)
    if keep_duplicates:
        cat = standardise_gmn(gmn_cuts(raw))
        return cat, dict(rows=len(raw), catalogue=len(cat), duplicates_removed=False)
    keep, rep = sporadic_after_twins(raw)
    cat = standardise_gmn(raw.iloc[keep].reset_index(drop=True))
    rep["catalogue"] = len(cat)
    return cat, rep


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
W, KM, R, DV = 2.0, 10.0, 3.0, 0.10
R_EARTH = 6371.0


def _seconds(beg_utc):
    return pd.to_datetime(beg_utc, format="mixed").to_numpy().astype("datetime64[ns]").astype("int64") / 1e9


def _begin_xyz(d):
    lat, lon = np.radians(d.latb.to_numpy(float)), np.radians(d.lonb.to_numpy(float))
    r = R_EARTH + d.htb.to_numpy(float)
    return np.column_stack([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)])


def twin_pairs(d, w=W, km=KM, r=R, dv=DV, off=0.0, use_position=True):
    """Index pairs of twins: begin times within w s, begin points within km
    (if use_position and the columns exist), radiants within r deg, v_g within
    dv of their mean. off > 0 runs the same test against the list shifted by
    off s (the pairs found then are chance coincidences). The real test counts
    each unordered pair once (0 <= t_b - t_a <= w); the shifted one uses the
    same one-sided window, off <= t_b - t_a <= off + w (v3.2 audit: the
    two-sided window of width 2w counted twice the chance rate)."""
    t = d["t"].to_numpy() if "t" in d else _seconds(d.beg_utc)
    lam, bet, vg = np.radians(d.lam_sc.to_numpy(float)), np.radians(d.beta_g.to_numpy(float) if "beta_g" in d
                                                                      else d.bet_g.to_numpy(float)), d.vg.to_numpy(float)
    o = np.argsort(t, kind="stable")
    ts = t[o]
    if off == 0:
        lo, hi = np.searchsorted(ts, ts - w, "left"), np.searchsorted(ts, ts + w, "right")
    else:
        lo, hi = np.searchsorted(ts, ts + off, "left"), np.searchsorted(ts, ts + off + w, "right")
    A, B = [], []
    for k in range(int((hi - lo).max()) if len(ts) else 0):
        j = lo + k
        a = np.flatnonzero(j < hi)
        b = j[a]
        if off == 0:
            a, b = a[b > a], b[b > a]
        A.append(a)
        B.append(b)
    if not A:
        return np.zeros(0, int), np.zeros(0, int)
    a, b = o[np.concatenate(A)], o[np.concatenate(B)]
    cosd = np.sin(bet[a]) * np.sin(bet[b]) + np.cos(bet[a]) * np.cos(bet[b]) * np.cos(lam[a] - lam[b])
    m = (cosd >= np.cos(np.radians(r))) & (np.abs(vg[a] - vg[b]) < dv * 0.5 * (vg[a] + vg[b]))
    if use_position and km is not None:
        if {"latb", "lonb", "htb"} <= set(d.columns):
            X = _begin_xyz(d)
            dist = np.linalg.norm(X[a] - X[b], axis=1)
            m &= np.isfinite(dist) & (dist <= km)
        else:
            warnings.warn("no begin point in the catalogue: twins found without the 10 km condition")
    return a[m], b[m]


def _groups(n, a, b):
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]


def sporadic_after_twins(raw):
    """Positions (in raw, all trajectories of a summary) of the sporadic
    catalogue after removing twins, and a report."""
    d = raw.copy()
    d["t"] = _seconds(d.beg_utc)
    a, b = twin_pairs(d)
    lab = _groups(len(d), a, b)
    size = np.bincount(lab)
    shower = np.zeros(lab.max() + 1, bool)
    np.logical_or.at(shower, lab, (d.iau_no != -1).to_numpy())
    eligible = gmn_quality(d) & (d.iau_no == -1).to_numpy() & ~shower[lab]
    idx = np.flatnonzero(eligible)
    order = idx[np.lexsort((-d.qc.to_numpy(float)[idx], -d.nstat.to_numpy(float)[idx], lab[idx]))]
    first = np.r_[True, lab[order][1:] != lab[order][:-1]] if len(order) else np.zeros(0, bool)
    keep = np.sort(order[first])
    # what the cuts alone would give, and what the twins took from it
    plain = gmn_quality(d) & (d.iau_no == -1).to_numpy()
    kept = np.zeros(len(d), bool)
    kept[keep] = True
    gone_dup = plain & ~kept & ~shower[lab]
    gone_shw = plain & ~kept & shower[lab]
    ca, cb = twin_pairs(d, off=1000.0)
    month = d.beg_utc.str[:7].to_numpy()
    by_month = {}
    for mth in np.unique(month[plain]):
        s = plain & (month == mth)
        by_month[str(mth)] = dict(n=int(s.sum()), removed=float((s & ~kept).sum() / s.sum()))
    rep = dict(rows=int(len(d)), pairs=int(len(a)), chance_pairs_shift_1000s=int(len(ca)),
               trajectories_with_twin=int((size[lab] > 1).sum()),
               sporadic_after_cuts=int(plain.sum()), removed_as_duplicates=int(gone_dup.sum()),
               removed_as_twins_of_shower_trajectories=int(gone_shw.sum()), kept=int(len(keep)),
               ids_removed_duplicates=d.id.to_numpy()[gone_dup].tolist(),
               ids_removed_shower_twins=d.id.to_numpy()[gone_shw].tolist(), by_month=by_month)
    return keep, rep


def dedup_index(d):
    """Positions kept in an already cleaned sporadic catalogue: one per group
    of twins, most stations, then largest Qc. (clean_gmn does better: it
    links twins over all trajectories before the cuts.)"""
    a, b = twin_pairs(d)
    lab = _groups(len(d), a, b)
    order = np.lexsort((-d.qc.to_numpy(float), -d.nstat.to_numpy(float), lab))
    first = np.r_[True, lab[order][1:] != lab[order][:-1]]
    return np.sort(order[first])


def dedup(d):
    """(catalogue without duplicate trajectories, ids dropped)."""
    keep = dedup_index(d)
    dropped = np.ones(len(d), bool)
    dropped[keep] = False
    return d.iloc[keep].reset_index(drop=True), d.id.to_numpy()[dropped]
