"""The generator as the null of a significance test.

Test: for a candidate group with reference orbit mu, K = number of orbits of
the catalogue within D_SH <= r of mu, r = 90th percentile of the group's
distances to mu. The null count lambda is the mean count within r in R
synthetic samples of the catalogue's size; p = P(Poisson(lambda) >= K).
Two nulls: the plain sample, and the leave-group-out sample, whose kernels
exclude the group's own orbits (sample(..., exclude=...)).

    python scripts/injection.py inject cams|gmn2023
        streams of M = 10, 20, 40, 80 members with radiant sd 0.5, 1, 2, 3 deg
        (v_g sd 2 %, date sd 1 deg) around 5 random catalogue orbits each,
        added to the training half of split k0; the generator refitted on the
        catalogue with the stream at the split's widths -> power
    python scripts/injection.py random cams|gmn2023
        groups of the M nearest neighbours of 30 random catalogue orbits (no
        stream): the false-positive rate of each null
    python scripts/injection.py calibrate cams|gmn2023 [N]
        the groups of N = 2000 random centres, M = 10 to 80. "observed": Test I
        (plain null) on the input subsample. "refitted": Test I on a synthetic
        sample taken as the catalogue, for which H0 holds by construction; the
        generator is fitted to it from scratch. "synthetic": the same groups
        against the model that generated the sample (the count alone, without
        the fit). Also the fraction of the members of each group inside the
        windows of the listed showers (the mask of showermask.py; needs
        JENNISKENS_LIST)
    python scripts/injection.py showers gmn2023|gmn2024
        the showers assigned by GMN in that year (10-1000 members passing the
        cuts) tested against the whole-catalogue model of the sporadics
    python scripts/injection.py placebo gmn2023 [SHIFT]
        calibration of the shower test. GMN assigns to a shower
        every meteor inside its association window, so the sporadic catalogue
        has a hole where each shower is tested and the null fitted to it is
        too low there (as with the leave-group-out null). Placebo showers
        measure the effect: each real shower's window (solar longitude span,
        radiant track in Sun-centred coordinates with its drift, v_g range,
        estimated from its members) moved by SHIFT deg (default 120) of solar
        longitude; the sporadic orbits inside a placebo window form a placebo
        group, all of them are taken out of the catalogue, the generator is
        refitted on the rest, and each placebo group is tested as a shower is
        (hole null). The same groups against the whole-catalogue model, which
        contains them, give the plain null for comparison.
    python scripts/injection.py summary
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import common as C
from sporadic_bg import calibration as CB
from sporadic_bg import catalogues as CAT
from sporadic_bg import density as GS
from sporadic_bg import generator as GEN
from sporadic_bg import geometry as G
from sporadic_bg import metrics as M
from sporadic_bg import validation as V

MS, SIGMAS, CENTRES, R = (10, 20, 40, 80), (0.5, 1.0, 2.0, 3.0), 5, 10
ALPHA = 1e-3
EL = ["q", "e", "i", "node", "w"]


def stream(centre, m, sig, rng):
    lam0, b0, v0, s0 = centre
    out = []
    while sum(len(x) for x in out) < m:
        k = 2 * m
        z = rng.standard_normal((k, 4))
        beta = np.clip(b0 + sig * z[:, 1], -89.9, 89.9)
        lam = (lam0 + sig * z[:, 0] / np.cos(np.radians(beta))) % 360
        vg = v0 * (1 + 0.02 * z[:, 2])
        sol = (s0 + 1.0 * z[:, 3]) % 360
        el = G.geo_to_elements(lam, beta, vg, sol)
        d = pd.DataFrame(dict(lam_sc=lam, beta_g=beta, vg=vg, sol=sol, **{c: el[c] for c in G.ELEMENTS}))
        out.append(d[(d.e < 1) & (d.e > 0) & (d.q > 0) & d.q.notna()])
    return pd.concat(out, ignore_index=True).iloc[:m]


def medoid(X):
    D = M.d_sh(X, X)
    return X[np.argmin(D.sum(1))]


def count_within(X, mu, r):
    return int((M.d_sh(X.astype(float), mu[None].astype(float))[:, 0] <= r).sum())


def test(cat_el, members_el, model, n, key, exclude=None, samples=None):
    """samples: synthetic element arrays already drawn (reused across groups
    when the null does not depend on the group)."""
    mu = medoid(members_el)
    r = float(np.percentile(M.d_sh(members_el, mu[None])[:, 0], 90))
    K = count_within(cat_el, mu, r)
    if samples is None:
        samples = []
        for k in range(R):
            rng = np.random.default_rng(V.seed(*key, k))
            S = model.sample(n, rng) if exclude is None else model.sample(n, rng, exclude=exclude)
            samples.append(S[EL].to_numpy(float))
    counts = [count_within(S, mu, r) for S in samples]
    lam = float(np.mean(counts))
    # lambda is estimated from R samples: p_up uses its 95 % upper bound (Poisson total over R
    # samples), so that a null mean of 0 (no synthetic orbit within r) gives a finite, honest p
    lam_up = float(stats.chi2.ppf(0.95, 2 * sum(counts) + 2) / (2 * len(counts)))
    p = float(stats.poisson.sf(K - 1, max(lam, 1e-9)))
    p_up = float(stats.poisson.sf(K - 1, lam_up))
    return dict(K=K, null_mean=lam, null_up=lam_up, null_sd=float(np.std(counts, ddof=1)), p=p, p_up=p_up,
                r=r, reps=len(counts))


def draws(model, n, key, reps=R):
    return [model.sample(n, np.random.default_rng(V.seed(*key, k)))[EL].to_numpy(float) for k in range(reps)]


def split0(cat):
    tag, tr, te, fl = next(C.round2_cases(cat, 0, 1))
    return tag, tr, te, fl


def inject(cat):
    tag, tr, te, fl = split0(cat)
    m0 = C.fitted(tag, tr)
    w = m0.widths
    path = C.out("injection_%s.json" % cat)
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["M"], r["sigma"], r["centre"]) for r in res}
    rng0 = np.random.default_rng(V.seed("injection centres", cat))
    centres = tr.iloc[rng0.choice(len(tr), CENTRES, replace=False)][["lam_sc", "beta_g", "vg", "sol"]].to_numpy(float)
    for m in MS:
        for sig in SIGMAS:
            for c in range(CENTRES):
                if (m, sig, c) in done:
                    continue
                st = stream(centres[c], m, sig, np.random.default_rng(V.seed("stream", cat, m, sig, c)))
                full = pd.concat([tr, st], ignore_index=True)
                gpos = np.arange(len(tr), len(full))
                model = CB.Raked(lambda: GS.SphereKDE(hd=w["hd"], hs=w["hs"], alpha=w["alpha"], fast=True,
                                                     sol_jitter=GEN.DATE, pilot_procs=C.PROCS)).fit(full)
                X = full[EL].to_numpy(float)
                Xg = st[EL].to_numpy(float)
                key = ("inject", cat, m, sig, c)
                r = dict(M=m, sigma=sig, centre=c, plain=test(X, Xg, model, len(full), key),
                         leave_out=test(X, Xg, model, len(full), key + ("lgo",), exclude=gpos))
                res.append(r)
                C.dump(res, path)
                print(cat, m, sig, c, "p plain %.2e  p lgo %.2e" % (r["plain"]["p"], r["leave_out"]["p"]), flush=True)


def random_groups(cat, n_centres=30):
    tag, tr, te, fl = split0(cat)
    model = C.fitted(tag, tr)
    X = tr[EL].to_numpy(float)
    plain = draws(model, len(tr), ("random plain", cat))
    rng = np.random.default_rng(V.seed("random groups", cat))
    res = []
    for c in rng.choice(len(tr), n_centres, replace=False):
        d = M.d_sh(X[c:c + 1], X)[0]
        order = np.argsort(d)
        for m in MS:
            g = order[:m]
            key = ("random", cat, int(c), m)
            res.append(dict(centre=int(c), M=m, plain=test(X, X[g], model, len(tr), key, samples=plain),
                            leave_out=test(X, X[g], model, len(tr), key + ("lgo",), exclude=g)))
        C.dump(res, C.out("random_groups_%s.json" % cat))


def calibrate(cat, n_centres=2000):
    import showermask as SM
    path = C.out("calibration_groups_%s.json" % cat)
    res = json.load(open(path)) if os.path.exists(path) else {}
    tag, tr, te, fl = split0(cat)
    model = C.fitted(tag, tr)
    in_shower = SM.mask(tr, SM.showers())
    syn = model.sample(len(tr), np.random.default_rng(V.seed("rev3 synthetic catalogue", cat)))
    none = np.zeros(len(syn), bool)
    res.update(columns=["centre", "M", "K", "null_mean", "null_sd", "p", "p_up", "members_in_showers"],
               n_catalogue=len(tr), orbits_in_showers=float(in_shower.mean()))
    # label: catalogue, shower flags, key of the centres, generator of the null, key of its samples
    # ("random plain": the null samples of random_groups)
    for lab, df, flag, centres, null, key in (
            ("observed", tr, in_shower, "observed", lambda: model, ("random plain", cat)),
            ("synthetic", syn, none, "synthetic", lambda: model, ("random plain", cat)),
            ("refitted", syn, none, "synthetic", lambda: C.fitted("rev3 synthetic " + cat, syn), ("rev3 refitted", cat))):
        if len(res.get(lab, ())) == n_centres * len(MS):
            continue
        gen = null()
        Z, plain = df[EL].to_numpy(float), draws(gen, len(df), key)
        rng = np.random.default_rng(V.seed("rev3 centres", cat, centres))
        rows = []
        for c in rng.choice(len(Z), n_centres, replace=False):
            order = np.argsort(M.d_sh(Z[c:c + 1], Z)[0])[:max(MS)]
            for m in MS:
                t = test(Z, Z[order[:m]], gen, len(Z), (), samples=plain)
                rows.append([int(c), m, t["K"], t["null_mean"], round(t["null_sd"], 4), float("%.4g" % t["p"]),
                             float("%.4g" % t["p_up"]), round(float(flag[order[:m]].mean()), 4)])
        res[lab] = rows
        C.dump(res, path)
        print(cat, lab, "done", flush=True)


def showers(cat):
    year = cat[3:]
    src = os.environ["GMN2025_FILE"] if year == "2025" else os.environ["GMN_ALL"]
    raw = CAT.read_gmn_summary(src, years=[year])
    # shower members passing the cuts, one per group of twin trajectories (as for the sporadics)
    raw["t"] = CAT._seconds(raw.beg_utc)
    a, b = CAT.twin_pairs(raw.rename(columns={"bet_g": "beta_g"}))
    lab = CAT._groups(len(raw), a, b)
    idx = np.flatnonzero((raw.iau_no != -1).to_numpy() & CAT.gmn_quality(raw))
    order = idx[np.lexsort((-raw.qc.to_numpy(float)[idx], -raw.nstat.to_numpy(float)[idx], lab[idx]))]
    first = np.r_[True, lab[order][1:] != lab[order][:-1]]
    sh = raw.iloc[np.sort(order[first])].rename(columns=CAT.RENAME)
    obs = C.catalogue(cat)
    import application as APP
    model = GEN.load(APP.model_path(cat))
    X = obs[EL].to_numpy(float)
    syn = draws(model, len(X), ("showers", cat), reps=5)
    res = []
    counts = sh.groupby("iau_no").size()
    for code, n in counts.items():
        if not (10 <= n <= 1000):
            continue
        g = sh[sh.iau_no == code][EL].to_numpy(float)
        key = ("shower", cat, int(code))
        t = test(np.vstack([X, g]), g, model, len(X), key, samples=syn)
        res.append(dict(iau_no=int(code), n=int(n), **t))
        C.dump(res, C.out("showers_%s.json" % cat))


def _unit(lam, bet):
    lam, bet = np.radians(lam), np.radians(bet)
    return np.column_stack([np.cos(bet) * np.cos(lam), np.cos(bet) * np.sin(lam), np.sin(bet)])


def _wrap(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def shower_members(cat):
    """The shower members of a GMN year (cuts passed, one per twin group), as in showers()."""
    year = cat[3:]
    src = os.environ["GMN2025_FILE"] if year == "2025" else os.environ["GMN_ALL"]
    raw = CAT.read_gmn_summary(src, years=[year])
    raw["t"] = CAT._seconds(raw.beg_utc)
    a, b = CAT.twin_pairs(raw.rename(columns={"bet_g": "beta_g"}))
    lab = CAT._groups(len(raw), a, b)
    idx = np.flatnonzero((raw.iau_no != -1).to_numpy() & CAT.gmn_quality(raw))
    order = idx[np.lexsort((-raw.qc.to_numpy(float)[idx], -raw.nstat.to_numpy(float)[idx], lab[idx]))]
    first = np.r_[True, lab[order][1:] != lab[order][:-1]]
    return raw.iloc[np.sort(order[first])].rename(columns=CAT.RENAME).reset_index(drop=True)


def window(g):
    """Association window of one shower from its members: centre and half-width in solar
    longitude, linear drift of the Sun-centred radiant with solar longitude, the largest
    angular distance of a member from that track, and the v_g range."""
    sol, lsc = g.sol.to_numpy(float), g.lam_sc.to_numpy(float)
    u = _unit(sol, 0 * sol)
    sol0 = float(np.degrees(np.arctan2(u[:, 1].mean(), u[:, 0].mean())) % 360)
    x = _wrap(sol - sol0)
    lu = _unit(lsc, 0 * lsc)
    lam0 = float(np.degrees(np.arctan2(lu[:, 1].mean(), lu[:, 0].mean())) % 360)
    dl = _wrap(lsc - lam0)
    A = np.column_stack([np.ones_like(x), x])
    cl = np.linalg.lstsq(A, dl, rcond=None)[0]
    cb = np.linalg.lstsq(A, g.beta_g.to_numpy(float), rcond=None)[0]
    w = dict(sol0=sol0, half=float(np.abs(x).max()), lam0=lam0, cl=cl.tolist(), cb=cb.tolist(),
             vmin=float(g.vg.min()), vmax=float(g.vg.max()))
    w["radius"] = float(np.max(_track_distance(g, w, 0.0)))
    return w


def _track_distance(df, w, shift):
    x = _wrap(df.sol.to_numpy(float) - (w["sol0"] + shift))
    lam = w["lam0"] + w["cl"][0] + w["cl"][1] * x
    bet = w["cb"][0] + w["cb"][1] * x
    c = np.sum(_unit(df.lam_sc, df.beta_g) * _unit(lam, bet), axis=1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def in_window(df, w, shift):
    x = _wrap(df.sol.to_numpy(float) - (w["sol0"] + shift))
    vg = df.vg.to_numpy(float)
    ok = (np.abs(x) <= w["half"]) & (vg >= w["vmin"]) & (vg <= w["vmax"])
    return ok & (np.asarray(_track_distance(df, w, shift)) <= w["radius"])


def placebo(cat, shift=120.0):
    import application as APP
    path = C.out("placebo_showers_%s_%g.json" % (cat, shift))
    sh = shower_members(cat)
    obs = C.catalogue(cat)
    groups = {}
    for code, n in sh.groupby("iau_no").size().items():
        if 10 <= n <= 1000:
            w = window(sh[sh.iau_no == code])
            m = in_window(obs, w, shift)
            if 10 <= m.sum() <= 1000:
                groups[int(code)] = (w, np.flatnonzero(m))
    out = np.zeros(len(obs), bool)
    for _, ix in groups.values():
        out[ix] = True
    rest = obs[~out].reset_index(drop=True)
    print("%s: %d placebo groups (shift %g deg); %d of %d sporadic orbits taken out (%.1f %%)"
          % (cat, len(groups), shift, out.sum(), len(obs), 100 * out.mean()), flush=True)
    mpath = os.path.join(C.MODELS, "placebo_%s_%g.pkl" % (cat, shift))
    if os.path.exists(mpath):
        mp = GEN.load(mpath)
    else:
        mp = GEN.SporadicBackground(procs=C.PROCS, ckpt=os.path.join(C.MODELS, "ckpt_placebo_%s_%g" % (cat, shift))
                                    ).fit(rest, verbose=True)
        mp.save(mpath)
    full = GEN.load(APP.model_path(cat))
    X, Xr = obs[EL].to_numpy(float), rest[EL].to_numpy(float)
    syn_hole = draws(mp, len(rest), ("placebo hole", cat, shift), reps=5)
    syn_plain = draws(full, len(obs), ("showers", cat), reps=5)        # the draws of the shower test
    res = []
    for code, (w, ix) in sorted(groups.items()):
        g = X[ix]
        key = ("placebo", cat, shift, code)
        res.append(dict(iau_no=code, n=int(len(ix)), window=w,
                        hole=test(np.vstack([Xr, g]), g, mp, len(rest), key, samples=syn_hole),
                        plain=test(X, g, full, len(obs), key, samples=syn_plain)))
        C.dump(dict(shift=shift, n_out=int(out.sum()), n_catalogue=len(obs), widths=mp.widths,
                    capped=mp.capped, groups=res), path)


def _cp_upper(k, n, conf=0.95):
    return float(stats.beta.ppf(conf, k + 1, n - k)) if k < n else 1.0


def summary():
    def rate(es, null, thr, key):
        return 100 * np.mean([e[null].get(key, e[null]["p"]) < thr for e in es]) if es else np.nan
    for path in sorted(glob.glob(C.out("injection_*.json"))):
        ev = json.load(open(path))
        print("\n%s: injected streams, power at p < %g, plain null / leave-group-out (with the upper-bound null)"
              % (os.path.basename(path), ALPHA))
        for m in MS:
            cells = []
            for s in SIGMAS:
                es = [e for e in ev if e["M"] == m and e["sigma"] == s]
                if es:
                    cells.append("sd %.1f: %3.0f%%/%3.0f%% (%3.0f%%/%3.0f%%)" % ((s,) + tuple(
                        rate(es, nl, ALPHA, k) for k in ("p", "p_up") for nl in ("plain", "leave_out"))))
            print("  M=%3d  " % m + "  ".join(cells))
    for path in sorted(glob.glob(C.out("random_groups_*.json"))):
        ev = json.load(open(path))
        print("\n%s: random groups (no stream), false-positive rate at p < 0.05 / %g (upper-bound null in brackets)"
              % (os.path.basename(path), ALPHA))
        for m in MS:
            es = [e for e in ev if e["M"] == m]
            if not es:
                continue
            print("  M=%3d  plain %4.0f%% / %4.1f%% (%4.0f%% / %4.1f%%)   leave-group-out %4.0f%% / %4.1f%% (%4.0f%% / %4.1f%%)   (n=%d)"
                  % ((m,) + tuple(rate(es, nl, t, k) for nl in ("plain", "leave_out") for k in ("p", "p_up")
                                  for t in (0.05, ALPHA)) + (len(es),)))
            k_ = sum(e["plain"].get("p_up", e["plain"]["p"]) < ALPHA for e in es)
            print("         plain null, p_up < %g: %d of %d; 95 %% upper bound of the false-positive rate %.1f%%"
                  % (ALPHA, k_, len(es), 100 * _cp_upper(k_, len(es))))
    for path in sorted(glob.glob(C.out("calibration_groups_*.json"))):
        r = json.load(open(path))
        print("\n%s: groups of random centres; %.1f %% of the orbits inside the windows of listed showers"
              % (os.path.basename(path), 100 * r["orbits_in_showers"]))
        names = dict(refitted="synthetic catalogue, fitted to it (Test I)", observed="input subsample (Test I)",
                     synthetic="synthetic catalogue, generating model (no fit)")
        for lab in ("refitted", "synthetic", "observed"):
            if lab not in r:
                continue
            print(" ", names[lab])
            a = np.array(r[lab], float)
            for m in MS:
                b = a[a[:, 1] == m]
                k_ = int((b[:, 6] < ALPHA).sum())
                print("  %-9s M=%2d n=%d  p_up < %g: %3d (%.2f %%)  p < %g: %.2f %%  p_up < 0.05: %.1f %%  p < 0.05: %.1f %%"
                      "  variance / mean of the counts %.2f" % (
                          lab, m, len(b), ALPHA, k_, 100 * k_ / len(b), ALPHA, 100 * np.mean(b[:, 5] < ALPHA),
                          100 * np.mean(b[:, 6] < 0.05), 100 * np.mean(b[:, 5] < 0.05),
                          np.sum(b[:, 4] ** 2) / np.sum(b[:, 3])))
            s = a[:, 6] < ALPHA
            print("  %-9s all: %d of %d groups with p_up < %g (%.2f %%), %d of %d centres" % (
                lab, s.sum(), len(a), ALPHA, 100 * s.mean(), len(set(a[s, 0])), len(set(a[:, 0]))))
            if lab == "observed" and s.any():
                f = a[:, 7]
                print("            members inside listed showers: %.0f %% of those of the significant groups, %.0f %% of the"
                      " others; groups with at least a quarter: %.0f %% and %.0f %%"
                      % (100 * f[s].mean(), 100 * f[~s].mean(), 100 * np.mean(f[s] >= 0.25), 100 * np.mean(f[~s] >= 0.25)))
                for name, m in (("none", f == 0), ("less than a quarter", f < 0.25), ("at least a quarter", f >= 0.25)):
                    k_, n_ = int((s & m).sum()), int(m.sum())
                    print("            groups with %-19s of the members inside listed showers: %2d of %d with p_up < %g"
                          " (%.2f %%, 95 %% interval %.2f-%.2f %%), %d centres" % (
                              name, k_, n_, ALPHA, 100 * k_ / n_, 100 * stats.beta.ppf(0.025, k_, n_ - k_ + 1) if k_ else 0,
                              100 * stats.beta.ppf(0.975, k_ + 1, n_ - k_), len(set(a[s & m, 0]))))
    for path in sorted(glob.glob(C.out("injection_*.json"))):
        cat = os.path.basename(path)[10:-5]
        rp = C.out("random_groups_%s.json" % cat)
        if not os.path.exists(rp):
            continue
        inj, rnd = json.load(open(path)), json.load(open(rp))
        print("\n%s: the two tests compared, %d injected streams and %d random groups" % (cat, len(inj), len(rnd)))
        tests = (("plain", "Test I"), ("leave_out", "Test II"))
        score = {(nl, m, k): -np.log(np.maximum([e[nl]["p"] for e in es if e["M"] == m], 1e-300))
                 for nl, _ in tests for m in MS for k, es in enumerate((inj, rnd))}

        def auc(nl, m, i=slice(None), j=slice(None)):
            x, y = score[nl, m, 0][i], score[nl, m, 1][j]
            return np.mean(x[:, None] > y[None, :]) + 0.5 * np.mean(x[:, None] == y[None, :])
        for nl, name in tests:
            print("  %-7s p_up < %g: %.0f %% of the streams, %.1f %% of the random groups; area under the ROC curve of p,"
                  " streams against random groups, M = 10, 20, 40, 80: %s" % (
                      name, ALPHA, rate(inj, nl, ALPHA, "p_up"), rate(rnd, nl, ALPHA, "p_up"),
                      ", ".join("%.2f" % auc(nl, m) for m in MS)))
        # sensitivity when k of the random groups of a size are above the threshold (the points of the ROC curve)
        sens = np.array([[[100 * np.mean(score[nl, m, 0] > np.sort(score[nl, m, 1])[::-1][k]) for m in MS]
                          for k in range(10)] for nl, _ in tests])
        n_ = len(score["plain", MS[0], 1])
        for k in (0, 1, 3, 6, 9):
            print("  %d of %d random groups (%2.0f %%): streams detected, M = 10, 20, 40, 80: Test I %s; Test II %s" % (
                k, n_, 100 * k / n_, " ".join("%3.0f" % x for x in sens[0, k]), " ".join("%3.0f" % x for x in sens[1, k])))
        print("  Test I >= Test II in %d of %d combinations of M and k = 1 to 9 (%.0f to %.0f %%)"
              % ((sens[0, 1:] >= sens[1, 1:]).sum(), sens[0, 1:].size, 100 / n_, 900 / n_))
        lead = [min((e for e in rnd if e["M"] == m), key=lambda e: e["plain"]["p"])["centre"] for m in MS]
        drop = [[100 * np.mean(score[nl, m, 0] > max(-np.log(max(e[nl]["p"], 1e-300)) for e in rnd
                                                      if e["M"] == m and e["centre"] != c)) for m, c in zip(MS, lead)]
                for nl, _ in tests]
        print("  centre of the random group with the smallest p of Test I, per M: %s; without it, no false positives:"
              " Test I %s; Test II %s" % (lead, " ".join("%3.0f" % x for x in drop[0]), " ".join("%3.0f" % x for x in drop[1])))
        rng, boot = np.random.default_rng(V.seed("rev3 auc", cat)), []
        for _ in range(4000):                       # streams and random groups resampled, the same for both tests
            d = []
            for m in MS:
                i, j = (rng.integers(0, n, n) for n in (len(score["plain", m, 0]), len(score["plain", m, 1])))
                d.append(auc("plain", m, i, j) - auc("leave_out", m, i, j))
            boot.append(np.mean(d))
        print("  mean difference of the areas (Test I - Test II) %.3f, 95 %% bootstrap interval [%.3f, %.3f]"
              % (np.mean([auc("plain", m) - auc("leave_out", m) for m in MS]), *np.percentile(boot, [2.5, 97.5])))
    for path in sorted(glob.glob(C.out("showers_*.json"))):
        ev = json.load(open(path))
        det = [e for e in ev if e["p"] < ALPHA]
        det_up = [e for e in ev if e.get("p_up", e["p"]) < ALPHA]
        print("\n%s: %d GMN showers with 10-1000 members (twins removed); detected at p < %g: %d (upper-bound null: %d)"
              % (os.path.basename(path), len(ev), ALPHA, len(det), len(det_up)))
        for e in sorted(ev, key=lambda e: e["n"])[:15]:
            print("  IAU %4d  n=%4d  K=%5d  null %.1f (up %.1f)  p %.1e  p_up %.1e" % (
                e["iau_no"], e["n"], e["K"], e["null_mean"], e.get("null_up", np.nan), e["p"], e.get("p_up", np.nan)))
    for path in sorted(glob.glob(C.out("placebo_showers_*.json"))):
        r = json.load(open(path))
        gs = r["groups"]
        cat = os.path.basename(path).split("_")[2]
        print("\n%s: %d placebo groups (windows of the GMN showers moved by %g deg of solar longitude; %d of %d "
              "sporadic orbits taken out, model refitted on the rest: h_d %.4f, capped %s)"
              % (os.path.basename(path), len(gs), r["shift"], r["n_out"], r["n_catalogue"], r["widths"]["hd"], r["capped"]))
        for nl in ("hole", "plain"):
            for key in ("p", "p_up"):
                k1 = sum(g[nl][key] < 0.05 for g in gs)
                k3 = sum(g[nl][key] < ALPHA for g in gs)
                print("  %-5s null, %-4s: false positives at p < 0.05 %d (%.0f%%), at p < %g %d (%.1f%%; 95 %% upper bound %.1f%%)"
                      % (nl, key, k1, 100 * k1 / len(gs), ALPHA, k3, 100 * k3 / len(gs), 100 * _cp_upper(k3, len(gs))))
        ex = np.array([(g["hole"]["K"] - g["hole"]["null_mean"]) / g["n"] for g in gs])
        print("  (K - null)/n of the placebo groups, hole null: median %.2f (p5 %.2f, p95 %.2f)"
              % (np.median(ex), np.percentile(ex, 5), np.percentile(ex, 95)))
        sp = C.out("showers_%s.json" % cat)
        if os.path.exists(sp):
            real = json.load(open(sp))
            exr = np.array([(e["K"] - e["null_mean"]) / e["n"] for e in real])
            print("  (K - null)/n of the real showers: median %.2f (p5 %.2f, p95 %.2f)"
                  % (np.median(exr), np.percentile(exr, 5), np.percentile(exr, 95)))
            for key in ("p", "p_up"):
                for q in (0.05, 0.01):
                    t = np.quantile([g["hole"][key] for g in gs], q)
                    print("  real showers below the %g quantile of the placebo %s (%.1e): %d of %d (%.0f%%)"
                          % (q, key, t, sum(e[key] < t for e in real), len(real), 100 * np.mean([e[key] < t for e in real])))
            # the hole effect grows with the group size, and the placebo groups are smaller than the showers:
            # calibrate within size bins (threshold: the 5 % quantile of the placebo p_up of the bin)
            print("  by group size (p_up): placebo false positives at p_up < %g | real showers detected at p_up < %g |"
                  " real showers below the 5 %% quantile of the placebo p_up of the bin" % (ALPHA, ALPHA))
            tot = 0.0
            for lo, hi in ((10, 20), (20, 50), (50, 100), (100, 1001)):
                P = [g for g in gs if lo <= g["n"] < hi]
                R = [e for e in real if lo <= e["n"] < hi]
                if not P or not R:
                    continue
                t5 = np.quantile([g["hole"]["p_up"] for g in P], 0.05)
                det = np.mean([e["p_up"] < t5 for e in R])
                tot += det * len(R)
                print("    n %4d-%4d: placebo %3d, %3.0f%% | real %3d, %3.0f%% | %3.0f%% (threshold %.1e)"
                      % (lo, hi - 1, len(P), 100 * np.mean([g["hole"]["p_up"] < ALPHA for g in P]), len(R),
                         100 * np.mean([e["p_up"] < ALPHA for e in R]), 100 * det, t5))
            print("    all sizes, calibrated within bins: %.0f%% of the real showers" % (100 * tot / len(real)))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"inject": lambda: inject(a[1]), "random": lambda: random_groups(a[1]), "showers": lambda: showers(a[1]),
     "calibrate": lambda: calibrate(a[1], int(a[2]) if len(a) > 2 else 2000),
     "placebo": lambda: placebo(a[1], float(a[2]) if len(a) > 2 else 120.0), "summary": summary}[a[0]]()
