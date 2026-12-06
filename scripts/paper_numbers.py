"""Numbers of the paper that no other summary prints.

    python scripts/paper_numbers.py          everything below
    python scripts/paper_numbers.py law      observed D*(5000) and alpha (D_SH) per catalogue and band, and the
                                             ratio retrograde / near-ecliptic of D*(5000) for the five functions
    python scripts/paper_numbers.py compare  every generator on the round 2 splits: R, f5, nodes, joint test and
                                             D*(N) bias; the columns at R = 0.90 are printed by frontier.py summary
    python scripts/paper_numbers.py null     the 20 replicates of an observed sample used to calibrate the tests
    python scripts/paper_numbers.py mask     mean D*(N) bias, N = 5000-50 000, with and without the shower masks
    python scripts/paper_numbers.py dates    fraction of GMN 2023 meteors moved to another night by a date jitter
    python scripts/paper_numbers.py ks       K-S critical value, two samples of n against n and 5n (GMN 2025)
    python scripts/paper_numbers.py sources  radiants around the helion and antihelion sources, per catalogue
    python scripts/paper_numbers.py years    threshold bias with the three years of the confirmation as replicates
    python scripts/paper_numbers.py raking   iterations and tolerance of the calibration over all the evaluations
    python scripts/paper_numbers.py gamma    held-out likelihood against gamma, whole-catalogue fits of GMN
    python scripts/paper_numbers.py ellipse  elements computed with the fixed ellipse against the catalogued ones
    python scripts/paper_numbers.py lead     showers of the random group of GMN 2023 with the smallest p of Test I

dates, ks, sources, ellipse, and lead read the catalogues (SPORADIC_DATA), and lead also JENNISKENS_LIST; gamma reads
results/cv_*.json, made from the checkpoints of the fits (SPORADIC_MODELS) the first time; the rest, only results.
"""
import glob
import json
import os
import sys

import numpy as np

import common as C
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

CATS = ("cams", "gmn2023", "gmn2024", "gmn2025")
FUNCS = ("D_SH", "D_H", "rho_1", "rho_2", "D_N")


def load(name):
    with open(os.path.join(C.RESULTS, name)) as fh:
        return json.load(fh)


def law():
    """Table 4: D*_0 = D*(N_0 = 5000) and alpha of the observed thresholds, under each function."""
    for cat in CATS:
        r = load("law_%s.json" % cat)
        for f in FUNCS:
            for b in V.BANDS:
                c = r[f]["observed"]["curve"][b]
                print("%-8s %-6s %-8s D*(5000) = %.4f  alpha = %.3f" % (cat, f, b, c["5000"]["mean"], T.fit_law(c)["alpha"]))
        print("%-8s retrograde / near-ecliptic D*(5000): " % cat + "  ".join(
            "%s %.2f" % (f, r[f]["observed"]["curve"]["i>90"]["5000"]["mean"]
                         / r[f]["observed"]["curve"]["i<30"]["5000"]["mean"]) for f in FUNCS))


def _row(name, e):
    joint = np.mean([x["chi2"] <= 1.3 and max(x["twod"]) <= 1.5 for x in e])
    print("  %-13s R %.3f  f5 %4.1f%%  nodes %5.1f%%  joint %3.0f%%  D*(N) %s" % (
        name, np.mean([x["memorisation"] for x in e]), 100 * np.mean([x["frac_below_p5"] for x in e]),
        100 * np.mean([x["nodes"] for x in e]), 100 * joint,
        " / ".join("%+.1f" % np.mean([100 * (x["dstar_n"][b] - 1) for x in e]) for b in V.BANDS)))


def compare():
    for cat in ("cams", "gmn2023"):
        print(cat)
        _row("this work", load("round2_%s_0-20.json" % cat))
        for g in ("seed-based", "kdns", "element-kde", "shober", "shober-isj", "jopek-me4", "sol-shift",
                  "sol-shift-big", "sol-perm", "sol-uniform"):
            if os.path.exists(os.path.join(C.RESULTS, "compare_%s_%s_0-20.json" % (cat, g))):
                _row(g, load("compare_%s_%s_0-20.json" % (cat, g)))


def null():
    e = load("power_null_gmn2023_0-10.json")
    for lab, v in (("R", [x["memorisation"] for x in e]), ("f5 (%)", [100 * x["frac_below_p5"] for x in e]),
                   ("R at 1st pct", [x["mem_quantiles"]["1"] for x in e]), ("C2ST", [x["c2st_auc"] for x in e]),
                   ("chi2", [x["chi2"] for x in e])):
        print("  %-13s %.3f +- %.3f" % (lab, np.mean(v), np.std(v, ddof=1)))
    for b in V.BANDS:
        v = [100 * (x["dstar_n"][b] - 1) for x in e]
        print("  D*(N) %-8s %+.1f +- %.1f %%" % (b, np.mean(v), np.std(v, ddof=1)))


def mask():
    for y in ("2023", "2024", "2025"):
        d = load("showermask_gmn%s.json" % y)
        for c in d:
            o, s = d[c]["observed"]["curve"], d[c]["synthetic"]["curve"]
            v = [100 * (s[b][n]["mean"] / o[b][n]["mean"] - 1) for b in o for n in o[b] if n in s[b]]
            print("  GMN %s %-12s mean bias %+.1f %%  (%+.1f to %+.1f)  orbits masked %.1f %%"
                  % (y, c, np.mean(v), min(v), max(v), 100 * d[c]["observed"]["masked"]))


def dates():
    import pandas as pd
    t = pd.to_datetime(pd.read_csv(os.path.join(C.DATA, "gmn2023.csv"), usecols=["beg_utc"])["beg_utc"])
    x = ((t - pd.Timedelta(hours=12)) - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy() / 86400.0
    rng = np.random.default_rng(1)
    for s in (0.5, 1.0):
        d = rng.normal(0, s, len(x)) * 365.256363 / 360.0
        print("  jitter %.1f deg: %.0f %% of the meteors fall on another night (UTC dates - 12 h)"
              % (s, 100 * np.mean(np.floor(x + d) != np.floor(x))))


def ks(n=29015, reps=200):
    import pandas as pd
    A = pd.read_csv(os.path.join(C.DATA, "gmn2025.csv"), usecols=V.COLS)[V.COLS].to_numpy(float)
    rng = np.random.default_rng(20261202)

    def dist(x, y):
        x, y = np.sort(x), np.sort(y)
        z = np.concatenate([x, y])
        return np.max(np.abs(np.searchsorted(x, z, "right") / len(x) - np.searchsorted(y, z, "right") / len(y)))
    d1, d5 = [], []
    for _ in range(reps):
        p = rng.permutation(len(A))[:7 * n]
        a, b, c = A[p[:n]], A[p[n:2 * n]], A[p[2 * n:]]
        d1.append([dist(a[:, k], b[:, k]) for k in range(A.shape[1])])
        d5.append([dist(a[:, k], c[:, k]) for k in range(A.shape[1])])
    r = np.percentile(d1, 95, axis=0) / np.percentile(d5, 95, axis=0)
    print("  95th percentile, n against n over n against 5n: mean %.2f (%.2f to %.2f); theory %.2f"
          % (r.mean(), r.min(), r.max(), np.sqrt(2 / 1.2)))


def sources(radius=20.0):
    """Centres (Sun-centred longitude, latitude) of the corrected CMOR sources: Campbell-Brown (2008), Table 1."""
    import pandas as pd
    centres = dict(helion=(342.0, 0.2), antihelion=(196.0, 0.2))
    for cat in ("cams", "confirm/gmn2020", "confirm/gmn2021", "confirm/gmn2022", "gmn2023", "gmn2024", "gmn2025"):
        d = pd.read_csv(os.path.join(C.DATA, cat + ".csv"), usecols=["lam_sc", "beta_g"])
        lam, beta = np.radians(d["lam_sc"].to_numpy(float)), np.radians(d["beta_g"].to_numpy(float))
        n = {}
        for k, (l0, b0) in centres.items():
            l0, b0 = np.radians(l0), np.radians(b0)
            c = np.sin(beta) * np.sin(b0) + np.cos(beta) * np.cos(b0) * np.cos(lam - l0)
            n[k] = int(np.sum(c > np.cos(np.radians(radius))))
        print("  %-8s %7d orbits  within %g deg: helion %4d  antihelion %6d  ratio %.2f %%" % (
            os.path.basename(cat), len(d), radius, n["helion"], n["antihelion"], 100 * n["helion"] / n["antihelion"]))


def years():
    from scipy import stats
    ev = {y: load("confirm/eval_gmn%s_0-20.json" % y) for y in ("2020", "2021", "2022")}
    t = stats.t.ppf(0.975, len(ev) - 1)
    for k, name in (("dstar4000", "N = 4000"), ("dstar_n", "N = partition")):
        for b in V.BANDS:
            v = np.array([np.mean([100 * (e[k][b] - 1) for e in es]) for es in ev.values()])
            h = t * v.std(ddof=1) / np.sqrt(len(v))
            print("  %-13s %-8s yearly means %s  mean %+.1f  95 %% interval [%+.1f, %+.1f] %%"
                  % (name, b, "  ".join("%+.1f" % x for x in v), v.mean(), v.mean() - h, v.mean() + h))


def raking():
    d = []
    for f in sorted(glob.glob(os.path.join(C.RESULTS, "round*_*.json"))
                    + glob.glob(os.path.join(C.RESULTS, "confirm", "eval_*.json"))):
        with open(f) as fh:
            d += [c for e in json.load(fh) for c in e.get("calibration") or []]
    it = np.array([c["iterations"] for c in d])
    print("  %d calibrations: %d to %d iterations (median %d); largest deviation of a bin proportion %.1e"
          % (len(d), it.min(), it.max(), np.median(it), max(c["max_dev"] for c in d)))


def gamma():
    for cat in ("gmn2023", "gmn2024", "gmn2025"):
        path = os.path.join(C.RESULTS, "cv_%s.json" % cat)
        if not os.path.exists(path):
            sc = {}
            for f in glob.glob(os.path.join(C.MODELS, "ckpt_%s" % cat, "cv_*.jsonl")):
                with open(f) as fh:
                    for line in fh:
                        r = json.loads(line)
                        for a, fold, v in r["out"]:
                            sc.setdefault((r["hd"], r["hs"], a), []).append(v)
            C.dump(dict(columns=["hd", "hs", "gamma", "mean held-out log-likelihood"],
                        rows=[list(k) + [float(np.mean(v))] for k, v in sorted(sc.items())]), path)
        rows = load("cv_%s.json" % cat)["rows"]
        gs = sorted({r[2] for r in rows})
        prof = [max(r[3] for r in rows if r[2] == g) for g in gs]
        c2, c1, c0 = np.polyfit(gs[:3], prof[:3], 2)
        print("  %s profile over (h_d, h_s): %s; vertex of the parabola through the three lowest: gamma = %.2f"
              % (cat, "  ".join("%.3f %+.4f" % (g, p - max(prof)) for g, p in zip(gs, prof)), -c1 / (2 * c2)))


def ellipse():
    import pandas as pd
    from sporadic_bg import geometry as G
    for cat in ("cams", "gmn2023", "gmn2025"):
        d = pd.read_csv(os.path.join(C.DATA, cat + ".csv"),
                        usecols=["lam_sc", "beta_g", "vg", "sol", "q", "e", "i", "inva"])
        el = G.geo_to_elements(*(d[c].to_numpy(float) for c in ("lam_sc", "beta_g", "vg", "sol")))
        print("  %-8s |difference|, median and 99th percentile: " % cat + "  ".join(
            "%s %.1e %.1e" % ((k,) + tuple(np.nanpercentile(np.abs(np.asarray(el[k]) - d[k].to_numpy(float)), (50, 99))))
            for k in ("q", "e", "i", "inva")))


def lead(cat="gmn2023"):
    import injection as I
    import showermask as SM
    from sporadic_bg import metrics as M
    c = min(load("random_groups_%s.json" % cat), key=lambda e: e["plain"]["p"])["centre"]
    sh = SM.showers()
    _, tr, _, _ = I.split0(cat)
    X = tr[I.EL].to_numpy(float)
    order = np.argsort(M.d_sh(X[c:c + 1], X)[0])
    for m in I.MS:
        g = tr.iloc[order[:m]]
        n = {"%s %d" % (d.code.iloc[0], k): int(SM.mask(g, d).sum()) for k, d in sh.groupby("iau")}
        print("  %s centre %d, M = %d: %d members inside listed showers; %s" % (
            cat, c, m, SM.mask(g, sh).sum(), ", ".join("%s: %d" % x for x in sorted(n.items(), key=lambda x: -x[1])[:2])))


STEPS = dict(law=law, compare=compare, null=null, mask=mask, dates=dates, ks=ks, sources=sources, years=years,
             raking=raking, gamma=gamma, ellipse=ellipse, lead=lead)

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print("== %s" % k)
        STEPS[k]()
