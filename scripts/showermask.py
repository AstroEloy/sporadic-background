"""Shower residue in the sporadic catalogues: D* with the orbits
that fall inside a listed shower masked out, in the catalogue and in the
synthetic sample of the whole-catalogue model alike, against placebo masks
whose activity windows are shifted by 120 and 240 deg.

Mask (as in the pre-registered option C of the development): an orbit
belongs to a shower of the Jenniskens (2023) list if its solar longitude is
in the activity window, its Sun-centred radiant within R = 3 deg of the
drifting radiant and v_g within 10 %.

    JENNISKENS_LIST=Jenniskens-2023-listofshowers1.txt python scripts/showermask.py run CAT
    python scripts/showermask.py summary
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import common as C
from sporadic_bg import generator as GEN
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

NS, REPS, R_MASK, VG_TOL, NO_WINDOW = (5000, 10000, 20000, 50000), 4, 3.0, 0.10, 3.0
VIDEO = dict(frm=10, to=11, peak=12, lam=17, dlam=18, bet=19, dbet=20, vg=21, dvg=22)
RADAR = dict(frm=58, to=59, peak=60, lam=65, dlam=66, bet=67, dbet=68, vg=69, dvg=70)
CONDS = (("none", None), ("real", 0.0), ("placebo+120", 120.0), ("placebo+240", 240.0))


def showers():
    txt = open(os.environ["JENNISKENS_LIST"], "rb").read().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    rows = []
    for line in txt.split("\n")[1:]:
        c = line.split("\t")
        if len(c) < 71:
            continue

        def num(k):
            try:
                return float(c[k])
            except ValueError:
                return np.nan
        for src, cols in (("video", VIDEO), ("radar", RADAR)):
            v = {k: num(j) for k, j in cols.items()}
            if np.isfinite([v["peak"], v["lam"], v["bet"], v["vg"]]).all():
                break
        else:
            continue
        for k in ("dlam", "dbet", "dvg"):
            v[k] = 0.0 if not np.isfinite(v[k]) else v[k]
        if not (np.isfinite(v["frm"]) and np.isfinite(v["to"])):
            v["frm"], v["to"] = v["peak"] - NO_WINDOW, v["peak"] + NO_WINDOW
        rows.append(dict(iau=int(num(2)) if np.isfinite(num(2)) else -1, code=c[3], src=src, **v))
    return pd.DataFrame(rows)


def mask(df, sh, radius=R_MASK, shift=0.0):
    sol = df.sol.to_numpy(float)
    lam, bet, vg = np.radians(df.lam_sc.to_numpy(float)), np.radians(df.beta_g.to_numpy(float)), df.vg.to_numpy(float)
    out = np.zeros(len(df), bool)
    cr = np.cos(np.radians(radius))
    for s in sh.itertuples():
        frm, to, peak = (s.frm + shift) % 360, (s.to + shift) % 360, (s.peak + shift) % 360
        j = np.flatnonzero(((sol - frm) % 360 <= (to - frm) % 360) & ~out)
        if not len(j):
            continue
        ds = (sol[j] - peak + 180) % 360 - 180
        L, B = np.radians(s.lam + s.dlam * ds), np.radians(s.bet + s.dbet * ds)
        Vv = s.vg + s.dvg * ds
        cosd = np.sin(bet[j]) * np.sin(B) + np.cos(bet[j]) * np.cos(B) * np.cos(lam[j] - L)
        out[j[(cosd >= cr) & (np.abs(vg[j] - Vv) <= VG_TOL * Vv)]] = True
    return out


def run(cat):
    import application as APP
    path = C.out("showermask_%s.json" % cat)
    res = json.load(open(path)) if os.path.exists(path) else {}
    sh = showers()
    obs = C.catalogue(cat)
    syn = GEN.load(APP.model_path(cat)).sample(min(3 * len(obs), 400000), np.random.default_rng(V.seed("mask", cat)))
    for name, shift in CONDS:
        if name in res:
            continue
        r = {}
        for src, df in (("observed", obs), ("synthetic", syn)):
            keep = np.ones(len(df), bool) if shift is None else ~mask(df, sh, shift=shift)
            X, inc = T.coords(df[keep], "D_SH")
            r[src] = dict(masked=float(1 - keep.mean()), curve=T.dstar_curve(X, inc, ("mask", "D_SH", cat, name, src), ns=NS, reps=REPS))
        res[name] = r
        C.dump(res, path)
        print(cat, name, "masked obs %.2f%% syn %.2f%%" % (100 * r["observed"]["masked"], 100 * r["synthetic"]["masked"]),
              flush=True)


def summary():
    for p in sorted(glob.glob(C.out("showermask_*.json"))):
        res = json.load(open(p))
        print("\n%s: synthetic/observed - 1 by band and N (masked fraction obs/syn)" % os.path.basename(p))
        for name in res:
            o, s = res[name]["observed"], res[name]["synthetic"]
            print("  %-12s (%.2f%%/%.2f%%)" % (name, 100 * o["masked"], 100 * s["masked"]))
            for b in V.BANDS:
                print("    %-8s %s" % (b, " ".join("%s:%+.1f%%" % (n, 100 * (s["curve"][b][n]["mean"] / o["curve"][b][n]["mean"] - 1))
                                                    for n in o["curve"][b] if n in s["curve"][b])))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run(a[1]), "summary": summary}[a[0]]()
