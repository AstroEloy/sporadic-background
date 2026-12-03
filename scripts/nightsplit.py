"""Splits by night instead of by orbit: orbits of one night (or of
one 10-day block) all fall in the same half, so near-identical orbits of the
same night cannot sit on both sides of a split. The generator is refitted on
each training part and judged by the same battery, with a K-S null built
from block splits as well.

    CAMS_RAW=CAMS-v2-2013.csv python scripts/nightsplit.py run cams|gmn2023 night|10d K0 K1
    CAMS_RAW=... python scripts/nightsplit.py floor cams|gmn2023 night|10d K0 K1
        the null of the memorisation ratio under the block split.
        With whole nights (or blocks) apart, the test orbits are further from
        the training orbits than any sample of the training nights is, so the
        ratio of an independent REAL sample of the training nights is below 1.
        For GMN that sample is the floor sample (same nights, disjoint from the
        training orbits); for CAMS, which has no spare orbits, the training half
        is split in two and one part is judged against the other.
    python scripts/nightsplit.py summary

Nights: the UTC date for CAMS (California: local nights fall inside one UTC
date); for GMN the date of (begin time - 12 h), which is the local night in
Europe but not everywhere (6.3 % of the GMN 2023 orbits, 15 % of
those from Asia and Oceania, get the key of another night, a partial leak).
10-day blocks: solar longitude in 10-degree bins (and year for CAMS).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import common as C
from sporadic_bg import catalogues as CAT
from sporadic_bg import validation as V


def keys(df, cat, kind):
    if cat == "cams":
        raw = pd.read_csv(os.environ["CAMS_RAW"], skiprows=6, header=None, usecols=[0, 2], names=["id", "date"])
        date = df.id.map(dict(zip(raw.id, raw.date)))
        assert date.notna().all()
        if kind == "night":
            return date.to_numpy()
        year = date.str.split("-").str[2].astype(int).to_numpy()
        return (year * 100 + (df.sol.to_numpy(float) // 10)).astype(int)
    if kind == "night":
        return np.floor((CAT._seconds(df.beg_utc) - 43200) / 86400).astype(np.int64)
    return (df.sol.to_numpy(float) // 10).astype(int)


def halves(df, kv, key):
    u = np.unique(kv)
    p = np.random.default_rng(V.seed(*key)).permutation(len(u))
    tr_keys = set(u[p[:len(u) // 2]].tolist())
    m = np.array([k in tr_keys for k in kv])
    return df[m].reset_index(drop=True), df[~m].reset_index(drop=True)


def cases(cat, kind, k0, k1):
    full = C.catalogue(cat)
    kv = keys(full, cat, kind)
    for k in range(k0, k1):
        key = ("nightsplit", cat, kind, k)
        Th, Eh = halves(full, kv, key)
        if cat == "cams":
            yield "night %s %s k%d" % (cat, kind, k), Th, Eh, Th
        else:
            q = np.random.default_rng(V.seed(*key, "sub")).permutation(len(Th))
            tr, fl = Th.iloc[q[:C.N_GMN]].reset_index(drop=True), Th.iloc[q[C.N_GMN:2 * C.N_GMN]].reset_index(drop=True)
            te = Eh.sample(C.N_GMN, random_state=V.seed(*key, "test") % 2 ** 31).reset_index(drop=True)
            yield "night %s %s k%d" % (cat, kind, k), tr, te, fl


def null(cat, kind, reps=100):
    path = C.out("null_block_%s_%s.json" % (cat, kind))
    if os.path.exists(path):
        return json.load(open(path))
    full = C.catalogue(cat)
    kv = keys(full, cat, kind)
    D = {c: [] for c in V.COLS}
    for r in range(reps):
        A, B = halves(full, kv, ("null block", cat, kind, r))
        if cat != "cams":
            A = A.sample(C.N_GMN, random_state=r)
            B = B.sample(C.N_GMN, random_state=r + 1000)
        for c in V.COLS:
            D[c].append(stats.ks_2samp(A[c], B[c]).statistic)
    res = {c: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95))) for c, v in D.items()}
    C.dump(res, path)
    return res


def run(cat, kind, k0, k1):
    nl = null(cat, kind)
    path = C.out("nightsplit_%s_%s_%d-%d.json" % (cat, kind, k0, k1))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {r["tag"] for r in res}
    for tag, tr, te, fl in cases(cat, kind, k0, k1):
        if tag in done:
            continue
        m = C.fitted(tag, tr)
        r = V.evaluate(tag, tr, te, fl, nl, model=m)
        r.update(widths=m.widths, path=m.path, train_D=C.ks_train(te, tr), n_train=len(tr), n_test=len(te))
        r.pop("calibration", None)
        res.append(r)
        C.dump(res, path)


def floor(cat, kind, k0, k1):
    path = C.out("nightsplit_floor_%s_%s_%d-%d.json" % (cat, kind, k0, k1))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {r["tag"] for r in res}
    for tag, tr, te, fl in cases(cat, kind, k0, k1):
        if tag in done:
            continue
        if cat == "cams":
            q = np.random.default_rng(V.seed(tag, "floor")).permutation(len(tr))
            ref, real = tr.iloc[q[:len(tr) // 2]], tr.iloc[q[len(tr) // 2:]]
        else:
            ref, real = tr, fl
        ab = V.nearest(V.E(te), V.E(ref)).astype(float)
        fb = V.nearest(V.E(real), V.E(ref)).astype(float)
        res.append(dict(tag=tag, n_ref=len(ref), n_real=len(real),
                        real_memorisation=float(np.median(fb) / np.median(ab)),
                        real_close=float(np.mean(fb < np.percentile(ab, 5)))))
        C.dump(res, path)
        print(res[-1], flush=True)


def summary():
    for cat in ("cams", "gmn2023"):
        for kind in ("night", "10d"):
            ev = [e for f in sorted(glob.glob(C.out("nightsplit_%s_%s_*.json" % (cat, kind)))) for e in json.load(open(f))]
            if not ev:
                continue
            base = [e for f in sorted(glob.glob(C.out("round2_%s_*.json" % cat))) for e in json.load(open(f))]
            print("\n%s split by %s (%d splits) | random splits of round 2 (%d)" % (cat, kind, len(ev), len(base)))
            for name, es in (("by " + kind, ev), ("random", base)):
                if not es:
                    continue
                print("  %-10s memorisation %.3f (min %.3f) close %.1f%% | D*4000 %s | D*N %s | h_d %s" % (
                    name, np.mean([e["memorisation"] for e in es]), min(e["memorisation"] for e in es),
                    100 * np.mean([e["frac_below_p5"] for e in es]),
                    " ".join("%+.1f" % (100 * (np.mean([e["dstar4000"][b] for e in es]) - 1)) for b in V.BANDS),
                    " ".join("%+.1f" % (100 * (np.mean([e["dstar_n"][b] for e in es]) - 1)) for b in V.BANDS),
                    ",".join(sorted({"%.4f" % e["widths"]["hd"] for e in es if "widths" in e}))))
            fl = {r["tag"]: r for f in sorted(glob.glob(C.out("nightsplit_floor_%s_%s_*.json" % (cat, kind))))
                  for r in json.load(open(f))}
            pairs = [(e, fl[e["tag"]]) for e in ev if e["tag"] in fl]
            if pairs:
                g = np.array([e["memorisation"] for e, _ in pairs])
                r = np.array([f["real_memorisation"] for _, f in pairs])
                print("  null under the block split (%d splits): a real sample of the training nights gives "
                      "memorisation %.3f (%.3f-%.3f), close %.1f%%; generator / real %.3f (min %.3f); close %.1f%% vs %.1f%%"
                      % (len(pairs), r.mean(), r.min(), r.max(), 100 * np.mean([f["real_close"] for _, f in pairs]),
                         np.mean(g / r), np.min(g / r), 100 * np.mean([e["frac_below_p5"] for e, _ in pairs]),
                         100 * np.mean([f["real_close"] for _, f in pairs])))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run(a[1], a[2], int(a[3]), int(a[4])), "floor": lambda: floor(a[1], a[2], int(a[3]), int(a[4])),
     "summary": summary}[a[0]]()
