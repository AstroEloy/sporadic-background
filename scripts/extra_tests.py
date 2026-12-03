"""Further tests on the splits of the second round (CAMS and GMN 2023), with
the generator refitted on each training half.

    python scripts/extra_tests.py functions cams|gmn2023 K0 K1
        thresholds under D_SH, D_H, rho_1, rho_2 and D_N per band (N = 4000, 4
        subsamples, and N = band size); the nearest-neighbour statistics of
        Jopek (2021), NN_N and H_N, and OS_N (Vida et al. 2017); D*(2000) per
        quarter of solar longitude
    python scripts/extra_tests.py sensitivity cams|gmn2023
        splits 0 and 1, six variants of the fixed settings against the base
        with the same draws: raking bins 50/200 (100), pool 10x/40x (20x),
        date jitter 0.25/1 deg (0.5)
    python scripts/extra_tests.py closeness cams|gmn2023 K0 K1
        R, f_5 and R at the 1st percentile under the five functions, with the
        synthetic sample of the evaluation (validation.evaluate)
    python scripts/extra_tests.py summary
"""
import glob
import sys
import time
from multiprocessing import Pool

import numpy as np

import common as C
from sporadic_bg import metrics as M
from sporadic_bg import thresholds as T
from sporadic_bg import validation as V

N4K, NSEASON, REPS = 4000, 2000, 4
VARIANTS = [("base", {}), ("bins 50", dict(bins=50)), ("bins 200", dict(bins=200)),
            ("pool 10", dict(pool=10)), ("pool 40", dict(pool=40)),
            ("date 0.25", dict(sol_jitter=0.25)), ("date 1", dict(sol_jitter=1.0))]


def dstar(X, inc, sel, n, key, reps):
    Xb = X[sel(inc)] if sel is not None else X
    n = min(n, len(Xb))
    v = []
    for r in range(reps):
        idx = np.random.default_rng(V.seed(*key, r)).choice(len(Xb), n, replace=False)
        v.append(float(np.percentile(T.nn_within(Xb[idx], key[1]), 5.0)))
        if n == len(Xb):
            break
    return float(np.mean(v)), n


def one(tag, tr, te):
    t = time.time()
    m = C.fitted(tag, tr)
    S = m.sample(len(te), np.random.default_rng(V.seed("extra", tag)))
    r = dict(tag=tag, widths=m.widths, thresholds={})
    for f in T.FUNCS:
        Xo, io = T.coords(te, f)
        Xs, is_ = T.coords(S, f)
        r["thresholds"][f] = {}
        for b, sel in V.BANDS.items():
            o4, _ = dstar(Xo, io, sel, N4K, (tag, f, "obs4k", b), REPS)
            s4, _ = dstar(Xs, is_, sel, N4K, (tag, f, "syn4k", b), REPS)
            nb = min(int(sel(io).sum()), int(sel(is_).sum()))
            on, _ = dstar(Xo, io, sel, nb, (tag, f, "obsN", b), 1)
            sn, _ = dstar(Xs, is_, sel, nb, (tag, f, "synN", b), 1)
            r["thresholds"][f][b] = dict(obs4000=o4, syn4000=s4, obsN=on, synN=sn, n=nb)
    eo, es, et = V.E(te), V.E(S), V.E(tr)
    nn_o, h_o = V.nn_stats(eo)
    nn_s, h_s = V.nn_stats(es)
    r["jopek"] = dict(NN_obs=nn_o, NN_syn=nn_s, H_obs=h_o, H_syn=h_s,
                      OS_to_syn=V.cross_stats(eo, es), OS_to_train=V.cross_stats(eo, et))
    r["season"] = {}
    for qd in range(4):
        so = (te.sol.to_numpy(float) // 90) == qd
        ss = (S.sol.to_numpy(float) // 90) == qd
        n = min(NSEASON, int(so.sum()), int(ss.sum()))
        o, _ = dstar(eo[so], None, None, n, (tag, "D_SH", "season obs", qd), REPS)
        s, _ = dstar(es[ss], None, None, n, (tag, "D_SH", "season syn", qd), REPS)
        r["season"]["Q%d" % (qd + 1)] = dict(obs=o, syn=s, n=n)
    r["total_s"] = time.time() - t
    print(tag, "done in %.0f s" % r["total_s"], flush=True)
    return r


def functions(cat, k0, k1):
    res, path = [], C.out("extra_%s_%d-%d.json" % (cat, k0, k1))
    for tag, tr, te, _ in C.round2_cases(cat, k0, k1):
        res.append(one(tag, tr, te))
        C.dump(res, path)


_X = {}


def _init(X, fname):
    _X.update(X=X, f=M.FUNCS[fname])


def _cross_rows(Q):
    return _X["f"](Q, _X["X"]).min(1)


def nn_cross(Q, X, fname, chunk=100):
    """Distance from every row of Q to the nearest row of X under fname."""
    with Pool(T.PROCS, initializer=_init, initargs=(X, fname)) as p:
        return np.concatenate(p.map(_cross_rows, [Q[s:s + chunk] for s in range(0, len(Q), chunk)], chunksize=4))


def closeness(cat, k0, k1):
    res, path = [], C.out("closeness_%s_%d-%d.json" % (cat, k0, k1))
    for tag, tr, te, _ in C.round2_cases(cat, k0, k1):
        m = C.fitted(tag, tr)
        S = m.sample(len(te), np.random.default_rng(V.seed(tag, "S")))
        r = dict(tag=tag)
        for f in T.FUNCS:
            Xt, Xe, Xs = (T.coords(d, f)[0] for d in (tr, te, S))
            ab, sb = nn_cross(Xe, Xt, f), nn_cross(Xs, Xt, f)
            r[f] = dict(R=float(np.median(sb) / np.median(ab)), f5=float(np.mean(sb < np.percentile(ab, 5))),
                        R_p1=float(np.percentile(sb, 1) / np.percentile(ab, 1)))
            print(tag, f, "R %.3f  f5 %.1f %%" % (r[f]["R"], 100 * r[f]["f5"]), flush=True)
        res.append(r)
        C.dump(res, path)


def sensitivity(cat):
    null = C.null(cat)
    res, path = [], C.out("sensitivity_%s.json" % cat)
    for tag, tr, te, fl in C.round2_cases(cat, 0, 2):
        m = C.fitted(tag, tr)
        for name, kw in VARIANTS:
            model = m.model.variant(**kw) if kw else m.model
            r = V.evaluate("%s | %s" % (tag, name), tr, te, fl, null, model=model, seed_tag=tag)
            r.update(case=tag, variant=name)
            res.append(r)
            C.dump(res, path)


def summary():
    for cat in ("cams", "gmn2023"):
        ev = [e for f in sorted(glob.glob(C.out("extra_%s_*.json" % cat))) for e in C.json.load(open(f))]
        if ev:
            print("\n%s: %d splits, synthetic against the held-out half" % (cat, len(ev)))
            for f in T.FUNCS:
                row = []
                for b in V.BANDS:
                    r4 = [e["thresholds"][f][b]["syn4000"] / e["thresholds"][f][b]["obs4000"] - 1 for e in ev]
                    rn = [e["thresholds"][f][b]["synN"] / e["thresholds"][f][b]["obsN"] - 1 for e in ev]
                    row.append("%s %+.1f%%/%+.1f%%" % (b, 100 * np.mean(r4), 100 * np.mean(rn)))
                print("  %-6s D*(4000)/D*(N) bias: %s" % (f, "   ".join(row)))
            j = {k: np.array([e["jopek"][k] for e in ev]) for k in ev[0]["jopek"]}
            print("  NN_N syn/obs %.3f +- %.3f | H_N syn-obs %+.3f | OS_N to synthetic / to training half %.3f +- %.3f"
                  % (np.mean(j["NN_syn"] / j["NN_obs"]), np.std(j["NN_syn"] / j["NN_obs"]),
                     np.mean(j["H_syn"] - j["H_obs"]), np.mean(j["OS_to_syn"] / j["OS_to_train"]),
                     np.std(j["OS_to_syn"] / j["OS_to_train"])))
            print("  seasons D*(2000) bias: " + "  ".join(
                "%s %+.1f%%" % (q, 100 * np.mean([e["season"][q]["syn"] / e["season"][q]["obs"] - 1 for e in ev]))
                for q in ev[0]["season"]))
        ev = [e for f in sorted(glob.glob(C.out("closeness_%s_*.json" % cat))) for e in C.json.load(open(f))]
        if ev:
            print("\n%s: closeness to the input orbits under the five functions, %d splits" % (cat, len(ev)))
            for f in T.FUNCS:
                print("  %-6s R %.3f  f5 %.1f %%  R at the 1st percentile %.2f" % (
                    (f,) + tuple(s * np.mean([e[f][k] for e in ev]) for k, s in (("R", 1), ("f5", 100), ("R_p1", 1)))))
        p = C.out("sensitivity_%s.json" % cat)
        if glob.glob(p):
            ev = C.json.load(open(p))
            base = {e["case"]: e for e in ev if e["variant"] == "base"}
            print("\n%s sensitivity (differences from the base, same draws)" % cat)
            for name, _ in VARIANTS:
                vs = [e for e in ev if e["variant"] == name and e["case"] in base]
                d = [np.mean([e[k][b] - base[e["case"]][k][b] for e in vs]) for k in ("dstar4000", "dstar_n")
                     for b in V.BANDS]
                dm = np.mean([e["memorisation"] - base[e["case"]]["memorisation"] for e in vs])
                print("  %-10s memorisation %+.3f | max |dD*| %.1f points" % (name, dm, 100 * max(map(abs, d))))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"functions": lambda: functions(a[1], int(a[2]), int(a[3])), "sensitivity": lambda: sensitivity(a[1]),
     "closeness": lambda: closeness(a[1], int(a[2]), int(a[3])), "summary": summary}[a[0]]()
