"""The bandwidth rule against the optimum of the constrained problem (GMN 2023, where the limit on R is active).

The generator maximises the held-out likelihood over (h_d, h_s, gamma) and then raises h_d alone, with h_s and gamma
at their optimum, until R_int >= tau. Here h_s and gamma vary too: for each pair of GRID, h_d is the lowest value of
the rule's own ladder (steps of 5 %) with R_int >= tau, on the same internal splits and draws. Each solution gets its
held-out likelihood (the 5-fold cross-validation of the fit) and the evaluation of round 2. The rule is the solution
at the optimal (h_s, gamma); the constrained optimum is the one with the largest likelihood.

    python scripts/joint_widths.py run cams|gmn2023 K      split K of round 2
    python scripts/joint_widths.py summary
"""
import glob
import json
import os
import sys

import numpy as np

import common as C
from sporadic_bg import calibration as CB
from sporadic_bg import density as GS
from sporadic_bg import generator as GEN
from sporadic_bg import validation as V

GRID = [(hs, a) for hs in (0.12, 0.18, 0.27) for a in (0.25, 0.375, 0.5)]
M_MIN, M_MAX = -12, 14
TAU = GEN.TAU


def nearest_median(Q, X, chunk=400):
    """Median nearest-neighbour D_SH, as validation.nearest but without starting a pool for every call."""
    Q, X = np.ascontiguousarray(V.E(Q), np.float32), np.ascontiguousarray(V.E(X), np.float32)
    V._init(Q, X, False)
    return float(np.median(np.concatenate([V._rows((s, min(s + chunk, len(Q))))[1]
                                           for s in range(0, len(Q), chunk)]).astype(float)))


class Internal:
    """R_int of a set of bandwidths, on the internal splits of the fit (generator._internal_memorisation)."""

    def __init__(self, df):
        self.df, self.gen, self.a = df, GEN.SporadicBackground(procs=C.PROCS), {}

    def split(self, r):
        idx = np.random.default_rng(V.seed(GEN._KEY_SPLIT, 0, r)).permutation(len(self.df))
        nv = min(len(self.df) // 5, GEN.N_VAL)
        return self.df.iloc[idx[:nv]], self.df.iloc[idx[nv:]]

    def __call__(self, hd, hs, alpha):
        out = []
        for r in range(GEN.N_INT):
            hold, fit = self.split(r)
            if r not in self.a:
                self.a[r] = nearest_median(hold, fit)
            g = CB.Raked(self.gen._kde(False, hd=hd, hs=hs, alpha=alpha)).fit(fit)
            S = g.sample(len(hold), np.random.default_rng(V.seed(GEN._KEY_SAMPLE, 0, r)))
            out.append(nearest_median(S, fit) / self.a[r])
        return float(np.mean(out)), out


def likelihood(df, hd, hs, alpha):
    k = GS.SphereKDE(procs=C.PROCS, nfold=5, grid_d=(hd,), grid_s=(hs,), grid_a=(alpha,)).fit(df)
    return k.cv[(hd, hs, alpha)]


def run(cat, k):
    path = C.out("joint_%s_k%d.json" % (cat, k))
    res = json.load(open(path)) if os.path.exists(path) else {}
    tag, tr, te, fl = next(C.round2_cases(cat, k, k + 1))
    m0 = C.fitted(tag, tr)
    opt = m0.optimum
    rint = Internal(tr)
    if "optimum" not in res:
        check = rint(*(m0.path[0][k] for k in ("hd", "hs", "alpha")))[0]
        assert abs(check - m0.path[0]["memorisation"]) < 1e-12, (check, m0.path[0]["memorisation"])
        res["optimum"] = dict(opt, loglik=likelihood(tr, opt["hd"], opt["hs"], opt["alpha"]), R_int=check)
        res["rule"] = dict(m0.widths, steps=len(m0.path) - 1)
        res["solutions"] = []
        C.dump(res, path)
        print(tag, "R_int of the optimum reproduced: %.4f" % check, flush=True)
    null = C.null(cat)
    done = {(s["hs"], s["alpha"]) for s in res["solutions"]}
    for hs, a in GRID:
        if (hs, a) in done:
            continue
        seen = {}

        def value(m):
            if m not in seen:
                seen[m] = rint(opt["hd"] * GEN.STEP ** m, hs, a)[0]
                print("  h_s %.2f gamma %.3f step %+d: R_int %.4f" % (hs, a, m, seen[m]), flush=True)
            return seen[m]
        lo, hi, m = None, None, 3                        # largest step below tau, smallest step at or above it
        while lo is None or hi is None or hi - lo > 1:
            if value(m) >= TAU:
                hi = m if hi is None else min(hi, m)
            else:
                lo = m if lo is None else max(lo, m)
            if hi is None:
                m = lo + max(1, round((TAU - seen[lo]) / 0.012))         # R_int rises by about 0.012 per step
            elif lo is None:
                m = hi - max(1, round((seen[hi] - TAU) / 0.012))
            else:
                m = (lo + hi) // 2
            if not M_MIN <= m <= M_MAX:
                raise RuntimeError("no step of the ladder reaches tau for h_s %.2f gamma %.3f" % (hs, a))
        m = hi
        hd = opt["hd"] * GEN.STEP ** m
        model = CB.Raked(rint.gen._kde(False, hd=hd, hs=hs, alpha=a)).fit(tr)
        ev = V.evaluate(tag, tr, te, fl, null, model)
        res["solutions"].append(dict(hd=hd, hs=hs, alpha=a, step=m, R_int=seen[m], loglik=likelihood(tr, hd, hs, a),
                                     path={str(x): y for x, y in sorted(seen.items())},
                                     R=ev["memorisation"], f5=ev["frac_below_p5"], chi2=ev["chi2"], twod=max(ev["twod"]),
                                     dstar4000=ev["dstar4000"], dstar_n=ev["dstar_n"]))
        C.dump(res, path)


def summary():
    for path in sorted(glob.glob(C.out("joint_*.json"))):
        r = json.load(open(path))
        o, w, sol = r["optimum"], r["rule"], r["solutions"]
        base = [s for s in sol if s["hs"] == o["hs"] and s["alpha"] == o["alpha"]]
        best = max(sol, key=lambda s: s["loglik"])
        print("\n%s: likelihood optimum h_d %.3f h_s %.2f gamma %.3f (R_int %.3f, log-likelihood %.4f); rule: h_d %.4f"
              % (os.path.basename(path), o["hd"], o["hs"], o["alpha"], o["R_int"], o["loglik"], w["hd"]))
        for s in sorted(sol, key=lambda s: -s["loglik"]):
            print("  h_s %.2f gamma %.3f h_d %.4f (step %+d) R_int %.3f  log-likelihood - optimum %+.4f  R %.3f  f5 %.1f %%"
                  "  D*(4000) %s  D*(N) %s %%%s" % (
                      s["hs"], s["alpha"], s["hd"], s["step"], s["R_int"], s["loglik"] - o["loglik"], s["R"], 100 * s["f5"],
                      " / ".join("%+.1f" % (100 * (s["dstar4000"][b] - 1)) for b in V.BANDS),
                      " / ".join("%+.1f" % (100 * (s["dstar_n"][b] - 1)) for b in V.BANDS),
                      "  <- rule" if s in base else ""))
        if base:
            print("  the constrained optimum is better than the rule by %.4f per orbit (the limit costs %.4f)"
                  % (best["loglik"] - base[0]["loglik"], o["loglik"] - base[0]["loglik"]))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run(a[1], int(a[2])), "summary": summary}[a[0]]()
