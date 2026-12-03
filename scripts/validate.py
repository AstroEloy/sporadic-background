"""The two confirmation rounds of the paper, with criteria fixed in advance.

Round 1: 20 evaluations per catalogue (10 splits, each in both directions) on
CAMS, GMN 2025 and GMN 2024, each fitted on 29 015 orbits; plus scale
(training on 100 000 orbits and on half of GMN 2025) and twice the training
size. Round 2: 20 independent splits (one direction) on CAMS and GMN 2023.

Criteria (each catalogue on its own):
    C1a   each marginal below the null p95 in >= 80 % of evaluations (round 1)
    C1a'  as C1a, a marginal failing only if the synthetic sample is also
          further from the test half than the training half is (round 2)
    C1b   chi2 <= 1.3 and worst 2D pair <= 1.5 in >= 80 %
    C2    mean memorisation ratio >= 0.90
    C3    all synthetic orbits with a node within 0.05 au
    C4    mean bias of D* (N = 4000 and N = band size) within +-10 % per band
Scale: memorisation >= 0.90, nodes 100 %, chi2 <= 1.3, 2D <= 1.5, D* within
+-10 % in every band, at most one marginal outside the p95. Twice the size:
D* within +-10 % overall and per band.

    python scripts/validate.py round1 cams|gmn2025|gmn2024 K0 K1
    python scripts/validate.py round2 cams|gmn2023 K0 K1
    python scripts/validate.py scale 100000|half
    python scripts/validate.py double cams|gmn2025
    python scripts/validate.py summary
"""
import glob
import os
import sys
import time

import numpy as np

import common as C
from sporadic_bg import validation as V

KEY1 = {"cams": "confirm7", "gmn2025": "confirm7", "gmn2024": "confirm7g24"}
TAG1 = {"cams": "cams", "gmn2025": "gmn", "gmn2024": "g24"}


def evaluate(tag, tr, te, fl, null):
    t = time.time()
    m = C.fitted(tag, tr)
    r = V.evaluate(tag, tr, te, fl, null, model=m)
    r.update(optimum=m.optimum, path=m.path, widths=m.widths, fit_s=getattr(m, "fit_s", None),
             eval_s=time.time() - t, capped=getattr(m, "capped", None), version=getattr(m, "version", None),
             train_D=C.ks_train(te, tr))
    return r


def round1(cat, k0, k1):
    null = C.null(cat)
    if cat == "cams":
        full = C.catalogue("cams")
        cases = [("cams k%d d%d" % (k, d), tr, te, tr) for k in range(k0, k1)
                 for d, (tr, te) in enumerate(C.cams_halves(full, k, KEY1[cat]))]
    else:
        g = C.catalogue(cat)
        cases = []
        for k in range(k0, k1):
            for d, skey, Th, Eh in C.gmn_halves(g, k, True, KEY1[cat]):
                tr, te, fl = C.gmn_case(skey, Th, Eh, C.N_GMN)
                cases.append(("%s k%d d%d" % (TAG1[cat], k, d), tr, te, fl))
    res, path = [], C.out("round1_%s_%d-%d.json" % (cat, k0, k1))
    for case in cases:
        res.append(evaluate(*case, null))
        C.dump(res, path)


def round2(cat, k0, k1):
    null = C.null(cat)
    res, path = [], C.out("round2_%s_%d-%d.json" % (cat, k0, k1))
    for case in C.round2_cases(cat, k0, k1):
        res.append(evaluate(*case, null))
        C.dump(res, path)


def scale(size):
    null = C.null("gmn2025")
    _, skey, Th, Eh = C.gmn_halves(C.catalogue("gmn2025"), 0, False, "confirm7")[0]
    n = len(Th) if size == "half" else int(size)
    tr, te, fl = C.gmn_case(skey, Th, Eh, n)
    if len(fl) < len(te):
        fl = tr.sample(len(te), random_state=1).reset_index(drop=True)
    C.dump(evaluate("escala %s" % size, tr, te, fl, null), C.out("scale_%s.json" % size))


def double(cat):
    if cat == "cams":
        # v3.2: train on a third, judge on the other two thirds (disjoint); v3.0 used
        # the whole catalogue as reference, which contains the training half
        full = C.catalogue("cams")
        p = np.random.default_rng(V.seed("doble cams thirds")).permutation(len(full))
        n = len(full) // 3
        tr = full.iloc[p[:n]].reset_index(drop=True)
        ref = full.iloc[p[n:]].reset_index(drop=True)
    else:
        _, skey, Th, Eh = C.gmn_halves(C.catalogue("gmn2025"), 0, False, "confirm7")[0]
        tr = C.gmn_case(skey, Th, Eh, C.N_GMN)[0]
        ref = Eh.sample(2 * C.N_GMN, random_state=V.seed("doble ref") % 2 ** 31).reset_index(drop=True)
    m = C.generator().fit(tr)
    big = m.sample(len(ref), np.random.default_rng(V.seed("doble", "cams" if cat == "cams" else "gmn")))
    r = {b: v["ratio"] for b, v in V.scale(ref, big, "doble " + ("cams" if cat == "cams" else "gmn")).items()}
    print("twice the size, %s: %s" % (cat, "  ".join("%s %+.1f%%" % (b, 100 * (v - 1)) for b, v in r.items())))
    C.dump(dict(ratios=r, widths=m.widths, n_train=len(tr), n_ref=len(ref)), C.out("double_%s.json" % cat))


def load(pattern):
    return [e for f in sorted(glob.glob(C.out(pattern))) for e in C.json.load(open(f))]


def verdict(ev, null, corrected):
    cols = list(ev[0]["marginals"])
    if corrected:
        fail = {c: np.mean([(e["marginals"][c]["D"] >= null[c]["p95"]) and (e["marginals"][c]["D"] > e["train_D"][c])
                            for e in ev]) for c in cols}
    else:
        fail = {c: np.mean([not e["marginals"][c]["passed"] for e in ev]) for c in cols}
    c1b = np.mean([(e["chi2"] <= 1.3) and (max(e["twod"]) <= 1.5) for e in ev])
    mem = [e["memorisation"] for e in ev]
    nodes = min(e["nodes"] for e in ev)
    bias = {k: {b: np.mean([e[k][b] for e in ev]) - 1 for b in V.BANDS} for k in ("dstar4000", "dstar_n")}
    ok = dict(C1a=max(fail.values()) <= 0.20, C1b=c1b >= 0.80, C2=np.mean(mem) >= 0.90, C3=nodes >= 1.0,
              C4=all(abs(x) <= 0.10 for d in bias.values() for x in d.values()))
    print("  marginal failures: " + "  ".join("%s %.0f%%" % (c, 100 * v) for c, v in fail.items())
          + ("   (rule C1a')" if corrected else "   (rule C1a)"))
    print("  chi2/2D pass %.0f%% | memorisation %.3f (min %.3f), close %.1f%% | nodes min %.4f"
          % (100 * c1b, np.mean(mem), min(mem), 100 * np.mean([e["frac_below_p5"] for e in ev]), nodes))
    for k, d in bias.items():
        print("  %-9s bias: %s" % (k, "  ".join("%s %+.1f%%" % (b, 100 * x) for b, x in d.items())))
    print("  -> " + "  ".join("%s %s" % (k, "PASS" if v else "FAIL") for k, v in ok.items()))


def summary():
    for rnd, cats in (("round1", ("cams", "gmn2025", "gmn2024")), ("round2", ("cams", "gmn2023"))):
        for cat in cats:
            ev = load("%s_%s_*.json" % (rnd, cat))
            if ev:
                print("\n%s, %s: %d evaluations" % (rnd, cat, len(ev)))
                verdict(ev, C.null(cat), corrected=(rnd == "round2"))
    for f in sorted(glob.glob(C.out("scale_*.json"))):
        q = C.json.load(open(f))
        fails = sum(not q["marginals"][c]["passed"] for c in q["marginals"])
        d = list(q["dstar4000"].values()) + list(q["dstar_n"].values())
        ok = (q["memorisation"] >= 0.90 and q["nodes"] >= 1.0 and q["chi2"] <= 1.3 and max(q["twod"]) <= 1.5
              and max(abs(x - 1) for x in d) <= 0.10 and fails <= 1)
        print("%s: mem %.3f, chi2 %.2f, 2D %.2f, D* %s -> %s" % (os.path.basename(f), q["memorisation"], q["chi2"],
              max(q["twod"]), " ".join("%+.1f%%" % (100 * (x - 1)) for x in d), "PASS" if ok else "FAIL"))
    for f in sorted(glob.glob(C.out("double_*.json"))):
        r = C.json.load(open(f))["ratios"]
        print("%s: %s -> %s" % (os.path.basename(f), " ".join("%s %+.1f%%" % (b, 100 * (v - 1)) for b, v in r.items()),
                               "PASS" if max(abs(v - 1) for v in r.values()) <= 0.10 else "FAIL"))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"round1": lambda: round1(a[1], int(a[2]), int(a[3])), "round2": lambda: round2(a[1], int(a[2]), int(a[3])),
     "scale": lambda: scale(a[1]), "double": lambda: double(a[1]), "summary": summary}[a[0]]()
