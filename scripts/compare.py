"""Other generators on exactly the splits and tests of the second round
(20 independent splits of CAMS and of GMN 2023), so every number sits beside
the generator's own (round2_*.json).

    python scripts/compare.py cams|gmn2023 GENERATOR K0 K1
        GENERATOR: seed-based, element-kde, kdns (CAMS only; KDNS_DIR = a copy
        of github.com/dvida/GenMeteorSporadics), shober, shober-isj, and the
        solar-longitude nulls sol-shift, sol-shift-big, sol-perm, sol-uniform
        (scripts/nulls.py)
    python scripts/compare.py summary
"""
import glob
import sys

import numpy as np

import common as C
import nulls
from sporadic_bg import baselines as B
from sporadic_bg import validation as V

B.GENERATORS.update(nulls.GENERATORS)          # v3.2: the classical solar-longitude nulls
GENS = ("seed-based", "kdns", "element-kde", "shober", "shober-isj") + tuple(nulls.GENERATORS)


def kdns_rows(k, n=58029):
    """Positions, in the order of Vida et al.'s loader, of the training half of
    CAMS split k (the cleaned catalogue is that order permuted by rng(0))."""
    p = np.random.default_rng(0).permutation(n)
    perm = np.random.default_rng(V.seed("confirm8 cams", k)).permutation(n)
    return p[perm[:n // 2]]


def run(cat, gen, k0, k1):
    null = C.null(cat)
    res, path = [], C.out("compare_%s_%s_%d-%d.json" % (cat, gen, k0, k1))
    for tag, tr, te, fl in C.round2_cases(cat, k0, k1):
        k = int(tag.split("k")[-1])
        m = B.KDns(kdns_rows(k)) if gen == "kdns" else B.GENERATORS[gen]()
        m.fit(tr)
        r = V.evaluate("%s | %s" % (tag, gen), tr, te, fl, null, model=m, seed_tag=tag)
        r.update(train_D=C.ks_train(te, tr), generator=gen)
        res.append(r)
        C.dump(res, path)


def summary():
    for cat in ("cams", "gmn2023"):
        null = C.null(cat)
        sets = {"this work": [e for f in sorted(glob.glob(C.out("round2_%s_*.json" % cat))) for e in C.json.load(open(f))]}
        for g in GENS:
            ev = [e for f in sorted(glob.glob(C.out("compare_%s_%s_*.json" % (cat, g)))) for e in C.json.load(open(f))]
            if ev:
                sets[g] = ev
        print("\n%s (independent splits)" % cat)
        print("  %-12s %3s | %-24s | %7s | %-15s | %6s | %6s | %s" % ("generator", "n", "worst marginal (C1a')",
              "chi2/2D", "memorisation", "close", "nodes", "D*(N) bias by band"))
        for g, ev in sets.items():
            if not ev:
                continue
            cols = [c for c in V.COLS if c in ev[0]["marginals"]]
            att = {c: np.mean([(e["marginals"][c]["D"] >= null[c]["p95"]) and (e["marginals"][c]["D"] > e["train_D"][c])
                               for e in ev]) for c in cols}
            w = max(att, key=att.get)
            j = np.mean([(e["chi2"] <= 1.3) and (max(e["twod"]) <= 1.5) for e in ev])
            mem = [e["memorisation"] for e in ev]
            print("  %-12s %3d | %-24s | %6.0f%% | %.3f (%.3f) | %5.1f%% | %5.1f%% | %s"
                  % (g, len(ev), "%s %.0f%%" % (w, 100 * att[w]), 100 * j, np.mean(mem), min(mem),
                     100 * np.mean([e["frac_below_p5"] for e in ev]), 100 * np.mean([e["nodes"] for e in ev]),
                     " ".join("%+.1f%%" % (100 * (np.mean([e["dstar_n"][b] for e in ev]) - 1)) for b in ev[0]["dstar_n"])))


if __name__ == "__main__":
    a = sys.argv[1:]
    summary() if a[0] == "summary" else run(a[0], a[1], int(a[2]), int(a[3]))
