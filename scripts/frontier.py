"""Frontiers and ablation: every generator family over a range
of its own smoothing scale, and the generator without each of its parts, on
splits of the second round. Each point is judged by the same battery.

    python scripts/frontier.py run cams|gmn2023 K0 K1
    python scripts/frontier.py summary

Families and scales:
    seed-based      perturbation sd x 1, 2, 3, 5
    element-kde     bandwidth sd x 0.5, 1, 2
    shober          Shober's widths (Silverman scale) x 0.35, 0.5, 0.7, 1, 1.5
    generator       memorisation threshold tau = 0 (likelihood optimum, no
                    constraint), 0.85, 0.90 (the generator), 0.95, 1.0
    generator a=0   fixed kernels (alpha = 0), tau = 0.90
The summary also applies one common rule to every family: the smallest scale
whose mean memorisation (against the test half) is >= 0.90.
"""
import copy
import glob
import json
import os
import sys

import numpy as np

import common as C
from sporadic_bg import baselines as B
from sporadic_bg import generator as GEN
from sporadic_bg import validation as V

SEED_SD = (1, 2, 3, 5)
ELEM_SD = (0.5, 1, 2)
SHOBER_C = (0.35, 0.5, 0.7, 1.0, 1.5)
TAUS = (0.0, 0.85, 0.90, 0.95, 1.0)


class ShoberScaled(B.ShoberKDE):
    def __init__(self, c):
        super().__init__("silverman")
        self.c = c
        self.h = "Shober x%g" % c

    def fit(self, df):
        super().fit(df)
        self.bw = self.bw * self.c
        return self


class FixedAlpha(GEN.SporadicBackground):
    """The generator with alpha fixed (no adaptive widths)."""

    def __init__(self, alpha, **kw):
        super().__init__(**kw)
        self.fixed_alpha = alpha

    def _kde(self, large, **fixed):
        f = super()._kde(large, **fixed)
        if fixed:
            return f

        def make():
            k = f()
            k.grid_a = (self.fixed_alpha,)
            return k
        return make


def family_models(tag, tr):
    out = []
    base_bw = B.SeedBased().hw
    for s in SEED_SD:
        out.append(("seed-based", s, B.SeedBased(bandwidth={k: v * s ** 2 for k, v in base_bw.items()}).fit(tr)))
    eb = B.ElementKDE().hw
    for s in ELEM_SD:
        out.append(("element-kde", s, B.ElementKDE(bandwidth={k: v * s ** 2 for k, v in eb.items()}).fit(tr)))
    for c in SHOBER_C:
        out.append(("shober", c, ShoberScaled(c).fit(tr)))
    return out


def generator_variants(tag, tr):
    ck = os.path.join(C.MODELS, "ckpt_frontier", "".join(ch if ch.isalnum() else "_" for ch in tag))
    for tau in TAUS:
        if tau == 0.90:
            yield "generator", tau, C.fitted(tag, tr)
        else:
            yield "generator", tau, GEN.SporadicBackground(procs=C.PROCS, tau=tau, ckpt=ck).fit(tr)
    yield "generator a=0", 0.90, FixedAlpha(0.0, procs=C.PROCS, ckpt=ck + "_a0").fit(tr)


def run(cat, k0, k1):
    null = C.null(cat)
    path = C.out("frontier_%s_%d-%d.json" % (cat, k0, k1))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["split"], r["family"], r["scale"]) for r in res}
    for tag, tr, te, fl in C.round2_cases(cat, k0, k1):
        def todo(fam, sc):
            return (tag, fam, sc) not in done
        for fam, sc, m in list(family_models(tag, tr)) + list(generator_variants(tag, tr)):
            if not todo(fam, sc):
                continue
            r = V.evaluate("%s | %s %g" % (tag, fam, sc), tr, te, fl, null, model=m, seed_tag=tag)
            r.update(split=tag, family=fam, scale=sc, train_D=C.ks_train(te, tr))
            if hasattr(m, "widths"):
                r.update(widths=m.widths, path=m.path)
            r.pop("calibration", None)
            res.append(r)
            C.dump(res, path)


def summary():
    for cat in ("cams", "gmn2023"):
        ev = [e for f in sorted(glob.glob(C.out("frontier_%s_*.json" % cat))) for e in json.load(open(f))]
        if not ev:
            continue
        null = C.null(cat)
        print("\n%s frontier (mean over %d splits)" % (cat, len({e["split"] for e in ev})))
        rows = {}
        for e in ev:
            rows.setdefault((e["family"], e["scale"]), []).append(e)
        for (fam, sc), es in sorted(rows.items(), key=lambda t: (t[0][0], t[0][1])):
            mem = np.mean([e["memorisation"] for e in es])
            close = np.mean([e["frac_below_p5"] for e in es])
            chi = np.mean([e["chi2"] for e in es])
            twod = np.mean([max(e["twod"]) for e in es])
            att = max(np.mean([(e["marginals"][c]["D"] >= null[c]["p95"]) and (e["marginals"][c]["D"] > e["train_D"][c])
                               for e in es]) for c in es[0]["marginals"])
            dn = [np.mean([e["dstar_n"][b] for e in es]) - 1 for b in V.BANDS]
            d4 = [np.mean([e["dstar4000"][b] for e in es]) - 1 for b in V.BANDS]
            rows[(fam, sc)] = dict(mem=mem, dn=dn)
            print("  %-14s %5g | mem %.3f close %4.1f%% | chi2 %.2f 2D %.2f | worst marginal C1a' %3.0f%% | "
                  "D*4000 %s | D*N %s" % (fam, sc, mem, 100 * close, chi, twod, 100 * att,
                                          " ".join("%+.1f" % (100 * x) for x in d4),
                                          " ".join("%+.1f" % (100 * x) for x in dn)))
        print("  common rule (smallest scale with memorisation >= 0.90); in brackets, linear interpolation in"
              " memorisation between the two grid scales around 0.90 (an estimate):")
        for fam in ("seed-based", "element-kde", "shober"):
            pts = sorted((sc, v) for (f, sc), v in rows.items() if f == fam and isinstance(v, dict))
            ok = [i for i, (sc, v) in enumerate(pts) if v["mem"] >= 0.90]
            if ok:
                i = ok[0]
                sc, v = pts[i]
                txt = "    %-12s scale %g: D*N bias %s" % (fam, sc, " ".join("%+.1f%%" % (100 * x) for x in v["dn"]))
                if i > 0:
                    (s0, v0), (s1, v1) = pts[i - 1], pts[i]
                    f = (0.90 - v0["mem"]) / (v1["mem"] - v0["mem"])
                    txt += "  (at 0.90, scale ~%.2f: %s)" % (s0 + f * (s1 - s0), " ".join(
                        "%+.1f%%" % (100 * (a + f * (b - a))) for a, b in zip(v0["dn"], v1["dn"])))
                else:
                    txt += "  (already >= 0.90 at the smallest scale of the grid)"
                print(txt)
            else:
                print("    %-12s no scale of the grid reaches 0.90 (largest %g: memorisation %.3f)"
                      % (fam, pts[-1][0], pts[-1][1]["mem"]))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run(a[1], int(a[2]), int(a[3])), "summary": summary}[a[0]]()
