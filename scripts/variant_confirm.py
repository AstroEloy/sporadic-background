"""The variant of VERA on the data of the confirmation, post hoc (results/jopek_tests/PROTOCOL_variant.md, D).

The saved VERA fits of the 60 splits of the confirmation (GMN 2020-2022) and of its scale test are reused
with the variant calibration (vera_variant.py) and evaluated as in confirm.py, with the same random
numbers. The positive and negative controls do not depend on the generator and are not repeated. A missing
fit is an error: nothing is refitted. The results go to SPORADIC_RESULTS/variant_confirm; confirm.py and
its results are not changed. This is not a confirmation: the data had been opened.

    python scripts/variant_confirm.py check YEAR K       the saved VERA fit must reproduce its stored result
    python scripts/variant_confirm.py eval YEAR K0 K1
    python scripts/variant_confirm.py scale YEAR
    python scripts/variant_confirm.py double YEAR
    python scripts/variant_confirm.py verdict
"""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                   # noqa: E402
import confirm as CF                                                 # noqa: E402
import vera_variant                                                  # noqa: E402
from sporadic_bg import validation as V                              # noqa: E402
from sporadic_bg.generator import load                               # noqa: E402

KEYS = ("memorisation", "frac_below_p5", "chi2", "twod", "dstar4000", "dstar_n", "nodes", "marginals")


def out(name):
    d = os.path.join(C.RESULTS, "variant_confirm")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def saved_fit(tag, tr):
    """The fit that confirm.fitted would return, read from SPORADIC_MODELS/confirm/fits; never refitted."""
    h = hashlib.sha1(np.ascontiguousarray(tr[["lam_sc", "beta_g", "vg", "sol"]].to_numpy(float)).tobytes())
    name = "".join(ch if ch.isalnum() else "_" for ch in tag) + "_" + h.hexdigest()[:12] + ".pkl"
    path = os.path.join(CF.MDIR, "fits", name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return load(path)


def variant(tag, tr):
    return vera_variant.equal_width_variant(saved_fit(tag, tr))


def check(year, k):
    g = CF.catalogue(year)
    nl = CF.null(year, g)
    tag = "c9 g%s k%d" % (year, k)
    tr, te, fl, _, _ = CF.split(g, year, k)
    r = V.evaluate(tag, tr, te, fl, nl, model=saved_fit(tag, tr))
    s = {e["tag"]: e for e in CF._load("eval_gmn%s_*.json" % year)}[tag]
    same = True
    for key in KEYS:
        a = json.loads(json.dumps(r[key], default=float))
        same = same and a == s[key]
        print("%s  %-14s %s" % (tag, key, "identical" if a == s[key] else "DIFFERENT: %s against %s" % (a, s[key])))
    print("%s: %s" % (tag, "REPRODUCED" if same else "NOT REPRODUCED"), flush=True)


def evaluate(year, k0, k1):
    g = CF.catalogue(year)
    nl = CF.null(year, g)
    path = out("eval_gmn%s_%d-%d.json" % (year, k0, k1))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {r["tag"] for r in res}
    for k in range(k0, k1):
        tag = "c9 g%s k%d" % (year, k)
        if tag in done:
            continue
        tr, te, fl, _, _ = CF.split(g, year, k)
        t = time.time()
        m = variant(tag, tr)
        r = V.evaluate(tag, tr, te, fl, nl, model=m)
        r.update(year=year, k=k, design=CF.design_of(len(g)), eval_s=time.time() - t,
                 train_D=C.ks_train(te, tr), variant=m.variant)
        res.append(r)
        C.dump(res, path)
        print("%s: %.0f s" % (tag, time.time() - t), flush=True)


def scale(year):
    g = CF.catalogue(year)
    nl = CF.null(year, g)
    tr, te, fl, Th, rest = CF.split(g, year, 0)
    fl2 = rest.iloc[:CF.N].reset_index(drop=True)
    tag = "c9 g%s scale" % year
    m = variant(tag, Th)
    r = V.evaluate(tag, Th, te, fl2, nl, model=m)
    r.update(n_train=len(Th), variant=m.variant)
    C.dump(r, out("scale_gmn%s.json" % year))


def double(year):
    g = CF.catalogue(year)
    tr, te, fl, Th, rest = CF.split(g, year, 0)
    ref = rest.iloc[:2 * CF.N].reset_index(drop=True)
    m = variant("c9 g%s k0" % year, tr)
    big = m.sample(len(ref), np.random.default_rng(V.seed(CF.KEY, "double", year)))
    r = {b: v["ratio"] for b, v in V.scale(ref, big, "%s double g%s" % (CF.KEY, year)).items()}
    C.dump(dict(ratios=r, n_train=len(tr), n_ref=len(ref), variant=m.variant), out("double_gmn%s.json" % year))


def _r(x):
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, list):
        return [_r(y) for y in x]
    if isinstance(x, dict):
        return {k: _r(y) for k, y in x.items()}
    return x


def verdict():
    """confirm.judge applied to the variant, printed beside the stored verdict of VERA."""
    vera = json.load(open(CF.rpath("VEREDICTO.json")))
    res = {}
    for year in CF.PRIMARY + CF.SECONDARY:
        ev = [e for f in sorted(glob.glob(out("eval_gmn%s_*.json" % year))) for e in json.load(open(f))]
        if not ev:
            continue
        nl = json.load(open(CF.rpath("null_gmn%s.json" % year)))
        j = CF.judge(ev, nl)
        j["role"] = "primary" if year in CF.PRIMARY else "secondary"
        sc, db = out("scale_gmn%s.json" % year), out("double_gmn%s.json" % year)
        if os.path.exists(sc):
            s = json.load(open(sc))
            d = list(s["dstar4000"].values()) + list(s["dstar_n"].values())
            j["scale"] = dict(memorisation=s["memorisation"], dstar=d,
                              ok=bool(s["memorisation"] >= 0.90 and max(abs(x - 1) for x in d) <= 0.10))
        if os.path.exists(db):
            r = json.load(open(db))["ratios"]
            j["double"] = dict(ratios=r, ok=bool(max(abs(v - 1) for k, v in r.items() if k != "all") <= 0.10))
        res[year] = j
        v = vera[year]
        print("GMN %s (%s, %d evaluations): P1 %s  P2 %s  P3 %s  ->  %s   [VERA: %s]"
              % (year, j["role"], j["n"], j["P1"], j["P2"], j["P3"],
                 "meets the criteria" if j["confirmed"] else "FAILS", "meets them" if v["confirmed"] else "fails"))
        for c, x in j["cells"].items():
            print("    %-18s %+.1f%%  CI95 [%+.1f, %+.1f]%%  %-5s  VERA %+.1f%%"
                  % (c, 100 * x["mean"], 100 * x["ci"][0], 100 * x["ci"][1], "ok" if x["ok"] else "FAILS",
                     100 * v["cells"][c]["mean"]))
        m, mv = j["memorisation"], v["memorisation"]
        print("    memorisation %.3f (min %.3f), close %.1f%%, joint pass %.0f%%   VERA %.3f (min %.3f), %.1f%%, %.0f%%"
              % (m["mean"], m["min"], 100 * m["close_mean"], 100 * j["joint_pass"],
                 mv["mean"], mv["min"], 100 * mv["close_mean"], 100 * v["joint_pass"]))
        for lab, sec in (("variant", j["secondary"]), ("VERA   ", v["secondary"])):
            print("    %s marginal failures: %s  (C1a' %s)  nodes min %.4f"
                  % (lab, "  ".join("%s %.0f%%" % (c, 100 * (1 - f)) for c, f in sec["C1a_prime"].items()),
                     "ok" if sec["C1a_prime_ok"] else "FAILS", sec["nodes_min"]))
        for t in ("scale", "double"):
            if t in j:
                print("    %s: %s  %s   VERA: %s %s" % (t, "ok" if j[t]["ok"] else "FAILS",
                                                       _r({k: x for k, x in j[t].items() if k != "ok"}),
                                                       "ok" if v[t]["ok"] else "FAILS",
                                                       _r({k: x for k, x in v[t].items() if k != "ok"})))
    C.dump(res, out("VERDICT.json"))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"check": lambda: check(a[1], int(a[2])), "eval": lambda: evaluate(a[1], int(a[2]), int(a[3])),
     "scale": lambda: scale(a[1]), "double": lambda: double(a[1]), "verdict": verdict}[a[0]]()
