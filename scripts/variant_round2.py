"""Round 2 of the paper with the variant of VERA that adds equal-width calibration bins
(results/jopek_tests/PROTOCOL_variant.md, C). Post hoc.

The saved VERA fit of each split is reused with the variant calibration (vera_variant.py) and
evaluated exactly as in round 2 (validate.py), with the same random numbers, so the comparison
with VERA is paired. A missing fit is an error: nothing is refitted.

    python scripts/variant_round2.py run cams|gmn2023 K0 K1
    python scripts/variant_round2.py summary
"""
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                                   # noqa: E402
import validate                                                      # noqa: E402
import vera_variant                                                  # noqa: E402
from sporadic_bg import validation as V                              # noqa: E402
from sporadic_bg.generator import load                               # noqa: E402


def saved_fit(tag, tr):
    """The fit that common.fitted would return, read from SPORADIC_MODELS/fits; never refitted."""
    h = hashlib.sha1(np.ascontiguousarray(tr[["lam_sc", "beta_g", "vg", "sol"]].to_numpy(float)).tobytes())
    name = "".join(ch if ch.isalnum() else "_" for ch in tag) + "_" + h.hexdigest()[:12] + ".pkl"
    path = os.path.join(C.MODELS, "fits", name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return load(path)


def run(cat, k0, k1):
    null = C.null(cat)
    res, path = [], C.out("variant_round2_%s_%d-%d.json" % (cat, k0, k1))
    for tag, tr, te, fl in C.round2_cases(cat, k0, k1):
        t = time.time()
        m = vera_variant.equal_width_variant(saved_fit(tag, tr))
        r = V.evaluate(tag, tr, te, fl, null, model=m)
        r.update(eval_s=time.time() - t, train_D=C.ks_train(te, tr), variant=m.variant)
        res.append(r)
        C.dump(res, path)
        print("%s: %.0f s" % (tag, time.time() - t), flush=True)


def check(cat, k):
    """The saved VERA fit of split k, evaluated here without the variant, must reproduce the stored
    round-2 result (the same fit, random numbers and code)."""
    null = C.null(cat)
    stored = {e["tag"]: e for e in validate.load("round2_%s_0-20.json" % cat)}
    for tag, tr, te, fl in C.round2_cases(cat, k, k + 1):
        r = V.evaluate(tag, tr, te, fl, null, model=saved_fit(tag, tr))
        s = stored[tag]
        for key in ("memorisation", "frac_below_p5", "chi2", "twod", "dstar4000", "dstar_n", "nodes"):
            a = C.json.loads(C.json.dumps(r[key], default=float))
            print("%-14s %s" % (key, "identical" if a == s[key] else "DIFFERENT: %s against %s" % (a, s[key])))


def summary():
    for cat in ("cams", "gmn2023"):
        null = C.null(cat)
        for lab, pat in (("VERA", "round2_%s_0-20.json"), ("variant", "variant_round2_%s_*.json")):
            ev = validate.load(pat % cat)
            if not ev:
                continue
            print("=== %s, %s: %d evaluations" % (cat, lab, len(ev)))
            validate.verdict(ev, null, corrected=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1], int(a[2]), int(a[3]))
    elif a[0] == "check":
        check(a[1], int(a[2]))
    elif a[0] == "summary":
        summary()
