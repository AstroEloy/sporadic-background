"""Command-line interface: `sporadic <command> ...` (or `python -m sporadic_bg`).

    sporadic clean-cams CAMS-v2-2013.csv -o cams_sporadics.csv
    sporadic clean-gmn traj_summary_yearly_2024.txt --year 2024 -o gmn2024.csv [--keep-duplicates]
    sporadic dedup gmn2024_raw.csv -o gmn2024.csv
    sporadic fit cams_sporadics.csv -o cams.pkl --procs 4 [--checkpoint DIR]
    sporadic sample cams.pkl -n 100000 -o synthetic.csv --seed 1
    sporadic threshold cams_sporadics.csv [--model cams.pkl] --function D_SH -o law.json
    sporadic validate train.csv test.csv cams.pkl -o evaluation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def _clean_cams(a):
    from .catalogues import clean_cams
    d = clean_cams(a.input, canonical_order=not a.file_order)
    d.to_csv(a.output, index=False)
    print("CAMS sporadic orbits: %d -> %s" % (len(d), a.output))


def _clean_gmn(a):
    from .catalogues import clean_gmn
    d, rep = clean_gmn(a.input, years=a.year, keep_duplicates=a.keep_duplicates)
    if not a.keep_duplicates:
        print("twin pairs %d (by chance, list shifted 1000 s: %d); removed %d duplicates and %d twins of "
              "shower trajectories from %d sporadic orbits"
              % (rep["pairs"], rep["chance_pairs_shift_1000s"], rep["removed_as_duplicates"],
                 rep["removed_as_twins_of_shower_trajectories"], rep["sporadic_after_cuts"]))
        if a.dropped:
            np.savetxt(a.dropped, rep["ids_removed_duplicates"] + rep["ids_removed_shower_twins"], fmt="%s")
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1, default=float)
    d.to_csv(a.output, index=False)
    print("GMN sporadic orbits: %d -> %s" % (len(d), a.output))


def _dedup(a):
    from .catalogues import dedup, load_catalogue
    d = load_catalogue(a.input)
    out, gone = dedup(d)
    out.to_csv(a.output, index=False)
    if a.dropped:
        np.savetxt(a.dropped, gone, fmt="%s")
    print("duplicate trajectories removed: %d of %d (%.2f%%) -> %s"
          % (len(gone), len(d), 100 * len(gone) / len(d), a.output))


def _fit(a):
    from .catalogues import load_catalogue
    from .generator import SporadicBackground
    d = load_catalogue(a.input)
    t = time.time()
    gen = SporadicBackground(procs=a.procs, ckpt=a.checkpoint).fit(d, verbose=True)
    gen.save(a.output)
    s = gen.summary()
    print("fitted on %d orbits in %.0f s: h_d %.4f rad, h_s %.3f, alpha %.3f; internal memorisation %.3f -> %s"
          % (len(d), time.time() - t, s["widths"]["hd"], s["widths"]["hs"], s["widths"]["alpha"],
             s["path"][-1]["memorisation"], a.output))
    if a.summary:
        json.dump(s, open(a.summary, "w"), indent=1, default=float)


def _sample(a):
    from .generator import load
    gen = load(a.model)
    S = gen.sample(a.n, np.random.default_rng(a.seed))
    S.to_csv(a.output, index=False)
    print("%d synthetic orbits -> %s" % (len(S), a.output))


def _threshold(a):
    from . import thresholds as T
    from .catalogues import load_catalogue
    d = load_catalogue(a.input)
    out = {}
    srcs = [("observed", d)]
    if a.model:
        from .generator import load
        gen = load(a.model)
        srcs.append(("synthetic", gen.sample(min(a.factor * len(d), a.max_synthetic), np.random.default_rng(a.seed))))
    for f in a.function:
        out[f] = {}
        for src, df in srcs:
            X, inc = T.coords(df, f)
            curve = T.dstar_curve(X, inc, (a.label, f, src), reps=a.reps)
            out[f][src] = dict(curve=curve, law={b: T.fit_law(c) for b, c in curve.items()}, n=len(X))
            print(f, src, " ".join("%s: alpha %.3f" % (b, l["alpha"]) for b, l in out[f][src]["law"].items() if l))
    json.dump(out, open(a.output, "w"), indent=1)


def _validate(a):
    from . import validation as V
    from .catalogues import load_catalogue
    from .generator import load
    tr, te = load_catalogue(a.train), load_catalogue(a.test)
    null = json.load(open(a.null)) if a.null else V.null_ks(te, min(len(te) // 2, 29015), (a.label, "null"))
    r = V.evaluate(a.label, tr, te, tr, null, load(a.model))
    json.dump(r, open(a.output, "w"), indent=1, default=float)


def main(argv=None):
    p = argparse.ArgumentParser(prog="sporadic", description="Synthetic sporadic meteoroid background.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("clean-cams", help="CAMS v2 sporadic sample from CAMS-v2-2013.csv")
    s.add_argument("input")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--file-order", action="store_true", help="keep the file order (default: the paper's order)")
    s.set_defaults(func=_clean_cams)

    s = sub.add_parser("clean-gmn", help="GMN sporadic catalogue from a trajectory summary")
    s.add_argument("input")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--year", nargs="*", help="keep only meteors of these years")
    s.add_argument("--keep-duplicates", action="store_true")
    s.add_argument("--dropped", help="write the ids of the removed duplicates here")
    s.add_argument("--report", help="write the duplicate report (pairs, chance pairs, per month) as JSON")
    s.set_defaults(func=_clean_gmn)

    s = sub.add_parser("dedup", help="remove duplicate trajectories from a GMN catalogue")
    s.add_argument("input")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--dropped")
    s.set_defaults(func=_dedup)

    s = sub.add_parser("fit", help="fit the generator to a catalogue")
    s.add_argument("input")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--procs", type=int, default=4)
    s.add_argument("--checkpoint", help="directory for resumable checkpoints")
    s.add_argument("--summary", help="write widths and memorisation path as JSON")
    s.set_defaults(func=_fit)

    s = sub.add_parser("sample", help="draw synthetic orbits from a fitted model")
    s.add_argument("model")
    s.add_argument("-n", type=int, required=True)
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_sample)

    s = sub.add_parser("threshold", help="D*(N) per inclination band, observed and synthetic")
    s.add_argument("input")
    s.add_argument("--model")
    s.add_argument("--function", nargs="+", default=["D_SH"], choices=["D_SH", "D_H", "rho_1", "rho_2", "D_N"])
    s.add_argument("--reps", type=int, default=4)
    s.add_argument("--factor", type=int, default=3)
    s.add_argument("--max-synthetic", type=int, default=400000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--label", default="catalogue")
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(func=_threshold)

    s = sub.add_parser("validate", help="the validation battery: model fitted on train, judged on test")
    s.add_argument("train")
    s.add_argument("test")
    s.add_argument("model")
    s.add_argument("--null", help="K-S null JSON (default: computed from the test catalogue)")
    s.add_argument("--label", default="evaluation")
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(func=_validate)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
