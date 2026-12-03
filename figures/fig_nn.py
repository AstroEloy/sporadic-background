"""What R and f_5 measure: the distance from each orbit to its nearest input
orbit, for the comparison subsample (observed), for the generator and for PERT.

Split k = 0 of round 2, GMN 2023 (29 015 orbits per subsample). Nothing is
refitted: the model is the one round 2 fitted on the input subsample, and the
samples are the ones the round judged (key (tag, "S"), as in
validation.evaluate). The script recomputes R and f_5 from them and stops if
they differ from the records (round2_gmn2023, compare_gmn2023_seed-based).
"""
import numpy as np

import style as E

E.use_repo()
import common as C                          # noqa: E402
import matplotlib.pyplot as plt             # noqa: E402
import matplotlib as mpl                    # noqa: E402
from sporadic_bg import baselines as B      # noqa: E402
from sporadic_bg import validation as V     # noqa: E402
from fig_marginals import load              # noqa: E402

CAT = "gmn2023"


def check(name, rec, sb, ab):
    r, f5 = float(np.median(sb) / np.median(ab)), float(np.mean(sb < np.percentile(ab, 5)))
    if abs(r - rec["memorisation"]) > 1e-6 or abs(f5 - rec["frac_below_p5"]) > 1e-9:
        raise SystemExit("%s: R %.6f, f5 %.6f do not reproduce the record (%.6f, %.6f)"
                         % (name, r, f5, rec["memorisation"], rec["frac_below_p5"]))
    print("%s: R %.4f, f5 %.2f %%, median %.4f" % (name, r, 100 * f5, np.median(sb)))
    return r, f5


def main():
    d = load(CAT)
    tag, tr, te, S = d["tag"], d["train"], d["test"], d["gen"]
    P = B.GENERATORS["seed-based"]().fit(tr).sample(len(te), np.random.default_rng(V.seed(tag, "S")))
    ab = V.nearest(V.E(te), V.E(tr)).astype(float)
    sb = V.nearest(V.E(S), V.E(tr)).astype(float)
    pb = V.nearest(V.E(P), V.E(tr)).astype(float)
    rec_p = next(e for e in E.load_json("compare_%s_seed-based_0-20.json" % CAT) if e["tag"].startswith(tag + " "))
    r_s, f_s = check("this work", d["rec"], sb, ab)
    r_p, f_p = check("PERT", rec_p, pb, ab)
    p5 = np.percentile(ab, 5)
    print("comparison: median %.4f, 5th percentile %.4f" % (np.median(ab), p5))

    fig, ax = plt.subplots(figsize=(E.COLUMN, 62 * E.MM))
    bins = np.logspace(-3.3, 0.0, 61)
    w = np.full(len(ab), 100.0 / len(ab))
    ax.hist(ab, bins, weights=w, color=E.OBS, alpha=0.45, lw=0,
            label="comparison subsample (observed): $R$ = 1, $f_5$ = 5 %")
    ax.hist(sb, bins, weights=w, histtype="step", color=E.BLUE, lw=1.3,
            label="this work: $R$ = %.2f, $f_5$ = %.0f %%" % (r_s, 100 * f_s))
    ax.hist(pb, bins, weights=w, histtype="step", color=E.ORANGE, lw=1.3,
            label="PERT (near-copies): $R$ = %.2f, $f_5$ = %.0f %%" % (r_p, 100 * f_p))
    top = ax.get_ylim()[1] * 1.06
    ax.set_ylim(0, top)
    for x, col in ((np.median(ab), E.MUTED), (np.median(sb), E.BLUE), (np.median(pb), E.ORANGE)):
        ax.plot([x, x], [0.915 * top, top], color=col, lw=1.6, solid_capstyle="butt", zorder=5)
    ax.text(np.median(ab) * 1.18, 0.955 * top, "medians", fontsize=6.5, color=E.MUTED, va="center", ha="left")
    ax.axvline(p5, ymax=0.9, color=E.MUTED, lw=0.8, ls="--")
    ax.text(p5 * 0.9, 0.82 * top, "5th percentile of the\ncomparison subsample", fontsize=6.5, color=E.MUTED,
            va="center", ha="right", linespacing=1.2)
    ax.annotate("$f_5$", (p5, 0.66 * top), xytext=(-24, 0), textcoords="offset points", fontsize=8, color=E.INK,
                va="center", ha="center", arrowprops=dict(arrowstyle="<-", color=E.MUTED, lw=0.7, shrinkA=8, shrinkB=0))
    ax.set_xscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: "%g" % v))
    ax.set_xlabel("distance to the nearest input orbit, $D_\\mathrm{SH}$")
    ax.set_ylabel("orbits per bin (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=6.8, handlelength=1.4, labelspacing=0.25,
              borderaxespad=0.2)
    E.save(fig, "fig_nn")


if __name__ == "__main__":
    E.setup(8)
    main()
