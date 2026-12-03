"""Measurement noise against the threshold in the ecliptic band (one column).

Left: D_SH between two independent solutions of the same meteor (twin
trajectories with disjoint station sets, GMN 2023-2025;
results/twins_disjoint_<year>.json, which keep only the 5th, 16th, 50th, 84th
and 95th percentiles). Box: 16th-84th percentile, line: median, whiskers:
5th-95th percentile.

Right: the observed threshold D*(N) of GMN 2024 in the band i < 30 deg, D_SH,
N = 500 ... 50 000 (results/law_gmn2024.json, observed curve; mean of 4
subsamples, bars: their standard deviation).

The dashed line is the GMN 2024 median of the left panel. The threshold falls
below it between N = 2000 and 5000 (where, in log-log interpolation, is
printed): for N >= 5000 more than half of the pairs of solutions of one
meteor differ by more than the threshold.
"""
import matplotlib as mpl
import numpy as np

import style as E
import matplotlib.pyplot as plt     # noqa: E402

YEARS = [("2023", E.AMBER, "D"), ("2024", E.GREEN, "^"), ("2025", E.ORANGE, "s")]
LAW_YEAR, BAND = "2024", "i<30"
PCT = ["5", "16", "50", "84", "95"]


def main():
    tw = {y: E.load_json("twins_disjoint_%s.json" % y) for y, *_ in YEARS}
    curve = E.load_json("law_gmn%s.json" % LAW_YEAR)["D_SH"]["observed"]["curve"][BAND]
    n = np.array([int(k) for k in curve])
    d = np.array([curve[k]["mean"] for k in curve])
    sd = np.array([curve[k]["sd"] for k in curve])
    med = tw[LAW_YEAR]["dsh_quantiles"]["50"]
    below = np.flatnonzero(d < med)
    k = below[0]                                       # first N below the median; interpolate before it
    f = np.log(d[k - 1] / med) / np.log(d[k - 1] / d[k])
    n_cross = float(np.exp(np.log(n[k - 1]) + f * np.log(n[k] / n[k - 1])))
    for y, *_ in YEARS:
        q = tw[y]["dsh_quantiles"]
        print("twins %s: %d pairs with disjoint stations; D_SH %s" % (
            y, tw[y]["pairs"], " ".join("p%s %.4f" % (p, q[p]) for p in PCT)))
    print("GMN %s %s observed D*(N): %s" % (LAW_YEAR, BAND, "  ".join("%d:%.4f" % t for t in zip(n, d))))
    print("median of the %s twins %.4f; D* falls below it at N ~ %.0f (log-log between %d and %d)"
          % (LAW_YEAR, med, n_cross, n[k - 1], n[k]))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(E.COLUMN, 62 * E.MM), sharey=True,
                                   gridspec_kw=dict(width_ratios=[1.3, 2], wspace=0.06))
    for ax in (ax0, ax1):
        ax.axhline(med, color=E.MUTED, lw=0.8, ls="--", zorder=1)
    stats = []
    for j, (y, col, mk) in enumerate(YEARS):
        q = tw[y]["dsh_quantiles"]
        stats.append(dict(med=q["50"], q1=q["16"], q3=q["84"], whislo=q["5"], whishi=q["95"], label=y))
    bp = ax0.bxp(stats, positions=range(len(YEARS)), widths=0.5, showfliers=False, patch_artist=True,
                 medianprops=dict(color=E.INK, lw=1.1), whiskerprops=dict(color=E.MUTED, lw=0.8),
                 capprops=dict(color=E.MUTED, lw=0.8), boxprops=dict(lw=0.9))
    for patch, (y, col, mk) in zip(bp["boxes"], YEARS):
        patch.set_facecolor(mpl.colors.to_rgba(col, 0.25))
        patch.set_edgecolor(col)
    last = len(YEARS) - 1                               # the percentiles written beside the last box
    for p in PCT:
        ax0.text(last + 0.4, tw[YEARS[-1][0]]["dsh_quantiles"][p], "p%s" % p, fontsize=5.8, color=E.MUTED,
                 va="center", ha="left")
    ax0.set_xlim(-0.55, last + 1.02)
    ax0.set_xticks(range(len(YEARS)))
    ax0.set_xticklabels([y for y, *_ in YEARS], fontsize=6.8)
    ax0.tick_params(axis="x", length=0, pad=3)
    ax0.set_title("one meteor,\ntwo solutions", fontsize=7.5, linespacing=1.1)
    ax0.set_ylabel(r"$D_\mathrm{SH}$")

    col, mk = dict((y, (c, m)) for y, c, m in YEARS)[LAW_YEAR]
    ax1.errorbar(n, d, sd, color=col, marker=mk, ms=4, mfc=col, mec="white", mew=0.5, lw=1.1,
                 elinewidth=0.7, capsize=0, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(380, 65000)
    ax1.set_xlabel("orbits in the inclination partition, $N$")
    ax1.set_title(r"GMN %s, $i < 30^\circ$: $D^*_\mathrm{SH}(N)$" % LAW_YEAR, fontsize=7.5)
    ax1.text(0.97, med * 1.06, "GMN %s median\n(left panel)" % LAW_YEAR, transform=ax1.get_yaxis_transform(),
             ha="right", va="bottom", fontsize=6.3, color=E.MUTED, linespacing=1.1)
    ax1.axvspan(n_cross, 65000, color=E.GRID, alpha=0.35, lw=0, zorder=0)
    ax1.text(np.sqrt(n_cross * 65000), 0.0052, "$D^*$ below\nthe median", ha="center", va="bottom",
             fontsize=6.3, color=E.INK, linespacing=1.1)
    ax0.set_yscale("log")
    ax0.set_ylim(0.0045, 0.2)
    ax0.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax0.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax0.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    E.save(fig, "fig_noise")


if __name__ == "__main__":
    E.setup(8)
    main()
