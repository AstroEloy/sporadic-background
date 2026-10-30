"""The threshold law D*(N) in the four catalogues: observed against the
generator fitted on the whole catalogue (scripts/application.py).

D* is the 5th percentile of the nearest-neighbour distance among N orbits of
one inclination band. Points with N <= 2000 come from results/smalln_*.json
(20 subsamples; the two synthetic samples pooled, 40), larger N from
results/law_*.json (4 subsamples, where the standard error is already
<= 2-3 %).

  fig_dstar_law.pdf    D_SH: D*(N) and the ratio generator/observed, per band
  fig_dstar_funcs.pdf  ratio generator/observed for the five functions
"""
import json
import os

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("SPORADIC_RESULTS", os.path.join(HERE, "..", "results"))
OUT = os.environ.get("SPORADIC_FIGURES", HERE)

CATS = [("cams", "CAMS", "#2a78d6", "o"),
        ("gmn2025", "GMN 2025", "#eb6834", "s"),
        ("gmn2024", "GMN 2024", "#1baf7a", "^"),
        ("gmn2023", "GMN 2023", "#eda100", "D")]
BANDS = [("i<30", r"$i < 30^\circ$"),
         ("30<i<90", r"$30^\circ \leq i \leq 90^\circ$"),
         ("i>90", r"$i > 90^\circ$")]
FUNCS = [("D_SH", r"$D_\mathrm{SH}$"), ("D_H", r"$D_\mathrm{H}$"), ("rho_1", r"$\rho_1$"),
         ("rho_2", r"$\rho_2$"), ("D_N", r"$D_\mathrm{N}$")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#d9d8d2"

mpl.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif",
})


def load():
    """{(cat, func, band): [(N, observed reps, synthetic reps), ...]} sorted by N."""
    out = {}
    for cat, *_ in CATS:
        apl = json.load(open(os.path.join(RESULTS, "law_%s.json" % cat)))
        rui = json.load(open(os.path.join(RESULTS, "smalln_%s.json" % cat)))
        for f, _ in FUNCS:
            for b, _ in BANDS:
                pts = []
                for n in apl[f]["observed"]["curve"][b]:
                    if n not in apl[f]["synthetic"]["curve"][b]:
                        continue
                    if n in rui[f]["observed"][b]:
                        o = rui[f]["observed"][b][n]
                        v = rui[f]["synthetic_0"][b][n] + rui[f]["synthetic_1"][b][n]
                    else:
                        o = apl[f]["observed"]["curve"][b][n]["reps"]
                        v = apl[f]["synthetic"]["curve"][b][n]["reps"]
                    pts.append((int(n), np.array(o), np.array(v)))
                out[(cat, f, b)] = sorted(pts, key=lambda p: p[0])
    return out


def ratio(o, v):
    r = v.mean() / o.mean()
    se = r * np.sqrt(o.var(ddof=1) / len(o) / o.mean() ** 2 + v.var(ddof=1) / len(v) / v.mean() ** 2)
    return 100 * (r - 1), 100 * se


def ratio_panel(ax, D, f, b, k):
    ax.axhspan(-5, 5, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    for j, (cat, lab, col, mk) in enumerate(CATS):
        pts = D[(cat, f, b)]
        n = np.array([p[0] for p in pts]) * 1.07 ** (j - 1.5)      # small offset so bars do not overlap
        y, e = np.array([ratio(p[1], p[2]) for p in pts]).T
        ax.errorbar(n, y, e, color=col, marker=mk, ms=3.6, mfc=col, mec="white", mew=0.5,
                    lw=1.0, elinewidth=0.7, capsize=0, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(380, 65000)
    ax.set_ylim(-14, 16)
    ax.set_yticks([-10, -5, 0, 5, 10])


def fig_law(D):
    fig, axes = plt.subplots(2, 3, figsize=(180 / 25.4, 110 / 25.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.06, wspace=0.08))
    for k, (b, blab) in enumerate(BANDS):
        ax = axes[0, k]
        for cat, lab, col, mk in CATS:
            pts = D[(cat, "D_SH", b)]
            n = np.array([p[0] for p in pts])
            ax.plot(n, [p[1].mean() for p in pts], mk, color=col, ms=4.2, mfc="none", mew=0.9,
                    label="%s observed" % lab)
            ax.plot(n, [p[2].mean() for p in pts], "-", color=col, lw=1.4, label="%s generator" % lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(blab, fontsize=8.5)
        ax.set_ylim(0.012, 0.25)
        ax.set_yticks([0.02, 0.03, 0.05, 0.1, 0.2])
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        if k:
            ax.tick_params(labelleft=False)
        ratio_panel(axes[1, k], D, "D_SH", b, k)
        axes[1, k].set_xlabel("orbits in the band, $N$")
        if k:
            axes[1, k].tick_params(labelleft=False)
    axes[0, 0].set_ylabel(r"$D^*_\mathrm{SH}$")
    axes[1, 0].set_ylabel("gen./obs. $-$ 1 (%)")
    fig.align_ylabels(axes[:, 0])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([(h[2 * j], h[2 * j + 1]) for j in range(len(CATS))], [c[1] for c in CATS],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7.5, handlelength=2.2,
               columnspacing=1.6, title="markers: observed; lines: generator", title_fontsize=7)
    fig.savefig(os.path.join(OUT, "fig_dstar_law.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_dstar_law.png"), dpi=200, bbox_inches="tight")


def fig_funcs(D):
    fig, axes = plt.subplots(len(FUNCS), 3, figsize=(180 / 25.4, 200 / 25.4), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.08, wspace=0.06))
    for r, (f, flab) in enumerate(FUNCS):
        for k, (b, blab) in enumerate(BANDS):
            ax = axes[r, k]
            ratio_panel(ax, D, f, b, k)
            if r == 0:
                ax.set_title(blab, fontsize=8.5)
            if k == 0:
                ax.set_ylabel(flab, fontsize=9.5)
        axes[-1, 1].set_xlabel("orbits in the band, $N$")
    fig.align_ylabels(axes[:, 0])
    fig.supylabel("generator / observed $-$ 1 (%)", x=0.035, fontsize=8.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.065), ncol=4, fontsize=7.5,
               handlelength=1.8, columnspacing=1.6)
    fig.savefig(os.path.join(OUT, "fig_dstar_funcs.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_dstar_funcs.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    D = load()
    fig_law(D)
    fig_funcs(D)
