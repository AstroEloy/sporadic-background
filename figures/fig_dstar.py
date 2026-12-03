"""The threshold law D*(N) with v3.2, in the four catalogues.

D* is the 5th percentile of the nearest-neighbour distance among N orbits of
one inclination band. Each catalogue is compared with a sample of the model
fitted to the whole of it (in sample; models/<cat>.pkl).

Points with N <= 2000 come from results/smalln_<cat>.json (20 observed
subsamples; 2 x 20 synthetic, from two independent samples, pooled), larger N
from results/law_<cat>.json (4 subsamples each). No computation is repeated.

The synthetic sample is 3 times the catalogue, so its curve reaches larger N
than the observed one. Ratios are drawn only at the N both curves share, and
alpha (D* = A N^-alpha) is refitted for both on those N with
application.common_laws, as the v3.2 summary does (RESULTADO_F3).

  fig_dstar_law    D_SH: D*(N), alpha on the common N, and the ratio generator/observed
  fig_dstar_funcs  ratio generator/observed for the five functions
"""
import matplotlib as mpl
import numpy as np

import style as E

E.use_repo()
import application as APP          # noqa: E402  (common_laws)
import matplotlib.pyplot as plt     # noqa: E402

CATS, BANDS, FUNCS = E.CATS, E.BANDS, E.FUNCS
YLIM = (-14, 16)


def load():
    """D: {(cat, func, band): [(N, observed reps, generator reps), ...]} at the N both
    curves share; L: {(cat, func, band): (law obs, law gen, common N)}."""
    D, L = {}, {}
    for cat, *_ in CATS:
        law = E.load_json("law_%s.json" % cat)
        sml = E.load_json("smalln_%s.json" % cat)
        for f, _ in FUNCS:
            for b, _ in BANDS:
                oc, sc = law[f]["observed"]["curve"][b], law[f]["synthetic"]["curve"][b]
                s = sml[f]
                pts = []
                for n in oc:
                    if n not in sc:
                        continue
                    if all(n in s[k][b] for k in ("observed", "synthetic_0", "synthetic_1")):
                        o, v = s["observed"][b][n], s["synthetic_0"][b][n] + s["synthetic_1"][b][n]
                    else:
                        o, v = oc[n]["reps"], sc[n]["reps"]
                    pts.append((int(n), np.array(o), np.array(v)))
                D[(cat, f, b)] = sorted(pts, key=lambda p: p[0])
                L[(cat, f, b)] = APP.common_laws(oc, sc)
    return D, L


def ratio(o, v):
    r = v.mean() / o.mean()
    se = r * np.sqrt(o.var(ddof=1) / len(o) / o.mean() ** 2 + v.var(ddof=1) / len(v) / v.mean() ** 2)
    return 100 * (r - 1), 100 * se


def ratio_panel(ax, D, f, b):
    ax.axhspan(-5, 5, color=E.GRID, alpha=0.45, lw=0, zorder=0)
    ax.axhline(0, color=E.MUTED, lw=0.6, zorder=1)
    for j, (cat, lab, col, mk) in enumerate(CATS):
        pts = D[(cat, f, b)]
        n = np.array([p[0] for p in pts]) * 1.07 ** (j - 1.5)      # small offset so bars do not overlap
        y, e = np.array([ratio(p[1], p[2]) for p in pts]).T
        ax.errorbar(n, y, e, color=col, marker=mk, ms=3.6, mfc=col, mec="white", mew=0.5,
                    lw=1.0, elinewidth=0.7, capsize=0, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(380, 65000)
    ax.set_ylim(*YLIM)
    ax.set_yticks([-10, -5, 0, 5, 10])


def alpha_table(ax, L, b):
    """alpha observed / generator on the common N, one row per catalogue (upper right)."""
    x, y, dy = 0.965, 0.955, 0.082
    ax.text(x, y, r"$\alpha$ over the common $N$: obs. / gen.", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.6, color=E.MUTED)
    for j, (cat, lab, col, mk) in enumerate(CATS):
        lo, ls, _ = L[(cat, "D_SH", b)]
        yy = y - (j + 1) * dy
        t = ax.text(x, yy, "%.3f / %.3f" % (lo["alpha"], ls["alpha"]), transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.6)
        ax.figure.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transAxes.inverted())
        ax.plot([bb.x0 - 0.045], [0.5 * (bb.y0 + bb.y1)], marker=mk, color=col, ms=3.4, mfc="none", mew=0.9,
                transform=ax.transAxes, clip_on=False)


def fig_law(D, L):
    fig, axes = plt.subplots(2, 3, figsize=(E.WIDE, 110 * E.MM), sharex=True,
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
        alpha_table(ax, L, b)
        ratio_panel(axes[1, k], D, "D_SH", b)
        axes[1, k].set_xlabel("orbits in the partition, $N$" if k == 1 else "")
        if k:
            axes[1, k].tick_params(labelleft=False)
    axes[0, 0].set_ylabel(r"$D^*_\mathrm{SH}$")
    axes[1, 0].set_ylabel("gen./obs. $-$ 1 (%)")
    fig.align_ylabels(axes[:, 0])
    h, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend([(h[2 * j], h[2 * j + 1]) for j in range(len(CATS))], [c[1] for c in CATS],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7.5, handlelength=2.2,
               columnspacing=1.6, title="markers: observed; lines: generator", title_fontsize=7)
    E.save(fig, "fig_dstar_law")


def fig_funcs(D):
    fig, axes = plt.subplots(len(FUNCS), 3, figsize=(E.WIDE, 200 * E.MM), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.08, wspace=0.06))
    for r, (f, flab) in enumerate(FUNCS):
        for k, (b, blab) in enumerate(BANDS):
            ax = axes[r, k]
            ratio_panel(ax, D, f, b)
            if r == 0:
                ax.set_title(blab, fontsize=8.5)
            if k == 0:
                ax.set_ylabel(flab, fontsize=9.5)
        axes[-1, 1].set_xlabel("orbits in the inclination partition, $N$")
    fig.align_ylabels(axes[:, 0])
    fig.supylabel("generator / observed $-$ 1 (%)", x=0.035, fontsize=8.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.065), ncol=4, fontsize=7.5,
               handlelength=1.8, columnspacing=1.6)
    E.save(fig, "fig_dstar_funcs")


def report(D, L):
    """The numbers quoted in LEEME.md."""
    allr = []
    for (cat, f, b), pts in sorted(D.items()):
        rs = [ratio(p[1], p[2]) for p in pts]
        allr += [(r[0] - r[1], r[0] + r[1]) for r in rs]
        if f == "D_SH":
            print("%-8s %-5s %-8s %s" % (cat, f, b, "  ".join("%d:%+.1f±%.1f" % (p[0], r[0], r[1]) for p, r in zip(pts, rs))))
    lo, hi = min(a for a, _ in allr), max(b for _, b in allr)
    print("all ratios with 1 se, all functions: %.1f .. %.1f %% (axis %s)" % (lo, hi, YLIM))
    d = []
    for (cat, f, b), (lo, ls, keys) in sorted(L.items()):
        d.append(ls["alpha"] - lo["alpha"])
        if f == "D_SH":
            print("alpha %-8s %-8s obs %.3f gen %.3f (N <= %s)" % (cat, b, lo["alpha"], ls["alpha"], keys[-1]))
    d = np.abs(d)
    print("alpha gen - obs, common N: %d cells, <= 0.016 in %d, <= 0.02 in %d, max %.3f"
          % (len(d), (d <= 0.016).sum(), (d <= 0.02).sum(), d.max()))


if __name__ == "__main__":
    E.setup()
    D, L = load()
    report(D, L)
    fig_law(D, L)
    fig_funcs(D)
