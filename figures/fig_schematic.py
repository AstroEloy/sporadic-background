"""The method in four steps, each with an inset of real data (v3.2 models).

1  Representation. An orbit through the Earth is its heliocentric velocity V
   at the Earth: a direction d on the sphere (radial, transverse, normal frame)
   and an energy s = logit(|V|^2 / V_esc^2). Any (d, s) is a bound orbit that
   crosses the Earth's orbit. Inset: d of the CAMS orbits (Hammer projection,
   transverse = apex direction at the centre), coloured by s.
2  Adaptive kernels. Each orbit carries a von Mises-Fisher kernel on d (angular
   width h_d lambda_j) times a Gaussian on s (h_s sd(s) lambda_j), with
   Abramson factors lambda_j = (f_j/g)^-alpha. Inset: the kernels of 60 CAMS
   orbits of the whole-catalogue model (circles of radius theta_j), narrow
   where the orbits are dense.
3  Widths. (h_d, h_s, alpha) by 5-fold held-out likelihood; then h_d rises in
   steps of 5 % until the internal memorisation (mean of 10 repeats in v3.2)
   reaches tau. Inset: the path of the GMN 2023 model (260 847 orbits,
   tau = 0.92), with the standard error of each mean.
4  Sampling and calibration. A draw takes an orbit, moves it inside its kernel
   and jitters its date by 0.5 deg; a pool of 20n orbits (at least 200 000 in
   v3.2) is weighted so that the 7 one-dimensional distributions match the
   catalogue (raking) and n orbits are kept without replacement. Inset: CDF of
   e of the draws minus the catalogue's, before and after raking (CAMS model).

Models: SPORADIC_MODELS/cams.pkl and SPORADIC_MODELS/gmn2023.pkl (gmn2023.json
if the pickle is missing; it then has no repeats and no error bars).
Catalogue: SPORADIC_DATA/cams.csv. Random keys:
validation.seed("fig_schematic") for the orbits shown, ("fig_schematic", "raw")
and ("fig_schematic", "raked") for the two samples of panel 4.
"""
import json
import os

import numpy as np

import style as E

E.use_repo()
import common as C                          # noqa: E402
import matplotlib as mpl                    # noqa: E402
import matplotlib.patheffects                # noqa: E402,F401
import matplotlib.pyplot as plt             # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch   # noqa: E402
from sporadic_bg import generator as GEN    # noqa: E402
from sporadic_bg import validation as V     # noqa: E402

INK, MUTED, GRID, BLUE, ORANGE = E.INK, E.MUTED, E.GRID, E.BLUE, E.ORANGE
PATH_CAT = "gmn2023"            # whole-catalogue model whose width path is drawn in panel 3

STEPS = [
    ("1  Representation",
     "velocity $\\mathbf{V}$ at the Earth:\n"
     "direction $\\mathbf{d}$ (on a sphere)\n"
     "and energy $s$ (from $|\\mathbf{V}|$);\n"
     "every $(\\mathbf{d}, s)$ gives an orbit\n"
     "that meets the Earth's orbit"),
    ("2  Adaptive kernels",
     "one kernel per orbit: von\n"
     "Mises\u2013Fisher on $\\mathbf{d}$ (a\n"
     "Gaussian on the sphere)\n"
     "times a Gaussian in $s$;\n"
     "narrow where orbits are dense"),
    ("3  Bandwidths",
     "by cross-validation; then\n"
     "$h_d$ grows in steps of 5%\n"
     "until the internal $R$\n"
     "reaches $\\tau$ = 0.90\n"
     "(0.92 above 60 000 orbits)"),
    ("4  Generation",
     "draw from the kernel of a\n"
     "random catalogue orbit, shift\n"
     "its date by $\\sim$$0.5^\\circ$, reweight\n"
     "the pool to the catalogue's\n"
     "1D distributions, and sample"),
]


def hammer_ll(d):
    """Longitude (transverse = apex at 0) and latitude, radians, of directions d (radial, transverse, normal)."""
    return np.arctan2(-d[:, 0], d[:, 1]), np.arcsin(np.clip(d[:, 2], -1, 1))


def small_circle(c, theta, k=60):
    """Points at angular distance theta from the unit vector c."""
    a = np.cross(c, [0, 0, 1.0] if abs(c[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(c, a)
    t = np.linspace(0, 2 * np.pi, k)
    return np.cos(theta) * c + np.sin(theta) * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))


def fits(fig, ax, texts, pad=0.04):
    r = fig.canvas.get_renderer()
    box = ax.get_window_extent(r)
    return all(e.x1 <= box.x1 - pad * box.width and e.y0 >= box.y0 + pad * box.height
               for e in (t.get_window_extent(r) for t in texts))


def step_boxes(fig, gs):
    """The four steps; one font size for all boxes, the largest at which every text fits."""
    axes, texts = [], []
    for k, (title, body) in enumerate(STEPS):
        ax = fig.add_subplot(gs[0, k])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.05",
                                    transform=ax.transAxes, fc="#f4f3ef", ec=GRID, lw=0.6))
        texts.append((ax.text(0.06, 0.86, title, transform=ax.transAxes, weight="bold", va="top"),
                      ax.text(0.06, 0.68, body, transform=ax.transAxes, va="top", linespacing=1.35)))
        axes.append(ax)
    size = 8.0
    while size > 4:
        for t1, t2 in texts:
            t1.set_fontsize(size + 0.8)
            t2.set_fontsize(size)
        if all(fits(fig, ax, t) for ax, t in zip(axes, texts)):
            break
        size -= 0.1
    print("step boxes: body text at %.1f pt" % size)
    for a, b in zip(axes[:-1], axes[1:]):           # arrow to the next step
        pa, pb = a.get_position(), b.get_position()
        y = pa.y0 + 0.5 * pa.height
        fig.add_artist(FancyArrowPatch((pa.x1 + 0.003, y), (pb.x0 - 0.003, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=7, color=MUTED, lw=0.8))
    return axes


def panel_title(fig, ax, text, y):
    p = ax.get_position()
    fig.text(0.5 * (p.x0 + p.x1), y, text, ha="center", va="bottom", fontsize=8)


def width_path(cat):
    """[(h_d, mean internal memorisation, its standard error or None)], tau, n."""
    pk = os.path.join(C.MODELS, "%s.pkl" % cat)
    if os.path.exists(pk):
        m = GEN.load(pk)
        path, n, large = m.path, m.n_fit, m.n_fit > 60000
    else:
        m = json.load(open(os.path.join(C.MODELS, "%s.json" % cat)))
        path, n, large = m["path"], m["n"], m["n"] > 60000
    out = []
    for p in path:
        r = np.asarray(p.get("repeats") or [], float)
        out.append((p["hd"], p["memorisation"], r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else None))
    return out, (0.92 if large else 0.90), n


def main():
    gen = GEN.load(os.path.join(C.MODELS, "cams.pkl"))
    base = gen.model.base
    rng = np.random.default_rng(V.seed("fig_schematic"))

    fig = plt.figure(figsize=(E.WIDE, 94 * E.MM))
    top = fig.add_gridspec(1, 4, left=0.005, right=0.995, top=0.995, bottom=0.696, wspace=0.10)
    step_boxes(fig, top)
    # bottom row: the maps need no y label, the two plots need room for one
    TOP = 0.555
    bot = fig.add_gridspec(1, 4, left=0.005, right=0.99, top=TOP, bottom=0.12, wspace=0.44,
                           width_ratios=[1, 1, 0.92, 0.92])
    TITLE_Y = TOP + 0.036

    # 1  directions of the CAMS orbits, coloured by energy
    ax = fig.add_subplot(bot[0, 0], projection="hammer")
    j = rng.choice(len(base.D), 12000, replace=False)
    lon, lat = hammer_ll(base.D[j])
    cmap = mpl.colors.ListedColormap(plt.cm.Blues(np.linspace(0.3, 1.0, 256)))     # white is left for no orbits
    sc = ax.scatter(lon, lat, c=base.S[j], s=0.6, cmap=cmap, vmin=np.percentile(base.S, 2),
                    vmax=np.percentile(base.S, 98), lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(color=GRID, lw=0.4)
    ax.plot(np.linspace(-np.pi, np.pi, 200), np.zeros(200), color=MUTED, lw=0.6)          # the ecliptic plane
    # sources, placed at the median direction of the CAMS orbits whose radiants lie in the regions of
    # scripts/sources.py (antihelion lon +51, apex near +-180, north toroidal lat -71; helion: 77 orbits)
    lab = dict(fontsize=5.8, ha="center", va="center", color=INK,
               path_effects=[mpl.patheffects.withStroke(linewidth=1.6, foreground="white")])
    ax.text(np.radians(52), np.radians(24), "antihelion", **lab)
    ax.text(np.radians(152), np.radians(-22), "apex", **lab)
    ax.text(np.radians(0), np.radians(-63), "toroidal (N)", **lab)
    ax.text(np.radians(-78), np.radians(11), "helion", **dict(lab, color=MUTED))
    fig.canvas.draw()
    p = ax.get_position()
    ax.set_position([p.x0, TOP - p.height - 0.02, p.width, p.height])     # maps hang from the top
    panel_title(fig, ax, "CAMS: directions $\\mathbf{d}$", TITLE_Y)
    p = ax.get_position()
    cax = fig.add_axes([p.x0 + 0.1 * p.width, p.y0 - 0.075, 0.8 * p.width, 0.027])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("energy $s$ (high: near-parabolic)", fontsize=7.5, labelpad=1.5)
    cb.ax.tick_params(labelsize=7.2, length=2)
    cb.outline.set_linewidth(0.4)
    MAP_BOTTOM = p.y0

    # 2  kernels of 60 orbits on the same projection
    ax = fig.add_subplot(bot[0, 1], projection="hammer")
    ax.scatter(lon, lat, s=0.4, color=GRID, lw=0, rasterized=True)
    theta = 1.0 / np.sqrt(base.kap)
    for i in rng.choice(len(base.D), 60, replace=False):
        cl, bl = hammer_ll(small_circle(base.D[i], theta[i]))
        brk = np.where(np.abs(np.diff(cl)) > np.pi)[0]       # do not draw across the map's edge
        for seg_l, seg_b in zip(np.split(cl, brk + 1), np.split(bl, brk + 1)):
            ax.plot(seg_l, seg_b, color=BLUE, lw=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(color=GRID, lw=0.4)
    p = ax.get_position()
    ax.set_position([p.x0, MAP_BOTTOM, p.width, p.height])
    panel_title(fig, ax, "CAMS: kernels of 60 orbits", TITLE_Y)
    p = ax.get_position()
    th = np.degrees(np.percentile(theta, [5, 95]))
    fig.text(0.5 * (p.x0 + p.x1), MAP_BOTTOM - 0.085,
             "kernel radius $\\theta_j$ = %.1f$^\\circ$–%.1f$^\\circ$\n(5th–95th percentile)" % tuple(th),
             ha="center", va="center", fontsize=7.5, color=MUTED, linespacing=1.3)
    print("CAMS model: %d kernels, theta_j 5th-95th percentile %.2f-%.2f deg; widths %s"
          % (len(theta), th[0], th[1], gen.widths))

    # 3  memorisation path of a whole-catalogue model
    ax = fig.add_subplot(bot[0, 2])
    path, tau, n_path = width_path(PATH_CAT)
    hd = np.array([p[0] for p in path])
    mem = np.array([p[1] for p in path])
    se = [p[2] for p in path]
    ax.axhline(tau, color=ORANGE, lw=0.9, ls="--")
    ax.text(hd[0], tau + 0.0012, "$\\tau$ = %.2f" % tau, color=ORANGE, fontsize=7.5, va="bottom")
    if all(s is not None for s in se):
        ax.errorbar(hd, mem, yerr=se, fmt="none", ecolor=BLUE, elinewidth=0.7, capsize=0, zorder=2)
    ax.plot(hd, mem, "-o", color=BLUE, ms=3.5, mec="white", mew=0.5, lw=1.1, zorder=3)
    ax.plot(hd[0], mem[0], "o", ms=6, mfc="none", mec=INK, mew=0.7, zorder=4)
    ax.annotate("likelihood\noptimum", (hd[0], mem[0]), xytext=(7, -2), textcoords="offset points",
                fontsize=7.5, va="top", linespacing=1.2)
    ax.annotate("chosen", (hd[-1], mem[-1]), xytext=(-6, 3), textcoords="offset points",
                fontsize=7.5, ha="right", va="bottom")
    ax.set_xlabel("angular bandwidth $h_d$ (rad)", fontsize=8, labelpad=2)
    ax.set_ylabel("internal ratio $R_\\mathrm{int}$", fontsize=8, labelpad=2)
    ax.set_xticks([0.040, 0.042, 0.044])
    ax.set_xlim(hd[0] - 0.15 * (hd[-1] - hd[0]), hd[-1] + 0.15 * (hd[-1] - hd[0]))
    ax.set_yticks([0.89, 0.90, 0.91, 0.92, 0.93, 0.94])
    ax.set_ylim(0.885, 0.94)
    ax.tick_params(labelsize=7.2)
    panel_title(fig, ax, "GMN 2023 (%s orbits)" % format(n_path, ",").replace(",", "\u2009"), TITLE_Y)
    print("width path %s (n %d, tau %.2f): %s" % (PATH_CAT, n_path, tau, "; ".join(
        "h_d %.4f mem %.3f%s" % (p[0], p[1], " +- %.3f" % p[2] if p[2] is not None else "") for p in path)))

    # 4  raking: CDF of e minus the catalogue's, before and after
    ax = fig.add_subplot(bot[0, 3])
    cat = C.catalogue("cams")
    n = len(cat)
    raw = base.sample(n, np.random.default_rng(V.seed("fig_schematic", "raw")))
    raked = gen.sample(n, np.random.default_rng(V.seed("fig_schematic", "raked")))
    x = np.linspace(0.2, 1.0, 400)
    F = lambda v: np.searchsorted(np.sort(v), x, side="right") / len(v)      # noqa: E731
    ref = F(cat.e.to_numpy(float))
    noise = 100 * np.sqrt(2 * ref * (1 - ref) / n)          # sd of the difference of two samples of n
    d_raw = 100 * (F(raw.e.to_numpy(float)) - ref)
    d_rak = 100 * (F(raked.e.to_numpy(float)) - ref)
    ax.fill_between(x, -noise, noise, color=GRID, alpha=0.7, lw=0, label="sampling noise")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.plot(x, d_raw, color=ORANGE, lw=1.1, label="before calibration")
    ax.plot(x, d_rak, color=BLUE, lw=1.1, label="after calibration")
    ax.set_xlabel("$e$", fontsize=8, labelpad=2)
    ax.set_ylabel("CDF difference (%)", fontsize=8, labelpad=2)
    ax.set_xticks([0.2, 0.6, 1.0])
    lo, hi = min(d_raw.min(), d_rak.min(), -noise.max()), max(d_raw.max(), d_rak.max(), noise.max())
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.45 * (hi - lo))           # room for the legend at the top
    ax.legend(fontsize=7.2, loc="upper left", handlelength=1.2, borderaxespad=0.3, labelspacing=0.3)
    ax.tick_params(labelsize=7.2)
    panel_title(fig, ax, "CAMS: eccentricity", TITLE_Y)
    print("CAMS e: CDF difference, density alone %+.2f..%+.2f %%, after raking %+.2f..%+.2f %%, noise <= %.2f %%; "
          "after raking within 1 sigma at %.0f %% of the grid (raking: %s)"
          % (d_raw.min(), d_raw.max(), d_rak.min(), d_rak.max(), noise.max(),
             100 * np.mean(np.abs(d_rak) <= noise + 1e-12), gen.model.diag[-1]))

    E.save(fig, "fig_schematic", pad=0.02)


if __name__ == "__main__":
    E.setup(7.5)
    import matplotlib as mpl
    mpl.rcParams.update({"xtick.major.size": 2.5, "ytick.major.size": 2.5})
    main()
