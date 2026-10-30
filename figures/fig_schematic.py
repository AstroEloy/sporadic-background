"""The method in four steps, each with an inset of real data.

1  Representation. An orbit through the Earth is its heliocentric velocity V
   at the Earth: a direction d on the sphere (radial, transverse, normal frame)
   and an energy s = logit(|V|^2 / V_esc^2). Any (d, s) is a bound orbit that
   crosses the Earth's orbit. Inset: d of the CAMS orbits (Hammer projection,
   transverse = apex direction at the centre), coloured by s.
2  Adaptive kernels. Each orbit carries a von Mises-Fisher kernel on d (angular
   width h_d lambda_j) times a Gaussian on s (h_s sd(s) lambda_j), with
   Abramson factors lambda_j = (f_j/g)^-alpha. Inset: the kernels of 60 CAMS
   orbits of the final model (circles of radius theta_j), narrow where the
   orbits are dense.
3  Widths. (h_d, h_s, alpha) by 5-fold held-out likelihood; then h_d rises in
   steps of 5 % until the internal memorisation reaches tau. Inset: the path
   of the GMN 2023 model (deduplicated, 260 850 orbits, tau = 0.92).
4  Sampling and calibration. A draw takes an orbit, moves it inside its kernel
   and jitters its date by 0.5 deg; a pool 20 times larger is weighted so that
   the 7 one-dimensional distributions match the catalogue (raking) and n
   orbits are kept without replacement. Inset: CDF of e of the draws minus the
   catalogue's, before and after raking (CAMS model).

Models: models/cams.pkl and models/gmn2023.json (scripts/application.py fit).
"""
import json
import os
import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
MOD = os.environ.get("SPORADIC_MODELS", os.path.join(HERE, "..", "models"))
OUT = os.environ.get("SPORADIC_FIGURES", HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import common as C                         # noqa: E402
from sporadic_bg import validation as BT   # noqa: E402
from sporadic_bg.generator import load     # noqa: E402

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#d9d8d2"
BLUE, ORANGE = "#2a78d6", "#eb6834"

mpl.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif",
})

STEPS = [
    ("1  Representation",
     "$\\mathbf{V}$: heliocentric velocity at the Earth\n"
     "direction $\\mathbf{d}=\\mathbf{V}/|\\mathbf{V}|$ on the sphere\n"
     "energy $s=\\mathrm{logit}(|\\mathbf{V}|^2/V_\\mathrm{esc}^2)$\n"
     "every $(\\mathbf{d}, s)$ crosses the Earth's orbit"),
    ("2  Adaptive kernels",
     "vMF on $\\mathbf{d}$, width $h_d\\,\\lambda_j$\n"
     "Gaussian on $s$, width $h_s\\,\\sigma_s\\,\\lambda_j$\n"
     "$\\lambda_j=(f_j/g)^{-\\alpha}$ (Abramson)\n"
     "narrow where orbits are dense"),
    ("3  Widths",
     "$(h_d, h_s, \\alpha)$ by 5-fold likelihood,\n"
     "then $h_d \\times 1.05^k$ until the\n"
     "memorisation reaches $\\tau$\n"
     "$\\tau = 0.90$ (0.92 above 60 000)"),
    ("4  Sampling and raking",
     "draw $j$, move it within its kernel,\n"
     "jitter its date by $0.5^\\circ$\n"
     "rake a pool of $20n$ to the 7 marginals\n"
     "keep $n$, without replacement"),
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
                      ax.text(0.06, 0.62, body, transform=ax.transAxes, va="top", linespacing=1.45)))
        axes.append(ax)
    size = 6.6
    while size > 4:
        for t1, t2 in texts:
            t1.set_fontsize(size + 1.2)
            t2.set_fontsize(size)
        if all(fits(fig, ax, t) for ax, t in zip(axes, texts)):
            break
        size -= 0.1
    for a, b in zip(axes[:-1], axes[1:]):           # arrow to the next step
        pa, pb = a.get_position(), b.get_position()
        y = pa.y0 + 0.5 * pa.height
        fig.add_artist(FancyArrowPatch((pa.x1 + 0.003, y), (pb.x0 - 0.003, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=7, color=MUTED, lw=0.8))
    return axes


def panel_title(fig, ax, text, y):
    p = ax.get_position()
    fig.text(0.5 * (p.x0 + p.x1), y, text, ha="center", va="bottom", fontsize=7)


def main():
    gen = load(os.path.join(MOD, "cams.pkl"))
    base = gen.model.base
    rng = np.random.default_rng(BT.seed("fig_schematic"))

    fig = plt.figure(figsize=(180 / 25.4, 92 / 25.4))
    top = fig.add_gridspec(1, 4, left=0.005, right=0.995, top=0.995, bottom=0.75, wspace=0.12)
    step_boxes(fig, top)
    # bottom row: the maps need no y label, the two plots need room for one
    bot = fig.add_gridspec(1, 4, left=0.005, right=0.99, top=0.60, bottom=0.11, wspace=0.42,
                           width_ratios=[1, 1, 0.92, 0.92])
    TITLE_Y = 0.635

    # 1  directions of the CAMS orbits, coloured by energy
    ax = fig.add_subplot(bot[0, 0], projection="hammer")
    j = rng.choice(len(base.D), 12000, replace=False)
    lon, lat = hammer_ll(base.D[j])
    sc = ax.scatter(lon, lat, c=base.S[j], s=0.6, cmap="Blues", vmin=np.percentile(base.S, 2),
                    vmax=np.percentile(base.S, 98), lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(color=GRID, lw=0.4)
    fig.canvas.draw()
    p = ax.get_position()
    ax.set_position([p.x0, 0.60 - p.height - 0.02, p.width, p.height])     # maps hang from the top
    panel_title(fig, ax, "CAMS: $\\mathbf{d}$, colour $s$", TITLE_Y)
    p = ax.get_position()
    cax = fig.add_axes([p.x0 + 0.1 * p.width, p.y0 - 0.07, 0.8 * p.width, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("$s$ (high: near-parabolic)", fontsize=6.3, labelpad=1.5)
    cb.ax.tick_params(labelsize=6, length=2)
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
    panel_title(fig, ax, "CAMS model: kernels of 60 orbits", TITLE_Y)
    p = ax.get_position()
    fig.text(0.5 * (p.x0 + p.x1), MAP_BOTTOM - 0.07,
             "kernel radius $\\theta_j$ = %.1f$^\\circ$–%.1f$^\\circ$\n(5th–95th percentile)"
             % tuple(np.degrees(np.percentile(theta, [5, 95]))),
             ha="center", va="center", fontsize=6.3, color=MUTED, linespacing=1.3)

    # 3  memorisation path of the GMN 2023 model
    ax = fig.add_subplot(bot[0, 2])
    m = json.load(open(os.path.join(MOD, "gmn2023.json")))
    hd = [p["hd"] for p in m["path"]]
    mem = [p["memorisation"] for p in m["path"]]
    ax.axhline(0.92, color=ORANGE, lw=0.9, ls="--")
    ax.text(hd[0], 0.9212, "$\\tau$ = 0.92", color=ORANGE, fontsize=6.3, va="bottom")
    ax.plot(hd, mem, "-o", color=BLUE, ms=3.5, mec="white", mew=0.5, lw=1.1)
    ax.plot(hd[0], mem[0], "o", ms=6, mfc="none", mec=INK, mew=0.7)
    ax.annotate("likelihood\noptimum", (hd[0], mem[0]), xytext=(7, 0), textcoords="offset points",
                fontsize=6.2, va="center", linespacing=1.2)
    ax.annotate("chosen", (hd[-1], mem[-1]), xytext=(-5, -10), textcoords="offset points",
                fontsize=6.2, ha="right")
    ax.set_xlabel("$h_d$ (rad)", fontsize=7, labelpad=2)
    ax.set_ylabel("memorisation", fontsize=7, labelpad=2)
    ax.set_xticks([0.030, 0.033, 0.036])
    ax.set_yticks([0.88, 0.90, 0.92])
    ax.tick_params(labelsize=6.3)
    ax.set_ylim(0.87, 0.93)
    panel_title(fig, ax, "GMN 2023 model (260 850 orbits)", TITLE_Y)

    # 4  raking: CDF of e minus the catalogue's, before and after
    ax = fig.add_subplot(bot[0, 3])
    cat = C.catalogue("cams")
    n = len(cat)
    raw = base.sample(n, np.random.default_rng(BT.seed("fig_schematic", "raw")))
    raked = gen.sample(n, np.random.default_rng(BT.seed("fig_schematic", "raked")))
    x = np.linspace(0.2, 1.0, 400)
    F = lambda v: np.searchsorted(np.sort(v), x, side="right") / len(v)
    ref = F(cat.e.to_numpy(float))
    noise = 100 * np.sqrt(2 * ref * (1 - ref) / n)          # sd of the difference of two samples of n
    ax.fill_between(x, -noise, noise, color=GRID, alpha=0.7, lw=0, label="sampling noise (1$\\sigma$)")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.plot(x, 100 * (F(raw.e.to_numpy(float)) - ref), color=ORANGE, lw=1.1, label="density alone")
    ax.plot(x, 100 * (F(raked.e.to_numpy(float)) - ref), color=BLUE, lw=1.1, label="after raking")
    ax.set_xlabel("$e$", fontsize=7, labelpad=2)
    ax.set_ylabel("CDF difference (%)", fontsize=7, labelpad=2)
    ax.set_xticks([0.2, 0.6, 1.0])
    ax.set_ylim(-0.5, 1.0)
    ax.set_yticks([-0.4, 0, 0.4, 0.8])
    ax.legend(fontsize=6, loc="upper left", handlelength=1.2, borderaxespad=0.3, labelspacing=0.3)
    ax.tick_params(labelsize=6.3)
    panel_title(fig, ax, "CAMS model: eccentricity", TITLE_Y)

    fig.savefig(os.path.join(OUT, "fig_schematic.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, "fig_schematic.png"), dpi=200, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
