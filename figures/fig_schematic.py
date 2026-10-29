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
     "$\\mathbf{V}$: heliocentric velocity at Earth\n"
     "direction $\\mathbf{d}=\\mathbf{V}/|\\mathbf{V}|$ (sphere)\n"
     "energy $s=\\mathrm{logit}(|\\mathbf{V}|^2/V_\\mathrm{esc}^2)$\n"
     "any $(\\mathbf{d}, s)$ crosses the Earth"),
    ("2  Adaptive kernels",
     "vMF on $\\mathbf{d}$, width $h_d\\,\\lambda_j$\n"
     "Gaussian on $s$, width $h_s\\,\\sigma_s\\,\\lambda_j$\n"
     "$\\lambda_j=(f_j/g)^{-\\alpha}$ (Abramson)\n"
     "narrow where orbits are dense"),
    ("3  Widths",
     "$(h_d, h_s, \\alpha)$: 5-fold likelihood\n"
     "then $h_d \\times 1.05^k$ until the\n"
     "internal memorisation $\\geq \\tau$\n"
     "($\\tau$ = 0.90; 0.92 above 60 000)"),
    ("4  Sampling, calibration",
     "draw $j$, move it inside its kernel,\n"
     "date $\\lambda_\\odot \\pm 0.5^\\circ$; pool of $20n$\n"
     "rake to the 7 1D distributions\n"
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


def main():
    gen = load(os.path.join(MOD, "cams.pkl"))
    base = gen.model.base
    rng = np.random.default_rng(BT.seed("fig_schematic"))

    fig = plt.figure(figsize=(180 / 25.4, 88 / 25.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.8, 1], hspace=0.12, wspace=0.32,
                          left=0.01, right=0.99, top=0.98, bottom=0.12)
    for k, (title, body) in enumerate(STEPS):
        ax = fig.add_subplot(gs[0, k])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0,rounding_size=0.06",
                                    transform=ax.transAxes, fc="#f4f3ef", ec=GRID, lw=0.6))
        ax.text(0.06, 0.88, title, transform=ax.transAxes, fontsize=8, weight="bold", va="top")
        ax.text(0.06, 0.68, body, transform=ax.transAxes, fontsize=6.2, va="top", linespacing=1.45)
        if k < 3:                                    # arrow to the next step
            a, b = gs[0, k].get_position(fig), gs[0, k + 1].get_position(fig)
            y = a.y0 + 0.5 * a.height
            fig.add_artist(FancyArrowPatch((a.x0 + 0.98 * a.width, y), (b.x0 + 0.02 * b.width, y),
                                           transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.8))

    # 1  directions of the CAMS orbits, coloured by energy
    ax = fig.add_subplot(gs[1, 0], projection="hammer")
    j = rng.choice(len(base.D), 12000, replace=False)
    lon, lat = hammer_ll(base.D[j])
    sc = ax.scatter(lon, lat, c=base.S[j], s=0.6, cmap="Blues", vmin=np.percentile(base.S, 2),
                    vmax=np.percentile(base.S, 98), lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(color=GRID, lw=0.4)
    ax.set_title("CAMS: $\\mathbf{d}$, colour $s$", fontsize=7, pad=3)
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.06, pad=0.04, aspect=25)
    cb.set_label("$s$ (high: near-parabolic)", fontsize=6.3)
    cb.ax.tick_params(labelsize=6)

    # 2  kernels of 60 orbits on the same projection
    ax = fig.add_subplot(gs[1, 1], projection="hammer")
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
    ax.set_title("CAMS model: kernels of 60 orbits", fontsize=7, pad=3)
    ax.text(0.5, -0.32, "$\\theta_j$ from %.1f$^\\circ$ to %.1f$^\\circ$ (5–95 %%)"
            % tuple(np.degrees(np.percentile(theta, [5, 95]))), transform=ax.transAxes,
            ha="center", fontsize=6.3, color=MUTED)

    # 3  memorisation path of the GMN 2023 model
    ax = fig.add_subplot(gs[1, 2])
    m = json.load(open(os.path.join(MOD, "gmn2023.json")))
    hd = [p["hd"] for p in m["path"]]
    mem = [p["memorisation"] for p in m["path"]]
    ax.axhline(0.92, color=ORANGE, lw=0.9, ls="--")
    ax.text(hd[0], 0.9215, "$\\tau$ = 0.92", color=ORANGE, fontsize=6.5, va="bottom")
    ax.plot(hd, mem, "-o", color=BLUE, ms=3.5, mec="white", mew=0.5, lw=1.1)
    ax.plot(hd[0], mem[0], "o", ms=6, mfc="none", mec=INK, mew=0.7)
    ax.annotate("likelihood optimum", (hd[0], mem[0]), xytext=(7, 0), textcoords="offset points",
                fontsize=6.3, va="center")
    ax.annotate("chosen", (hd[-1], mem[-1]), xytext=(-4, -12), textcoords="offset points",
                fontsize=6.3, ha="right")
    ax.set_xlabel("$h_d$ (rad)", fontsize=7)
    ax.set_ylabel("internal memorisation", fontsize=7)
    ax.set_title("GMN 2023 model (260 850 orbits)", fontsize=7, pad=3)
    ax.tick_params(labelsize=6.5)
    ax.set_ylim(0.87, 0.93)

    # 4  raking: CDF of e minus the catalogue's, before and after
    ax = fig.add_subplot(gs[1, 3])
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
    ax.set_xlabel("$e$", fontsize=7)
    ax.set_ylabel("CDF $-$ catalogue CDF (%)", fontsize=7)
    ax.set_title("CAMS model: eccentricity", fontsize=7, pad=3)
    ax.set_ylim(-0.5, 1.0)
    ax.legend(fontsize=6.3, loc="upper left", handlelength=1.4)
    ax.tick_params(labelsize=6.5)

    fig.savefig(os.path.join(OUT, "fig_schematic.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_schematic.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
