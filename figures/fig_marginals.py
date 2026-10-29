"""Observed against the generator, out of sample (split k = 0 of the second
round, chosen in advance).

The generator is fitted on one half of the catalogue; the figures compare its
sample with the other half, which it has never seen.

  fig_marginals.pdf  the seven 1D distributions; each panel gives the K-S
                     distance in units of the null mean (round record).
                     The marginals are calibrated to the training half by
                     construction (raking), so this is a check of the
                     calibration out of sample, not a test of the density.
  fig_2d.pdf         density in (q, i), which raking does not touch: held-out
                     half, synthetic sample and their difference in units of
                     the Poisson error of the bin.

Data: results/marginals_<cat>_k0.npz (data_marginals.py) and results/round2_*.json.
"""
import glob
import json
import os

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("SPORADIC_RESULTS", os.path.join(HERE, "..", "results"))
OUT = os.environ.get("SPORADIC_FIGURES", HERE)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#d9d8d2"
OBS, SYN = "#9a998f", "#2a78d6"

CATS = [("cams", "CAMS", "round2_cams_*.json", "cams k0"),
        ("gmn2023", "GMN 2023", "round2_gmn2023_*.json", "g23 k0")]
COLS = [("q", "$q$ (au)", (0, 1.02), (0, 0.5, 1)), ("e", "$e$", (0, 1), (0, 0.5, 1)),
        ("i", r"$i$ ($^\circ$)", (0, 180), (0, 90, 180)), ("node", r"$\Omega$ ($^\circ$)", (0, 360), (0, 180, 360)),
        ("w", r"$\omega$ ($^\circ$)", (0, 360), (0, 180, 360)),
        ("vg", r"$v_\mathrm{g}$ (km s$^{-1}$)", (10, 72), (20, 40, 60)), ("inva", "$1/a$ (au$^{-1}$)", None, None)]

mpl.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif",
})


def load(cat, tag, pat):
    d = np.load(os.path.join(RESULTS, "marginals_%s_k0.npz" % cat))
    cols = list(d["cols"])
    rec = next(e for f in glob.glob(os.path.join(RESULTS, pat)) for e in json.load(open(f)) if e["tag"] == tag)
    return {k: {c: d[k][:, j] for j, c in enumerate(cols)} for k in ("train", "test", "synthetic")}, rec, str(d["widths"])


def fig_marginals():
    fig, axes = plt.subplots(len(CATS), len(COLS), figsize=(180 / 25.4, 66 / 25.4),
                             gridspec_kw=dict(hspace=0.75, wspace=0.32))
    for r, (cat, title, pat, tag) in enumerate(CATS):
        D, rec, _ = load(cat, tag, pat)
        for j, (c, lab, rng, ticks) in enumerate(COLS):
            ax = axes[r, j]
            rng = rng or tuple(np.percentile(D["test"][c], [0.5, 99.5]))
            bins = np.linspace(*rng, 41)
            ax.hist(D["test"][c], bins, color=OBS, alpha=0.55, lw=0, density=True, label="held-out half")
            ax.hist(D["synthetic"][c], bins, histtype="step", color=SYN, lw=1.1, density=True, label="generator")
            m = rec["marginals"][c]
            ax.text(1.0, 1.04, "%.2f" % m["ratio"], transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                    color=INK if m["passed"] else "#e34948")
            ax.set_yticks([])
            ax.set_xlim(rng)
            if ticks:
                ax.set_xticks(ticks)
                ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
            ax.tick_params(labelsize=6.5)
            ax.set_xlabel(lab, fontsize=7.5, labelpad=1)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
        axes[r, 0].set_ylabel(title, fontsize=8.5)
    axes[0, -1].legend(loc="lower right", bbox_to_anchor=(1.05, 1.22), fontsize=7, ncol=2, handlelength=1.4)
    fig.text(0.11, 0.985, "numbers: K-S distance to the held-out half / its null mean (red: above the null p95)",
             fontsize=6.5, color=MUTED, va="bottom")
    fig.savefig(os.path.join(OUT, "fig_marginals.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_marginals.png"), dpi=200, bbox_inches="tight")


def fig_2d():
    qb, ib = np.linspace(0, 1.02, 35), np.linspace(0, 180, 37)
    fig = plt.figure(figsize=(180 / 25.4, 108 / 25.4))
    gs = fig.add_gridspec(len(CATS), 6, width_ratios=[1, 1, 0.05, 0.32, 1, 0.05], hspace=0.22, wspace=0.08)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in (0, 1, 4)] for r in range(len(CATS))])
    cax = [(fig.add_subplot(gs[r, 2]), fig.add_subplot(gs[r, 5])) for r in range(len(CATS))]
    for r, (cat, title, pat, tag) in enumerate(CATS):
        D, rec, _ = load(cat, tag, pat)
        Ho, _, _ = np.histogram2d(D["test"]["q"], D["test"]["i"], [qb, ib])
        Hs, _, _ = np.histogram2d(D["synthetic"]["q"], D["synthetic"]["i"], [qb, ib])
        Hs *= Ho.sum() / Hs.sum()
        top = np.percentile(Ho[Ho > 0], 99)
        for j, (H, lab) in enumerate([(Ho, "held-out half"), (Hs, "generator")]):
            im = axes[r, j].pcolormesh(qb, ib, H.T, cmap="Blues", vmin=0, vmax=top, rasterized=True)
            axes[r, j].set_title("%s: %s" % (title, lab), fontsize=8)
        z = np.where(Ho + Hs > 0, (Hs - Ho) / np.sqrt(np.maximum(Ho + Hs, 1)), 0)
        imz = axes[r, 2].pcolormesh(qb, ib, z.T, cmap="RdBu_r", vmin=-4, vmax=4, rasterized=True)
        axes[r, 2].set_title("%s: (generator $-$ held-out) / $\\sigma$" % title, fontsize=8)
        axes[r, 2].text(0.97, 0.03, "rms %.2f" % np.sqrt(np.mean(z[Ho + Hs > 0] ** 2)),
                        transform=axes[r, 2].transAxes, ha="right", va="bottom", fontsize=7)
        axes[r, 0].set_ylabel(r"$i$ ($^\circ$)")
        fig.colorbar(im, cax=cax[r][0], label="orbits per bin")
        fig.colorbar(imz, cax=cax[r][1], ticks=[-4, -2, 0, 2, 4])
        for ax in axes[r, 1:]:
            ax.tick_params(labelleft=False)
        if r < len(CATS) - 1:
            for ax in axes[r]:
                ax.tick_params(labelbottom=False)
    for ax in axes[-1]:
        ax.set_xlabel("$q$ (au)")
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    fig.savefig(os.path.join(OUT, "fig_2d.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_2d.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    fig_marginals()
    fig_2d()
