"""Memorisation against fidelity: the two ways a generator fails.

Every point is one evaluation of the second round: a generator is fitted on
one half of the catalogue and judged against the other half (20 independent
splits; CAMS and GMN 2023).

  x  memorisation = median nearest-neighbour distance (D_SH) from the
     synthetic orbits to the training half / the same from the held-out half.
     1 = as far from the training orbits as an independent sample; 0 = copies.
  y  chi-square of the joint distribution against the held-out half, in units
     of its value for two real halves (1 = as good as an independent sample).

The seed-based generator is faithful because it copies. The generators in
orbital elements (KDns and a KDE in elements) do not copy but miss the joint
distribution, and a third of their orbits do not reach the Earth's orbit.
Generators without results (e.g. KDns on GMN) are left out.

Data: results/round2_*.json and results/compare_*.json.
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

PANELS = [("CAMS", "cams"), ("GMN 2023", "gmn2023")]
GENS = [("this", "round2_%s_*.json", "this work", "#2a78d6", "o"),
        ("seed", "compare_%s_seed-based_*.json", "seed-based", "#eb6834", "s"),
        ("orb", "compare_%s_element-kde_*.json", "KDE in orbital elements", "#1baf7a", "^"),
        ("kdns", "compare_%s_kdns_*.json", "KDns (Vida et al.)", "#6250d6", "D"),
        ("shober", "compare_%s_shober_*.json", "Shober (2026) KDE", "#e87ba4", "v"),
        ("shober-isj", "compare_%s_shober-isj_*.json", "Shober (2026) KDE, ISJ", "#008300", "P")]
MEM_MIN, CHI2_MAX = 0.90, 1.3            # acceptance criteria C2 and C1b

mpl.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif",
})


def main():
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 70 / 25.4), sharey=True,
                             gridspec_kw=dict(wspace=0.06))
    for ax, (title, cat) in zip(axes, PANELS):
        ax.add_patch(plt.Rectangle((MEM_MIN, 0.5), 1.1 - MEM_MIN, CHI2_MAX - 0.5,
                                   color=GRID, alpha=0.55, lw=0, zorder=0))
        ax.text(MEM_MIN + 0.008, 1.33, "accepted", fontsize=7, color=MUTED, va="bottom")
        crossing, xmax = [], 1.05
        for key, pat, lab, col, mk in GENS:
            ev = [e for f in sorted(glob.glob(os.path.join(RESULTS, pat % cat))) for e in json.load(open(f))]
            if not ev:
                continue
            x = np.array([e["memorisation"] for e in ev])
            xmax = max(xmax, float(x.max()) + 0.03)
            y = np.array([e["chi2"] for e in ev])
            if key == "kdns":                        # hollow and behind: "orb" falls on the same place in CAMS
                ax.scatter(x, y, s=30, marker=mk, facecolor="none", edgecolor=col, lw=0.8, label=lab, zorder=2)
            else:
                ax.scatter(x, y, s=16, marker=mk, color=col, edgecolor="white", lw=0.5, label=lab, zorder=3)
            nodes = np.mean([e["nodes"] for e in ev])
            if nodes < 0.99:
                crossing.append((nodes, x, y))
        if crossing:                                 # one note for the element-space generators
            x = np.concatenate([c[1] for c in crossing])
            y = np.concatenate([c[2] for c in crossing])
            ax.annotate("%s %% of orbits\nEarth-crossing" % " and ".join(sorted({"%.0f" % (100 * c[0]) for c in crossing})),
                        (x.min(), np.median(y)), xytext=(-8, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=7, color=MUTED)
        ax.set_yscale("log")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0.8, 6.5)
        ax.set_yticks([1, 1.3, 2, 3, 5])
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("memorisation")
    fig.text(0.5, -0.08, "memorisation: 1 = as far from the training orbits as an independent sample; 0 = copies",
             ha="center", fontsize=7, color=MUTED)
    axes[0].set_ylabel(r"$\chi^2$ against the held-out half / null")
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    axes[0].legend(h, l, loc="center left", fontsize=7.5, handletextpad=0.3)
    fig.savefig(os.path.join(OUT, "fig_frontier.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_frontier.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
