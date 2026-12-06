"""Memorisation against fidelity: the two ways a generator fails (v3.2).

Top row (a): every point is one evaluation of round 2. The
generator is fitted on one half of the catalogue and judged against the other
half (20 independent splits; CAMS and GMN 2023).
  x  memorisation = median nearest-neighbour D_SH from the synthetic orbits to
     the training half / the same from the held-out half (1 = as far from the
     training orbits as an independent sample; 0 = copies)
  y  chi-square of the omega-q histogram against the held-out half, in units
     of its value for two real halves
Data: results/round2_<cat>_0-20.json (VERA) and
results/compare_<cat>_<generator>_0-20.json (the others, ME4 of Jopek 2021
included). Of the solar-longitude
nulls only the plain shift (sol-shift) is drawn: it is the clean one (the e < 1
filter of nulls.py removes 3-4 % of the orbits of the other variants and
0.6-0.7 % of this one, RESULTADO_F3). Set NULLS = () to leave it out.

Bottom row (b), new: the frontier (results/frontier_<cat>_0-3.json). Each
family is run over its own smoothing scale; every point is one scale, the mean
of 3 splits, at its memorisation and its largest |bias of D*(N)| over the
three inclination bands (mean bias over the splits, then the largest of the
three in absolute value). The generator is swept in tau (0, 0.85, 0.90, 0.95,
1); alpha = 0 (fixed kernels, tau = 0.90) is a point of its own. ME4 has no
smoothing scale: it is one point, the mean of the same three splits (k0-k2) of
results/compare_<cat>_jopek-me4_0-20.json. The dashed line is memorisation = 0.90.
"""
import glob
import os

import matplotlib as mpl
import numpy as np

import style as E
import matplotlib.pyplot as plt     # noqa: E402

PANELS = [("cams", "CAMS"), ("gmn2023", "GMN 2023")]
GENS = [("this work", "round2_%s_0-20.json", "VERA", E.BLUE, "o"),
        ("seed-based", "compare_%s_seed-based_0-20.json", "PERT", E.ORANGE, "s"),
        ("element-kde", "compare_%s_element-kde_0-20.json", "KDE-el", E.GREEN, "^"),
        ("kdns", "compare_%s_kdns_0-20.json", "KDns (Vida et al. 2017)", E.PURPLE, "D"),
        ("shober", "compare_%s_shober_0-20.json", "KDE-geo (Shober 2026), Silverman scale", E.PINK, "v"),
        ("shober-isj", "compare_%s_shober-isj_0-20.json", "KDE-geo, ISJ bandwidths", E.DKGREEN, "P"),
        ("jopek-me4", "compare_%s_jopek-me4_0-20.json", "ME4 (Jopek 2021)", E.AMBER, "h")]
ME4 = "compare_%s_jopek-me4_0-20.json"
FRONTIER_SPLITS = ("k0", "k1", "k2")     # the splits of results/frontier_<cat>_0-3.json
NULLS = [("sol-shift", "compare_%s_sol-shift_0-20.json", r"solar longitude shifted by 10$^\circ$–30$^\circ$", E.MUTED, "X")]
# frontier families: (family in frontier.py, colour, marker, how its scale is written)
FAMILIES = [("generator", E.BLUE, "o", "tau"),
            ("seed-based", E.ORANGE, "s", "x"),
            ("element-kde", E.GREEN, "^", "x"),
            ("shober", E.PINK, "v", "x")]
MEM_MIN, CHI2_MAX = 0.90, 1.3            # acceptance of the rounds (C2, C1b)
XLIM = (0, 1.56)


def round2(cat):
    out = []
    for key, pat, lab, col, mk in GENS + list(NULLS):
        p = E.result(pat % cat)
        if not os.path.exists(p):
            continue
        ev = [e for e in E.load_json(pat % cat) if e.get("generator", key) == key]
        out.append((key, lab, col, mk, ev))
    return out


def frontier(cat):
    """{family: [(scale, memorisation, largest |bias| (%), bias per band (%), splits), ...]} sorted by
    scale; memorisation and biases are means over the splits (as frontier.py summary)."""
    ev = [e for f in sorted(glob.glob(E.result("frontier_%s_*.json" % cat))) for e in E.load_json(os.path.basename(f))]
    rows = {}
    for e in ev:
        rows.setdefault((e["family"], e["scale"]), []).append(e)
    fam = {}
    for (f, sc), es in rows.items():
        mem = float(np.mean([e["memorisation"] for e in es]))
        bias = [100 * (np.mean([e["dstar_n"][b] for e in es]) - 1) for b, _ in E.BANDS]
        fam.setdefault(f, []).append((sc, mem, max(abs(x) for x in bias), bias, len(es)))
    return {f: sorted(v) for f, v in fam.items()}


def fmt_tau(t):
    return {0.0: "0", 1.0: "1"}.get(t, "%.2f" % t)


def panel_round2(ax, cat):
    ax.add_patch(plt.Rectangle((MEM_MIN, 0.5), XLIM[1] - MEM_MIN, CHI2_MAX - 0.5,
                               color=E.GRID, alpha=0.55, lw=0, zorder=0))
    ax.text(MEM_MIN + 0.008, 1.33, "accepted", fontsize=7, color=E.MUTED, va="bottom")
    crossing = []
    for key, lab, col, mk, ev in round2(cat):
        x = np.array([e["memorisation"] for e in ev])
        y = np.array([e["chi2"] for e in ev])
        if key == "kdns":                        # hollow and behind: element-kde falls on the same place in CAMS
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
                    ha="right", va="center", fontsize=7, color=E.MUTED)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 6.5)
    ax.set_yticks([1, 1.3, 2, 3, 5])
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())


# label of each point of panel (b): (dx, dy) in points, alignment; placed by hand
# after looking at the figure so that no label touches a line or a marker
DEFAULT = {"seed-based": (4, -2, "left", "top"), "element-kde": (4, 3, "left", "bottom"),
           "shober": (4, 3, "left", "bottom"), "generator": (5, 0, "left", "center"),
           "generator a=0": (5, 0, "left", "center"), "jopek-me4": (0, -6, "center", "top")}
LABELS = {("cams", "element-kde", 0.5): (-3, 3, "right", "bottom"),
          ("cams", "element-kde", 1): (0, 5, "center", "bottom"),
          ("cams", "element-kde", 2): (-3, 4, "right", "bottom"),
          ("cams", "shober", 0.35): (-4, -3, "right", "top"),
          ("cams", "shober", 0.5): (-4, -3, "right", "top"),
          ("cams", "shober", 0.7): (-5, 14, "right", "bottom"),           # with a leader line
          ("cams", "shober", 1.0): (4, -3, "left", "top"),
          ("cams", "shober", 1.5): (4, -3, "left", "top"),
          ("cams", "generator", 0.0): (-38, -16, "right", "center"),       # with a leader line
          ("cams", "generator", 0.95): (6, -1, "left", "center"),
          ("gmn2023", "element-kde", 0.5): (-5, 0, "right", "center"),
          ("gmn2023", "element-kde", 1): (-5, 0, "right", "center"),
          ("gmn2023", "element-kde", 2): (5, 0, "left", "center"),
          ("gmn2023", "shober", 0.35): (-5, 0, "right", "center"),
          ("gmn2023", "shober", 0.5): (0, -5, "center", "top"),
          ("gmn2023", "shober", 0.7): (2, -8, "left", "top"),
          ("gmn2023", "shober", 1.0): (4, -3, "left", "top"),
          ("gmn2023", "shober", 1.5): (4, -3, "left", "top")}
LEADER = {("cams", "generator", 0.0), ("cams", "shober", 0.7)}
ADOPTED = 0.90                     # the generator as used (ringed)


def label_of(fam, scales, how):
    if how != "tau":
        return r"$\times$%g" % scales[0]
    if len(scales) > 1:
        return r"$\tau \leq$ %s" % fmt_tau(max(scales))
    return r"$\tau$ = %s" % fmt_tau(scales[0])


def place(ax, cat, fam, sc, xy, txt):
    dx, dy, ha, va = LABELS.get((cat, fam, sc), DEFAULT[fam])
    kw = dict(arrowprops=dict(arrowstyle="-", color=E.MUTED, lw=0.5, shrinkA=1, shrinkB=3)) \
        if (cat, fam, sc) in LEADER else {}
    ax.annotate(txt, xy, xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=E.INK,
                ha=ha, va=va, **kw)


def panel_frontier(ax, cat):
    F = frontier(cat)
    ax.axvline(MEM_MIN, color=E.MUTED, lw=0.8, ls="--", zorder=1)
    ax.text(MEM_MIN + 0.008, 72, "%.2f" % MEM_MIN, fontsize=6.3, color=E.MUTED, va="top")
    for fam, col, mk, how in FAMILIES:
        pts = F.get(fam)
        if not pts:
            continue
        x = np.array([p[1] for p in pts])
        y = np.array([p[2] for p in pts])
        ax.plot(x, y, "-", color=col, lw=1.0, zorder=2)
        ax.scatter(x, y, s=22, marker=mk, color=col, edgecolor="white", lw=0.5, zorder=3)
        groups = []                      # scales that land on the same point (tau that does not act)
        for p in pts:
            for g in groups:
                if abs(g[0][1] - p[1]) < 1e-9 and abs(g[0][2] - p[2]) < 1e-9:
                    g.append(p)
                    break
            else:
                groups.append([p])
        for g in groups:
            sc = [p[0] for p in g]
            place(ax, cat, fam, sc[0], (g[0][1], g[0][2]), label_of(fam, sc, how))
            if how == "tau" and ADOPTED in sc:
                ax.plot(g[0][1], g[0][2], "o", ms=7.5, mfc="none", mec=E.INK, mew=0.7, zorder=4)
    a0 = F.get("generator a=0")
    if a0:
        sc, mem, mb, bias, n = a0[0]
        ax.scatter([mem], [mb], s=26, marker="o", facecolor="white", edgecolor=E.BLUE, lw=1.0, zorder=4,
                   label=r"VERA, fixed kernels ($\gamma$ = 0)")
        place(ax, cat, "generator a=0", sc, (mem, mb), r"$\gamma$ = 0")
    if os.path.exists(E.result(ME4 % cat)):     # ME4: no scale, one point (mean of the frontier splits)
        ev = [e for e in E.load_json(ME4 % cat) if e["tag"].split()[1] in FRONTIER_SPLITS]
        assert len(ev) == len(FRONTIER_SPLITS), ev
        mem = float(np.mean([e["memorisation"] for e in ev]))
        bias = [100 * (np.mean([e["dstar_n"][b] for e in ev]) - 1) for b, _ in E.BANDS]
        mb = max(abs(x) for x in bias)
        ax.scatter([mem], [mb], s=30, marker="h", color=E.AMBER, edgecolor="white", lw=0.5, zorder=3)
        place(ax, cat, "jopek-me4", 0, (mem, mb), "ME4")
        F["jopek-me4"] = [(0, mem, mb, bias, len(ev))]
    ax.set_yscale("log")
    ax.set_ylim(0.9, 80)
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    return F


def main():
    fig, axes = plt.subplots(2, 2, figsize=(E.WIDE, 128 * E.MM), sharex=True,
                             gridspec_kw=dict(wspace=0.06, hspace=0.08))
    for k, (cat, title) in enumerate(PANELS):
        panel_round2(axes[0, k], cat)
        F = panel_frontier(axes[1, k], cat)
        axes[0, k].set_title(title, fontsize=8.5)
        axes[1, k].set_xlabel("nearest-neighbour ratio $R$")
        axes[1, k].set_xlim(*XLIM)
        axes[1, k].set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])     # none at the right edge, next to the 0 of the next panel
        if k:
            axes[0, k].tick_params(labelleft=False)
            axes[1, k].tick_params(labelleft=False)
        print(cat)
        for fam, pts in sorted(F.items()):
            for sc, mem, mb, bias, n in pts:
                print("  %-14s %5g  mem %.3f  max|bias| %5.1f  (%s)  splits %d"
                      % (fam, sc, mem, mb, " ".join("%+.1f" % b for b in bias), n))
    axes[0, 0].set_ylabel("$\\chi^2$ against the comparison\nsubsample / reference")
    axes[1, 0].set_ylabel("largest $|$bias of $D^*(N)|$\nover the partitions (%)")
    for ax, t in ((axes[0, 0], "(a)"), (axes[1, 0], "(b)")):
        ax.text(0.015, 0.975, t, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, weight="bold")
    fig.align_ylabels(axes[:, 0])
    axes[1, 0].plot([], [], "o", ms=7.5, mfc="none", mec=E.INK, mew=0.7,
                    label=r"ringed: VERA as used ($\tau$ = 0.90)")
    h, l = [], []
    for ax in axes.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.035), ncol=3, fontsize=7.5,
               handletextpad=0.3, columnspacing=1.2)
    fig.text(0.5, -0.115, "$R$ = 1: as far from the input orbits as an independent observed sample; $R$ = 0: copies",
             ha="center", fontsize=7, color=E.MUTED)
    E.save(fig, "fig_frontier")


if __name__ == "__main__":
    E.setup()
    main()
