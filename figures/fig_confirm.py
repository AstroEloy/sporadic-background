"""The preregistered confirmation on GMN 2020-2022 (v3.2, CRITERIOS_CONFIRMACION.md).

Left: mean bias of D* (synthetic/observed - 1) over the 20 evaluations of each
year, at N = 4000 and at the size of the band, in the three inclination bands,
with the 95 % interval of the protocol, mean +- 1.96 sd / sqrt(20) (sd with
ddof = 1, as confirm.judge). Criterion P1: every mean within +-7 % and every
interval within +-10 %.

Right: memorisation of every evaluation, its mean and its minimum per year.
Criterion P2: mean >= 0.90 and no evaluation below 0.85 (and a mean close
fraction <= 8.5 %, not drawn). Controls: positive (2022 only, GMN design: the
real orbits of the floor presented as a synthetic sample;
eval_gmn2022_0-20.json, key "positive_control") and negative (the seed-based
generator on splits 0-4 of the primary years; negative_gmn2021/2022.json).
The axis is broken between the two.

2021 and 2022 are the primary years; 2020 is secondary. Every number is read
from results/confirm and checked against VEREDICTO.json.
"""
import numpy as np

import style as E
import matplotlib.pyplot as plt     # noqa: E402
from matplotlib.lines import Line2D     # noqa: E402
from matplotlib.patches import Patch    # noqa: E402

YEARS = ["2020", "2021", "2022"]
PRIMARY = {"2021", "2022"}
KINDS = [("dstar4000", r"$D^*(4000)$", "o", True), ("dstar_n", r"$D^*(N)$, $N$ = partition size", "s", False)]
MEAN_LIM, CI_LIM, MEM_MEAN, MEM_MIN = 7.0, 10.0, 0.90, 0.85


def load():
    ver = E.load_json("confirm", "VEREDICTO.json")
    out = {}
    for y in YEARS:
        ev = E.load_json("confirm", "eval_gmn%s_0-20.json" % y)
        cells = {}
        for kind, *_ in KINDS:
            for b, _ in E.BANDS:
                x = 100 * (np.array([e[kind][b] for e in ev]) - 1)
                m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
                v = ver[y]["cells"]["%s %s" % (kind, b)]
                assert abs(m - 100 * v["mean"]) < 1e-9 and abs(se - 100 * v["se"]) < 1e-9, (y, kind, b)
                cells[(kind, b)] = (m, m - 1.96 * se, m + 1.96 * se)
        mem = np.array([e["memorisation"] for e in ev])
        assert abs(mem.mean() - ver[y]["memorisation"]["mean"]) < 1e-12 and abs(mem.min() - ver[y]["memorisation"]["min"]) < 1e-12
        r = dict(n=len(ev), cells=cells, mem=mem, close=np.mean([e["frac_below_p5"] for e in ev]))
        pcs = [e["positive_control"]["memorisation"] for e in ev if "positive_control" in e]
        if pcs:
            r["positive"] = np.array(pcs)
            assert abs(np.mean(pcs) - ver[y]["positive_control"]["memorisation"]) < 1e-12
        if y in PRIMARY:
            neg = np.array([e["memorisation"] for e in E.load_json("confirm", "negative_gmn%s.json" % y)])
            assert abs(neg.mean() - ver[y]["negative_control"]["memorisation"]) < 1e-12
            r["negative"] = neg
        r["verdict"] = {k: ver[y][k] for k in ("P1", "P2", "P3", "confirmed")}
        out[y] = r
    return out


def panel_bias(ax, R):
    ax.axhspan(-CI_LIM, CI_LIM, color=E.GRID, alpha=0.35, lw=0, zorder=0)
    ax.axhspan(-MEAN_LIM, MEAN_LIM, color=E.GRID, alpha=0.55, lw=0, zorder=0)
    ax.axhline(0, color=E.MUTED, lw=0.6, zorder=1)
    ticks, labels = [], []
    for k, (b, blab) in enumerate(E.BANDS):
        for j, y in enumerate(YEARS):
            x0 = 4 * k + j
            ticks.append(x0)
            labels.append(y)
            for d, (kind, klab, mk, filled) in zip((-0.17, 0.17), KINDS):
                m, lo, hi = R[y]["cells"][(kind, b)]
                ax.errorbar([x0 + d], [m], yerr=[[m - lo], [hi - m]], fmt=mk, ms=4.2, color=E.BLUE,
                            mfc=E.BLUE if filled else "white", mec=E.BLUE, mew=0.9, elinewidth=0.8, capsize=0,
                            zorder=3)
        ax.text(4 * k + 1, -0.085, blab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7)
    for t, y in zip(ax.get_xticklabels(), labels * 1):
        if y not in PRIMARY:
            t.set_color(E.MUTED)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.7, 10.7)
    ax.set_ylim(-12, 17)
    ax.set_yticks([-10, -7, -5, 0, 5, 7, 10])
    ax.set_ylabel("generator / observed $-$ 1 (%)")
    h = [Line2D([], [], ls="none", marker=mk, ms=4.2, color=E.BLUE, mfc=E.BLUE if filled else "white", mew=0.9)
         for _, _, mk, filled in KINDS]
    h += [Patch(color=E.GRID, alpha=0.55 + 0.35 * (1 - 0.55), lw=0), Patch(color=E.GRID, alpha=0.35, lw=0)]
    ax.legend(h, [k[1] for k in KINDS] + [r"$\pm$7 %: limit for the mean", r"$\pm$10 %: limit for the interval"],
              loc="upper center", ncol=2, fontsize=6.5, handletextpad=0.4, columnspacing=1.0,
              borderaxespad=0.4, labelspacing=0.25, handlelength=1.4)
    ax.text(0.985, 0.015, "mean and 95 % interval of 20 evaluations (2020 secondary)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=E.MUTED)


def panel_memorisation(ax_t, ax_b, R):
    rng = np.random.default_rng(0)                       # horizontal jitter of the dots only
    for j, y in enumerate(YEARS):
        mem = R[y]["mem"]
        ax_t.scatter(j + rng.uniform(-0.09, 0.09, len(mem)), mem, s=5, color=E.BLUE, alpha=0.35, lw=0, zorder=2)
        ax_t.plot([j], [mem.mean()], "o", ms=5.5, color=E.BLUE, mec="white", mew=0.6, zorder=4)
        ax_t.plot([j], [mem.min()], "v", ms=4.6, mfc="white", mec=E.BLUE, mew=0.9, zorder=4)
        if "positive" in R[y]:
            p = R[y]["positive"]
            ax_t.scatter(j + 0.32 + rng.uniform(-0.06, 0.06, len(p)), p, s=5, color=E.OBS, alpha=0.6, lw=0, zorder=2)
            ax_t.plot([j + 0.32], [p.mean()], "D", ms=4.6, color=E.OBS, mec="white", mew=0.6, zorder=4)
        if "negative" in R[y]:
            n = R[y]["negative"]
            ax_b.scatter(np.full(len(n), j) + rng.uniform(-0.06, 0.06, len(n)), n, s=5, color=E.ORANGE, alpha=0.6,
                         lw=0, zorder=2)
            ax_b.plot([j], [n.mean()], "s", ms=4.6, color=E.ORANGE, mec="white", mew=0.6, zorder=4)
    ax_t.axhline(MEM_MEAN, color=E.MUTED, lw=0.8, ls="--", zorder=1)
    ax_t.axhline(MEM_MIN, color=E.MUTED, lw=0.8, ls=":", zorder=1)
    ax_t.text(-0.62, MEM_MEAN - 0.003, "mean $\\geq$ 0.90", fontsize=6.5, color=E.MUTED, va="top")
    ax_t.text(-0.62, MEM_MIN - 0.003, "each $\\geq$ 0.85", fontsize=6.5, color=E.MUTED, va="top")
    ax_t.annotate("positive control\n(observed orbits)", (2 + 0.32, R["2022"]["positive"].mean()), xytext=(-9, -20),
                  textcoords="offset points", ha="right", va="center", fontsize=6.5, color=E.INK, linespacing=1.15)
    ax_b.text(-0.55, 0.122, "negative\ncontrol (PERT)", fontsize=6.5, ha="left", va="center", linespacing=1.15)
    ax_t.set_ylim(0.832, 1.04)
    ax_t.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax_b.set_ylim(0.095, 0.15)
    ax_b.set_yticks([0.10, 0.14])
    for ax in (ax_t, ax_b):
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
        ax.set_xlim(-0.65, 2.6)
    ax_t.spines["bottom"].set_visible(False)
    ax_b.spines["top"].set_visible(False)
    ax_t.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(YEARS, fontsize=7)
    ax_b.get_xticklabels()[0].set_color(E.MUTED)
    ax_b.tick_params(axis="x", length=0, pad=3)
    d = dict(transform=ax_t.transAxes, color=E.MUTED, clip_on=False, lw=0.6)      # break marks
    for x in (0, 1):
        ax_t.plot([x - 0.015, x + 0.015], [-0.012, 0.012], **d)
    d["transform"] = ax_b.transAxes
    for x in (0, 1):
        ax_b.plot([x - 0.015, x + 0.015], [1 - 0.036, 1 + 0.036], **d)
    ax_t.set_ylabel("nearest-neighbour ratio $R$")
    h = [Line2D([], [], ls="none", marker="o", ms=2.6, color=E.BLUE, alpha=0.5, mew=0),
         Line2D([], [], ls="none", marker="o", ms=5.5, color=E.BLUE, mec="white", mew=0.6),
         Line2D([], [], ls="none", marker="v", ms=4.6, mfc="white", mec=E.BLUE, mew=0.9)]
    ax_t.legend(h, ["single evaluation", "mean of 20", "minimum"], loc="upper left", fontsize=6.5,
                handletextpad=0.3, borderaxespad=0.3, labelspacing=0.25)


def main():
    R = load()
    for y in YEARS:
        r = R[y]
        print("GMN %s (%s): %s" % (y, "primary" if y in PRIMARY else "secondary",
                                   " ".join("%s %s" % (k, v) for k, v in r["verdict"].items())))
        for (kind, b), (m, lo, hi) in r["cells"].items():
            print("   %-9s %-8s %+.1f%%  [%+.1f, %+.1f]" % (kind, b, m, lo, hi))
        print("   memorisation %.3f (min %.3f), close %.1f%%%s%s" % (
            r["mem"].mean(), r["mem"].min(), 100 * r["close"],
            "; positive %.3f (%.3f-%.3f)" % (r["positive"].mean(), r["positive"].min(), r["positive"].max()) if "positive" in r else "",
            "; negative %.3f (%.3f-%.3f)" % (r["negative"].mean(), r["negative"].min(), r["negative"].max()) if "negative" in r else ""))
    fig = plt.figure(figsize=(E.WIDE, 72 * E.MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.15, 1], height_ratios=[3.2, 1], wspace=0.3, hspace=0.07)
    ax = fig.add_subplot(gs[:, 0])
    panel_bias(ax, R)
    ax_t, ax_b = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    panel_memorisation(ax_t, ax_b, R)
    fig.canvas.draw()
    pt, pb = ax_t.get_position(), ax_b.get_position()                 # label centred on both parts
    ax_t.yaxis.set_label_coords(-0.25, (0.5 * (pt.y1 + pb.y0) - pt.y0) / pt.height)
    ax.set_title("bias of the threshold (P1)", fontsize=8.5)
    ax_t.set_title("ratio $R$ (P2)", fontsize=8.5)
    E.save(fig, "fig_confirm")


if __name__ == "__main__":
    E.setup()
    main()
