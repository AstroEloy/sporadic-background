"""Observed against the generator, out of sample (split k = 0 of round 2, v3.2).

The generator is fitted on one half of the catalogue; the figures compare its
sample with the other half, which it has never seen.

  fig_marginals  the seven 1D distributions; each panel gives the K-S distance
                 in units of the null mean (round-2 record). The marginals are
                 calibrated to the training half by construction (raking), so
                 this is a check of the calibration out of sample, not a test
                 of the model.
  fig_2d         density in (q, i), which raking does not touch: held-out half,
                 generator sample and their difference in units of the Poisson
                 error of the bin.

Nothing is refitted. The split is rebuilt with common.round2_cases(cat, 0, 1);
the model is the one round 2 fitted on its training half, read from
SPORADIC_MODELS/fits under the name common.fitted gives it (the tag and the
SHA-1 of the training orbits): cams_k0_08dded2e90ab.pkl and
g23_k0_c482e939c58f.pkl. Its n_fit must equal the training size.

The synthetic sample is drawn with the key of round 2, validation.seed(tag, "S")
(tag "cams k0" or "g23 k0"), so it is the very sample round 2 judged; the
script recomputes the chi2 of the record from it and stops if it differs.
The K-S numbers of fig_marginals come from the record, where they were measured
against a sample 5 times larger (key (tag, "big")).
"""
import hashlib
import os

import matplotlib as mpl
import numpy as np

import style as E

E.use_repo()
import common as C                          # noqa: E402
import matplotlib.pyplot as plt             # noqa: E402
from sporadic_bg import generator as GEN    # noqa: E402
from sporadic_bg import validation as V     # noqa: E402

INK, MUTED, OBS, GEN_C = E.INK, E.MUTED, E.OBS, E.BLUE
CATS = [("cams", "CAMS"), ("gmn2023", "GMN 2023")]
COLS = [("q", "$q$ (au)", (0, 1.02), (0, 0.5, 1)), ("e", "$e$", (0, 1), (0, 0.5, 1)),
        ("i", r"$i$ ($^\circ$)", (0, 180), (0, 90, 180)), ("node", r"$\Omega$ ($^\circ$)", (0, 360), (0, 180, 360)),
        ("w", r"$\omega$ ($^\circ$)", (0, 360), (0, 180, 360)),
        ("vg", r"$v_\mathrm{g}$ (km s$^{-1}$)", (10, 72), (20, 40, 60)), ("inva", "$1/a$ (au$^{-1}$)", None, None)]


def model_path(tag, tr):
    """The file common.fitted keeps the fit of tr under (it is never refitted here)."""
    h = hashlib.sha1(np.ascontiguousarray(tr[["lam_sc", "beta_g", "vg", "sol"]].to_numpy(float)).tobytes())
    name = "".join(ch if ch.isalnum() else "_" for ch in tag) + "_" + h.hexdigest()[:12] + ".pkl"
    return os.path.join(C.MODELS, "fits", name)


def load(cat):
    tag, tr, te, fl = next(C.round2_cases(cat, 0, 1))
    path = model_path(tag, tr)
    if not os.path.exists(path):
        raise SystemExit("no fitted model for %r at %s; this script never refits" % (tag, path))
    m = GEN.load(path)
    if m.n_fit != len(tr):
        raise SystemExit("%s: n_fit %d != %d training orbits" % (path, m.n_fit, len(tr)))
    S = m.sample(len(te), np.random.default_rng(V.seed(tag, "S")))        # the sample round 2 judged
    rec = next(e for e in E.load_json("round2_%s_0-20.json" % cat) if e["tag"] == tag)
    chi = V.chi2(te, fl, S)["ratio"]
    if abs(chi - rec["chi2"]) > 1e-9:
        raise SystemExit("%s: chi2 %.6f does not reproduce the record (%.6f)" % (tag, chi, rec["chi2"]))
    print("%s: %s, n_fit %d, widths %s; sample seed validation.seed(%r, 'S') = %d; chi2 %.6f = record"
          % (tag, os.path.basename(path), m.n_fit, m.widths, tag, V.seed(tag, "S"), chi), flush=True)
    return dict(tag=tag, train=tr, test=te, gen=S, rec=rec)


def fig_marginals(data):
    fig, axes = plt.subplots(len(CATS), len(COLS), figsize=(E.WIDE, 66 * E.MM),
                             gridspec_kw=dict(hspace=0.75, wspace=0.32))
    for r, (cat, title) in enumerate(CATS):
        D, rec = data[cat], data[cat]["rec"]
        for j, (c, lab, rng, ticks) in enumerate(COLS):
            ax = axes[r, j]
            x_te, x_s = D["test"][c].to_numpy(float), D["gen"][c].to_numpy(float)
            rng = rng or tuple(np.percentile(x_te, [0.5, 99.5]))
            bins = np.linspace(*rng, 41)
            ax.hist(x_te, bins, color=OBS, alpha=0.55, lw=0, density=True, label="comparison subsample")
            ax.hist(x_s, bins, histtype="step", color=GEN_C, lw=1.1, density=True, label="generator")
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
    fig.text(0.5, -0.04, "numbers: K-S distance to the comparison subsample / its null mean (red: above the null p95)",
             ha="center", va="top", fontsize=6.5, color=MUTED)
    E.save(fig, "fig_marginals")


def fig_2d(data):
    qb, ib = np.linspace(0, 1.02, 35), np.linspace(0, 180, 37)
    fig = plt.figure(figsize=(E.WIDE, 108 * E.MM))
    gs = fig.add_gridspec(len(CATS), 6, width_ratios=[1, 1, 0.05, 0.32, 1, 0.05], hspace=0.22, wspace=0.08)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in (0, 1, 4)] for r in range(len(CATS))])
    cax = [(fig.add_subplot(gs[r, 2]), fig.add_subplot(gs[r, 5])) for r in range(len(CATS))]
    for r, (cat, title) in enumerate(CATS):
        D = data[cat]
        Ho, _, _ = np.histogram2d(D["test"]["q"], D["test"]["i"], [qb, ib])
        Hs, _, _ = np.histogram2d(D["gen"]["q"], D["gen"]["i"], [qb, ib])
        Hs *= Ho.sum() / Hs.sum()
        top = np.percentile(Ho[Ho > 0], 99)
        for j, (H, lab) in enumerate([(Ho, "comparison subsample"), (Hs, "generator")]):
            im = axes[r, j].pcolormesh(qb, ib, H.T, cmap="Blues", vmin=0, vmax=top, rasterized=True)
            axes[r, j].set_title(lab, fontsize=8)
        z = np.where(Ho + Hs > 0, (Hs - Ho) / np.sqrt(np.maximum(Ho + Hs, 1)), 0)
        imz = axes[r, 2].pcolormesh(qb, ib, z.T, cmap="RdBu_r", vmin=-4, vmax=4, rasterized=True)
        axes[r, 2].set_title("(generator $-$ comparison) / $\\sigma$", fontsize=8)
        rms = np.sqrt(np.mean(z[Ho + Hs > 0] ** 2))
        axes[r, 2].text(0.97, 0.03, "rms %.2f" % rms, transform=axes[r, 2].transAxes, ha="right", va="bottom",
                        fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
        lowq = (qb[:-1, None] < 0.12) & (ib[None, :-1] < 60)        # the low-q, low-i corner
        no, ns = Ho[lowq].sum(), Hs[lowq].sum()
        print("%s: rms %.3f over %d bins; q < 0.12 au, i < 60 deg: generator/held-out - 1 = %+.1f %% (%.1f sigma)"
              % (title, rms, (Ho + Hs > 0).sum(), 100 * (ns / no - 1), (ns - no) / np.sqrt(ns + no)))
        axes[r, 0].set_ylabel(title + "\n" + r"$i$ ($^\circ$)")
        fig.colorbar(im, cax=cax[r][0], label="orbits per bin")
        fig.colorbar(imz, cax=cax[r][1], ticks=[-4, -2, 0, 2, 4])
        for ax in axes[r, 1:]:
            ax.tick_params(labelleft=False)
        if r < len(CATS) - 1:
            for ax in axes[r]:
                ax.tick_params(labelbottom=False)
    for j, ax in enumerate(axes[-1]):
        ax.set_xlabel("$q$ (au)")
        ax.set_xticks([0, 0.5, 1])
        # the middle panel touches the left one: no "0" next to its neighbour's "1"
        ax.set_xticklabels(["" if j == 1 else "0", "0.5", "1"])
    E.save(fig, "fig_2d")


if __name__ == "__main__":
    E.setup(8)
    data = {cat: load(cat) for cat, _ in CATS}
    for cat, title in CATS:
        rec = data[cat]["rec"]
        print("%s K-S / null mean: %s" % (title, "  ".join("%s %.2f%s" % (c, v["ratio"], "" if v["passed"] else " (>p95)")
                                                       for c, v in rec["marginals"].items())))
    fig_marginals(data)
    fig_2d(data)
