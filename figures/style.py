"""Style and paths shared by the figure scripts.

Sizes follow A&A: 180 mm for a figure across both columns, 88 mm for one column.

Paths (environment variables, as in scripts/):
    SPORADIC_RESULTS  results of the runs  (default: results/ of this repository)
    SPORADIC_MODELS   fitted models        (default: models/)
    SPORADIC_DATA     clean catalogues     (default: data/)
fig_dstar, fig_frontier, fig_confirm and fig_noise need only the results;
fig_marginals, fig_nn and fig_schematic also need the fitted models and the
catalogues, which are not distributed (scripts/run_all.sh rebuilds them).
"""
import json
import os
import sys

import matplotlib as mpl

mpl.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.environ.get("SPORADIC_RESULTS", os.path.join(REPO, "results"))
MODELS = os.environ.get("SPORADIC_MODELS", os.path.join(REPO, "models"))
DATA = os.environ.get("SPORADIC_DATA", os.path.join(REPO, "data"))

MM = 1 / 25.4
WIDE, COLUMN = 180 * MM, 88 * MM

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#d9d8d2"
BLUE, ORANGE, GREEN, AMBER = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
PURPLE, PINK, DKGREEN, OBS = "#6250d6", "#e87ba4", "#008300", "#9a998f"

# catalogue: (key, label, colour, marker)
CATS = [("cams", "CAMS", BLUE, "o"),
        ("gmn2025", "GMN 2025", ORANGE, "s"),
        ("gmn2024", "GMN 2024", GREEN, "^"),
        ("gmn2023", "GMN 2023", AMBER, "D")]
BANDS = [("i<30", r"$i < 30^\circ$"),
         ("30<i<90", r"$30^\circ \leq i \leq 90^\circ$"),
         ("i>90", r"$i > 90^\circ$")]
FUNCS = [("D_SH", r"$D_\mathrm{SH}$"), ("D_H", r"$D_\mathrm{H}$"), ("rho_1", r"$\rho_1$"),
         ("rho_2", r"$\rho_2$"), ("D_N", r"$D_\mathrm{N}$")]


def setup(size=8.5):
    mpl.rcParams.update({
        "font.family": "serif", "font.size": size, "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif",
    })


def result(*parts):
    return os.path.join(RESULTS, *parts)


def load_json(*parts):
    with open(result(*parts)) as fh:
        return json.load(fh)


def save(fig, name, pad=0.1):
    fig.savefig(os.path.join(HERE, name + ".pdf"), bbox_inches="tight", pad_inches=pad)
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=200, bbox_inches="tight", pad_inches=pad)


def use_repo():
    """Make the package and its scripts importable, with these paths, before
    `import common` (which reads the environment at import time)."""
    os.environ.setdefault("SPORADIC_RESULTS", RESULTS)
    os.environ.setdefault("SPORADIC_MODELS", MODELS)
    os.environ.setdefault("SPORADIC_DATA", DATA)
    for p in (os.path.join(REPO, "scripts"), os.path.join(REPO, "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
