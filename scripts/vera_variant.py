"""A variant of VERA with equal-width calibration bins (post hoc; results/jopek_tests/PROTOCOL_variant.md).

VERA matches the one-dimensional distributions of q, e, i, node, w, vg and 1/a on 100 quantile
bins. Quantile bins are wide where the data are sparse: the first bin of q spans q < 0.065 au,
and within it VERA puts about three times too many orbits at q < 0.034 au. The variant matches
the distributions on the union of those quantile bins and 100 bins of equal width over the range
of each variable in the catalogue. The fitted density, the widths and the dates are those of
VERA; only the calibration bins change. The package (src/) is not modified.
"""
import copy

import numpy as np

N_EQUAL_WIDTH = 100


def equal_width_variant(model, n_ew=N_EQUAL_WIDTH):
    """A copy of a fitted SporadicBackground whose raking bins are the union of its quantile bins
    and n_ew bins of equal width over the range of each calibrated variable in the catalogue."""
    v = copy.copy(model)
    r = model.model.variant()                      # copy of the raked generator, same settings
    edges, target = [], []
    for c, eq in zip(r.cols, r.edges):
        x = r._train[c]
        ew = np.linspace(x.min(), x.max(), n_ew + 1)[1:-1]
        e = np.unique(np.concatenate([eq, ew]))
        edges.append(e)
        target.append(np.bincount(np.searchsorted(e, x, side="right"), minlength=len(e) + 1) / len(x))
    r.edges, r.target = edges, target
    v.model, v.diag = r, r.diag
    v.variant = "equal-width calibration bins (%d)" % n_ew
    return v
