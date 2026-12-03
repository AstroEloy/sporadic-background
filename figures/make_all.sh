#!/bin/bash
# All the figures of the paper, from the results in SPORADIC_RESULTS (default
# results/). fig_marginals, fig_nn and fig_schematic also read the fitted models
# (SPORADIC_MODELS) and the catalogues (SPORADIC_DATA). Nothing is refitted.
set -e
cd "$(dirname "$0")"
P=${PYTHON:-python}
for s in fig_dstar fig_frontier fig_confirm fig_noise fig_marginals fig_nn fig_schematic; do
    echo "== $s.py"
    "$P" "$s.py"
done
