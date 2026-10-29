"""Data for fig_marginals and fig_2d: split k of the second round, out of sample.

The generator is fitted on the training half and its sample is compared with
the held-out half, with the same random keys as the round (the sample is the
one the round judged). Writes results/marginals_<cat>_k<k>.npz with the
columns of the training half, the held-out half and the synthetic sample,
and the fitted widths (to check against the round record).

    python figures/data_marginals.py cams 0
    python figures/data_marginals.py gmn2023 0
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import common as C                    # noqa: E402
from sporadic_bg import validation as V  # noqa: E402


def main(cat, k):
    tag, tr, te, _ = next(C.round2_cases(cat, k, k + 1))
    m = C.generator().fit(tr)
    S = m.sample(len(te), np.random.default_rng(V.seed(tag, "S")))
    np.savez_compressed(C.out("marginals_%s_k%d.npz" % (cat, k)),
                        cols=np.array(V.COLS), train=tr[V.COLS].to_numpy(float), test=te[V.COLS].to_numpy(float),
                        synthetic=S[V.COLS].to_numpy(float), widths=json.dumps(m.widths, default=float))
    print(tag, "widths", m.widths, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
