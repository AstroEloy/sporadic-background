"""The generator fitted on the training half of CAMS split k = 0 of the second
confirmation round reproduces the published widths and sample exactly.

Slow (~30 min with 4 processes). Needs SPORADIC_CAMS and SPORADIC_REF_SAMPLE;
run with  pytest -m slow  or  pytest tests/test_cams_split.py"""

import pytest

# These tests pin the generator of the paper's first version (v3.0, commit e892c8a) to the
# research code bit by bit. v3.2 corrects D_SH, the duplicate criterion, the full-size pilot,
# the raking pool and the number of internal repetitions, so the equality no longer holds;
# check out e892c8a to run them.
pytestmark = pytest.mark.skip(reason="v3.0 equivalence (commit e892c8a); v3.2 changes the numbers")
import numpy as np
import pandas as pd

from conftest import path
from sporadic_bg import validation as V
from sporadic_bg.generator import SporadicBackground


def cams_halves(full, k, key):
    p = np.random.default_rng(V.seed(key + " cams", k)).permutation(len(full))
    H1 = full.iloc[p[:len(full) // 2]].reset_index(drop=True)
    H2 = full.iloc[p[len(full) // 2:]].reset_index(drop=True)
    return H1, H2


def test_cams_split0():
    full = pd.read_csv(path("SPORADIC_CAMS"))
    ref = np.load(path("SPORADIC_REF_SAMPLE"))
    tr, te = cams_halves(full, 0, "confirm8")
    gen = SporadicBackground(procs=4).fit(tr)
    assert gen.widths == {"hd": 0.08, "hs": 0.18, "alpha": 0.25}
    S = gen.sample(len(te), np.random.default_rng(V.seed("cams k0", "S")))
    cols = [str(c) for c in ref["cols"]]
    key = next(k for k in ref.files if k not in ("cols", "train", "test", "widths"))   # the synthetic sample
    diff = np.abs(S[cols].to_numpy(float) - ref[key])
    print("max |difference| from the reference sample:", diff.max())
    assert diff.max() == 0.0
