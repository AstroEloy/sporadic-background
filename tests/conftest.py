"""Paths for the tests that need local data or the original research code.

    SPORADIC_ORIG_CODE   directory with the original pipeline (piloto/, work/,
                         gmn/), to check equivalence number by number
    SPORADIC_CAMS_RAW    CAMS-v2-2013.csv (from Vida et al.'s GenMeteorSporadics)
    SPORADIC_CAMS        the cleaned CAMS sample in the paper's order
    SPORADIC_GMN2023     the GMN 2023 sporadic csv before duplicate removal
    SPORADIC_REF_SAMPLE  npz with the reference sample of CAMS split k = 0

Tests whose inputs are not set are skipped.
"""
import os
import sys

import pytest


def path(var):
    p = os.environ.get(var)
    if not p or not os.path.exists(p):
        pytest.skip("%s not set" % var)
    return p


@pytest.fixture(scope="session")
def orig():
    """Import helper for the original modules."""
    root = path("SPORADIC_ORIG_CODE")
    for sub in ("piloto", "work", "gmn"):
        p = os.path.join(root, sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    import importlib
    return importlib.import_module
