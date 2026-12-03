"""Synthetic sporadic meteoroid background: Earth-crossing by construction,
without copying the catalogue.

    from sporadic_bg import SporadicBackground, load_catalogue
    gen = SporadicBackground(procs=4).fit(load_catalogue("cams_sporadics.csv"))
    synthetic = gen.sample(100_000, rng=1)
"""
from .catalogues import clean_cams, clean_gmn, dedup, load_catalogue
from .generator import SporadicBackground, load

__version__ = "3.2.0"
__all__ = ["SporadicBackground", "load", "load_catalogue", "clean_cams", "clean_gmn", "dedup"]
