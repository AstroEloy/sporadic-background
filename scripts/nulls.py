"""The classical nulls: catalogue orbits with their solar longitude moved
(Southworth & Hawkins 1963; Moorhead 2016; Shober et al. 2025). The
Sun-centred radiant and the speed are kept and the orbit is recomputed at the
new date, so every orbit still meets the Earth; changing the date rotates the
orbit about the ecliptic pole (its node moves with it).

    sol-shift     each orbit moved by +-U(10, 30) deg (local shuffle)
    sol-shift-big each orbit moved by U(60, 300) deg (Moorhead 2016)
    sol-perm      solar longitudes permuted among the drawn orbits
    sol-uniform   solar longitude uniform in [0, 360)

Draws are catalogue orbits without replacement up to the training size, then
in further blocks.
"""
import numpy as np
import pandas as pd

from sporadic_bg import geometry as G


class SolNull:
    def __init__(self, mode):
        self.mode = mode
        self.h = mode

    def fit(self, df):
        self.pts = df[["lam_sc", "beta_g", "vg", "sol"]].to_numpy(float)
        self.N = len(df)
        return self

    def _block(self, n, rng):
        idx = rng.permutation(self.N)[:n]
        lam, beta, vg, sol = self.pts[idx].T
        if self.mode == "sol-shift":
            sol = sol + rng.choice([-1.0, 1.0], len(idx)) * rng.uniform(10, 30, len(idx))
        elif self.mode == "sol-shift-big":
            sol = sol + rng.uniform(60, 300, len(idx))
        elif self.mode == "sol-perm":
            sol = sol[rng.permutation(len(idx))]
        elif self.mode == "sol-uniform":
            sol = rng.uniform(0, 360, len(idx))
        sol = sol % 360.0
        el = G.geo_to_elements(lam, beta, vg, sol)
        out = pd.DataFrame(dict(lam_sc=lam, beta_g=beta, vg=vg, sol=sol, **{k: el[k] for k in G.ELEMENTS}))
        return out[(out.e < 1) & (out.e > 0) & (out.q > 0) & out.q.notna()]

    def sample(self, n, rng):
        parts, got = [], 0
        while got < n:
            b = self._block(min(n - got + 200, self.N), rng)
            parts.append(b)
            got += len(b)
        return pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)


GENERATORS = {m: (lambda m=m: SolNull(m)) for m in ("sol-shift", "sol-shift-big", "sol-perm", "sol-uniform")}
