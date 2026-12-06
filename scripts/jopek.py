"""Method ME4 of Jopek (2021, A&A 645, A82, Appendix A.1), behind the same
fit / sample interface as the generators of src/sporadic_bg/baselines.py, and
run on the 20 independent splits of round 2 exactly as scripts/compare.py runs
the others (added after the confirmation, in the revision of the paper; the
files of the confirmation are unchanged).

    python scripts/jopek.py cams|gmn2023 K0 K1     -> results/compare_<cat>_jopek-me4_<K0>-<K1>.json
    python scripts/jopek.py summary

ME1: for the input sample, histograms of e, omega, node, i, the ecliptic
longitude of the Earth lambda_E and the geocentric ecliptic latitude of the
radiant beta_G (number of bins by the Rice rule, ceil(2 n^(1/3)), as in that
paper). beta_G, lambda_E, e, omega, node and i are drawn separately by
inversion of the cumulative distribution of their histograms (uniform within
the bin). R_E = 0.016710 sin(lambda_E - 192.211073 deg) + 1 (Eq. A.1), and q
follows from the Earth-crossing condition q = R_E (1 +/- e cos omega)/(1 + e)
(Eq. 4), with the minus sign if beta_G > 0 and the plus sign otherwise. Draws
with q or 1/a outside the limits of Eq. (6) are repeated (with Eq. 4 they are
always inside: q in [R_E (1-e)/(1+e), R_E], 1/a in [(1-e)/R_E, (1+e)/R_E]).
ME4: as ME1, but omega is drawn from two histograms, of the orbits with
beta_G >= 0 and with beta_G < 0, according to the sign of the drawn beta_G.

No code was published with that paper; this is our implementation from its
description, with lambda_E = solar longitude + 180 deg. Applied to the
observed orbits themselves (their own e, omega, lambda_E and sign of beta_G),
the formula for q gives the catalogue q to within 0.1 % (5th-95th percentile)
in CAMS and GMN 2023.
"""
import sys

import numpy as np
import pandas as pd

import compare
from sporadic_bg import baselines as B

GEN = "jopek-me4"


def _rice(n):
    return int(np.ceil(2 * n ** (1 / 3)))


class _Hist:
    """Histogram over the range of the sample; draws by inversion of its
    cumulative distribution, uniform within the bin."""

    def __init__(self, x):
        x = np.asarray(x, float)
        self.counts, self.edges = np.histogram(x, bins=_rice(len(x)), range=(x.min(), x.max()))
        self.p = self.counts / self.counts.sum()

    def draw(self, n, rng):
        b = rng.choice(len(self.p), size=n, p=self.p)
        return self.edges[b] + rng.random(n) * (self.edges[b + 1] - self.edges[b])


class JopekME4:
    h = "ME4 (Jopek 2021)"

    def __init__(self, split_omega=True):
        self.split = split_omega            # False: ME1

    def fit(self, df):
        self.H = {c: _Hist(df[c]) for c in ("e", "node", "i", "beta_g")}
        self.H["lamE"] = _Hist((df.sol.to_numpy(float) + 180.0) % 360.0)
        b = df.beta_g.to_numpy(float)
        w = df.w.to_numpy(float)
        if self.split:
            self.Hw = {True: _Hist(w[b >= 0]), False: _Hist(w[b < 0])}
        else:
            self.Hw = {True: _Hist(w), False: _Hist(w)}
        return self

    def _draw(self, n, rng):
        beta = self.H["beta_g"].draw(n, rng)
        lamE = self.H["lamE"].draw(n, rng)
        e = self.H["e"].draw(n, rng)
        node = self.H["node"].draw(n, rng)
        i = self.H["i"].draw(n, rng)
        north = beta >= 0
        w = np.empty(n)
        for k in (True, False):
            m = north == k
            w[m] = self.Hw[k].draw(int(m.sum()), rng)
        RE = 0.016710 * np.sin(np.radians(lamE - 192.211073)) + 1.0
        sgn = np.where(beta > 0, -1.0, 1.0)
        q = RE * (1 + sgn * e * np.cos(np.radians(w))) / (1 + e)
        inva = (1 - e) / q
        ok = ((q >= RE * (1 - e) / (1 + e) - 1e-12) & (q <= RE + 1e-12)
              & (inva >= (1 - e) / RE - 1e-12) & (inva <= (1 + e) / RE + 1e-12) & (e > 0) & (e < 1) & (q > 0))
        return pd.DataFrame(dict(q=q, e=e, i=i, node=node % 360.0, w=w % 360.0, inva=inva, a=1 / inva))[ok]

    def sample(self, n, rng):
        parts, need = [], n
        while need > 0:
            d = self._draw(need + 16, rng)
            parts.append(d)
            need -= len(d)
        return pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)


GENERATORS = {GEN: JopekME4}

if __name__ == "__main__":
    B.GENERATORS.update(GENERATORS)
    a = sys.argv[1:]
    if a[0] == "summary":
        compare.GENS = (GEN,)
        compare.summary()
    else:
        compare.run(a[0], GEN, int(a[1]), int(a[2]))
