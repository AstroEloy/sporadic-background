# The tests of Jopek (2021) applied as he applied them

Written on 2026-12-04, before any VERA sample was compared with these tests.

## Question

Does VERA pass the tests with which Jopek (2021, A&A 645, A82, Sects. 4.2.2–4.3.2)
rejected the generators he examined, when they are applied as he applied them?

## Design (his)

- **Data.** The 58 029 sporadic orbits of CAMS-v2-2013.csv selected by the loader of Vida et al. (2017). This is `clean_cams(..., canonical_order=False)`, the same count as his.
- **Split.** Sorted by solar longitude (stable sort from the loader's order). Orbits with even ordinal numbers (1-based) form CAMSA (29 014) and those with odd numbers form CAMSB (29 015, of which the first 29 014 are used).
- **Generators.** Each is fitted on CAMSA and draws samples of 29 014 orbits, which are compared with CAMSA.
- **Reference.** CAMSB against CAMSA.

## Tests (his), with the routines of Numerical Recipes

1. **1D χ² test** (`chstwo`, one constraint) of q, e, i, ω and Ω.
   - Bins: 62, over e ∈ [0,1), q ∈ [0,1.068) au, i ∈ [0,180)°, ω and Ω ∈ [0,360)°.
2. **1D K-S test** (`kstwo`, including its handling of ties) of the same five elements.
3. **2D χ² histogram distance** (his Eq. 1). Ten pairs of elements, 62 × 62 bins over the same ranges.
4. **2D K-S test** (`ks2d2s`, Fasano & Franceschini 1987) for the ten pairs.
5. **Nearest-neighbour statistics:** NN_N and H_N (his Eqs. 2 and 3) with D_SH, D_H and ρ1, and OS_N (to CAMSA, D_SH), all at full size.

## Decision rule (fixed now)

**Realisations.** VERA is fitted once on CAMSA with the released code (v3.2, τ = 0.90). It draws five samples of 29 014 orbits with seeds 0–4. Seed 0 is the analogue of his single sample.

**A test is passed when:**
- tests 1, 2 and 4: the median p over the five samples is at least 0.05;
- test 3, which has no p in his paper: the median distance is at most 1.3 times that of CAMSB, the limit of our joint criterion.

**Report:**
- the p values of seed 0 and the range over the five samples;
- for test 5, the values beside those of CAMSA and CAMSB (his paper gives no limit for them).

**The sentence "VERA passes all the tests of Jopek (2021)" may be written only if:**
- tests 1–4 are all passed (5 + 5 + 10 + 10 = 30 tests);
- the calibration checks below reproduce his results.

Otherwise we report which tests fail and by how much.

## Calibration checks (run first)

**a.** CAMSB against CAMSA must reproduce his reference column. That column is in his:
- Table 3 (p of the 1D tests);
- Table 4 (2D distances and p);
- Tables 2 and 5 (NN_N, H_N, OS_N, χ² distance in ω–q).

If they differ, the split or the routines differ, and that is reported.

**b.** ME4 (our implementation, `scripts/jopek.py`) and KDns (the code of Vida et al., unmodified) are run in the same way: fitted on CAMSA, one sample of 29 014 orbits, seed 0.
- They are expected to fail as in his Tables 3–4: q in both, and the 2D K-S test in most pairs.
- Agreement validates the harness for these methods. Disagreement is reported.

## Secondary (robustness, not part of the rule)

- **(i)** The same VERA samples compared with CAMSB, which is independent of the fit.
- **(ii)** VERA fitted on CAMSB, with five samples compared with CAMSB and with CAMSA.

## Implementation notes

- The 2D K-S counts of `sporadic_bg.validation._quadrant_fractions` are computed with a sorted-block algorithm. Before use, it must give the same D as `validation.ks2d2s` on real subsamples with ties.
- `kstwo` and `chstwo` are coded from Numerical Recipes in C (2nd ed.), Sects. 14.3 and 14.3.
- The p of `ks2d2s` is that of `validation.ks2d2s`. It is the Kolmogorov survival function, which `probks` approximates.
- Outputs go only to `scratchpad/jrep/out`. Nothing is written to `~/sporadic_v32_run` or to the repository.

## Amendment after calibration check a (2026-12-04, before any VERA sample was drawn)

**Check a.** Our CAMSB against our CAMSA reproduces his reference column:
- 1D K-S p: identical for all five elements.
- 2D K-S p: identical for the ten pairs (38.8 against 38.7 and 60.1 against 60.0 are roundings).
- 2D χ² distances: identical for the six pairs without q. The four pairs with q also match (751, 1193, 1820, 1915) when q is binned over [0, 1.0167] au, the largest q of the data, instead of the [0, 1.068) of his text.
- 1D χ² p: within 3.4 points of his under every binning we tried (ranges, knstrn 0 or 1, 61–63 bins). The remaining detail of his binning is unknown.

**His CAMSA is probably our CAMSB.**
- Our CAMSA gives NN_N = 0.0965 and H_N = 9.076, 9.086, 9.161. These are his CAMSB values.
- Our CAMSB gives 0.0967 and 9.077, 9.087, 9.161. These are his CAMSA values.
- So he counted from zero.

**Consequences:**
- Tests 1 and 3 are computed with both ranges of q.
- The decision rule is applied to both fits: on our CAMSA (the primary of this protocol) and on our CAMSB (his CAMSA, the secondary (ii) above).
- The sentence may be written only if both pass, under both binnings.
- ME4 and KDns are also run on both halves.
