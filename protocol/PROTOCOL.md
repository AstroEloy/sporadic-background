# Preregistered confirmation of generator v3.2 on GMN 2019–2022

English translation of `CRITERIOS_CONFIRMACION.md`. The Spanish file is the one whose checksum was recorded; if the two differ, the Spanish text holds. Terms follow the paper where they changed later: *memorisation* is the nearest-neighbour ratio R, *close fraction* is f₅, *bands* are inclination partitions, *training/test/floor* are the input/comparison/reference subsamples, and *twins* are duplicate trajectories.

This protocol was written on 2026-11-21, **before any result of v3.2 had been seen** in any catalogue and before GMN 2019–2022 was opened.

**Checksums.** The SHA256 of the code (`src/sporadic_bg/*.py`, `scripts/confirm.py`, `scripts/common.py`) and of this file are in the manifest (`checksum_log.txt`). The data file is `GMN_traj_summary_all.txt` (generated 2025-04-23); its SHA256 is computed and stored when the catalogues are built.

**Previous use of the data.** The years 2019–2022 of that file have only been used to count duplicate trajectories, for the table of WMPL issue #168. Nothing has ever been fitted to them or evaluated on them.

## Data

- **Catalogues.** They are built with `scripts/confirm.py build`, which uses `clean_gmn` of v3.2:
  - cuts: IAU = −1, Qc ≥ 15°, e < 1, at least 2 stations, σ_vg > 0;
  - duplicates: four conditions, over all trajectories;
  - groups containing a shower trajectory are left out.

  Neither the cuts nor the cleaning change after the catalogues are built.
- **Design according to the size N of the catalogue**, fixed in advance:
  - **N ≥ 116 060 (= 4 × 29 015): GMN design.** 20 independent splits, in one direction. Each divides the catalogue into two random halves. From the training half come 29 015 orbits for the fit and another 29 015, disjoint, as the floor; from the other half, 29 015 as the test.
  - **N < 116 060: CAMS design.** 20 splits into halves (training / test), with the training half as the floor.
- **Years:**
  - **primary:** 2021 and 2022;
  - **secondary:** 2020;
  - **2019:** descriptive only (size and duplicates); it is not evaluated.
- **Seeds:** text keys "confirm9 g<year>" (`validation.seed`). Each split is run once; if a process crashes, it is launched again with the same keys and without changes.

## Evaluation (the same tests as the paper, `validation.evaluate`)

For each split:
- K-S distances of the 7 marginals against the null: 200 pairs in the GMN design, 400 splits into halves in the CAMS design;
- χ² in ω–q and the 2D K-S of the 10 pairs, against the floor;
- memorisation (R): the median and the close fraction (f₅);
- nodes;
- D*(4000) and D*(N of the band) in the three inclination bands, with D_SH.

**Controls:**
- **Positive** (GMN design only): the 29 015 real orbits of the floor, evaluated as if they were synthetic. They give what a perfect generator would obtain.
- **Negative:** the seed-based generator (`baselines.SeedBased`; PERT in the paper) on splits 0–4 of each primary year.

## Primary criteria, for each primary year

| | criterion |
|---|---|
| P1 thresholds | In each of the 6 cells (3 bands × {N = 4000, N = band}), the mean over the 20 evaluations of the bias of D* (synthetic/observed − 1) is within ±7 %, and its 95 % CI (mean ± 1.96·sd/√20) is within ±10 % |
| P2 memorisation | mean ≥ 0.90; mean close fraction ≤ 8.5 %; no evaluation below 0.85 |
| P3 joint | χ² ≤ 1.3 and worst 2D pair ≤ 1.5 in at least 80 % of the evaluations |

**Result for each year:**
- "confirmed" if P1, P2 and P3 are met;
- otherwise "not confirmed in <year>", with the criterion that fails and its numbers. It is reported like that in the abstract and in the text.

## Secondary criteria (they do not decide the confirmation)

- **Construction** (calibration and geometry): each marginal passes rule C1a′ in at least 80 % of the evaluations, and 100 % of the orbits have a node within 0.05 au. A failure here points to an error in the code.
- **Scale** (2022, split 0): fit to the whole training half, with the settings of large catalogues if it has more than 60 000 orbits. Memorisation ≥ 0.90 and D* within ±10 % in each band are required.
- **Double** (2022, split 0): fit to 29 015 orbits, with a reference of 58 030 from the other half (disjoint). D* within ±10 % in each band.
- **2020:** P1–P3 are reported as a secondary result.
- **Descriptive:**
  - whole-catalogue models of 2021 and 2022 with their law D*(N);
  - thresholds under the 5 functions on splits 0–4 of 2022.

## Validity of the protocol

If the negative control does **not** fail P2 in a primary year (mean memorisation < 0.5), the tests do not discriminate and the protocol is declared invalid in that year.

## After the data are opened

- The code, the criteria, the cleaning and the list of years do not change, and no seeds or splits are added.
- Later diagnostics are allowed, but they are labelled as exploratory.
- **If an error in the code appears** (a crash or a wrongly programmed computation), it is corrected, the whole confirmation is repeated, and both versions are published, with the error recorded in the log of changes.
- Every deviation from this protocol is recorded and published.

## Expectation declared in advance

With the cleaned results of v3 (GMN 2023–2025), the audit estimated by bootstrap that the probability of passing P1–P3 in each year is about 0.98–1. A failure would thus be informative.
