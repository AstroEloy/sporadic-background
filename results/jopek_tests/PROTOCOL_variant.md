# A variant of VERA with equal-width calibration bins (post hoc)

Written on 2026-12-04, after the tests of Jopek (2021) showed one failure of VERA (PROTOCOL.md), and before any sample of the variant was drawn.

## Why

- **The failure.** VERA fails one of the 60 tests: the 1D χ² test of q, fitted on CAMSB, with q binned up to 1.068 au (median p = 0.033).
- **Where it comes from.** The excess is at q < 0.034 au:
  - VERA puts 80–108 orbits per sample there (0.28–0.37 %);
  - the observed halves have 30 and 41 (0.10 and 0.14 %).
  - Without the two first bins of q, the median p is 0.62.
- **Cause.** VERA matches the marginals on 100 quantile bins.
  - The first bin of q spans q < 0.065 au, 1 % of the orbits.
  - It fixes their number but not their distribution within the bin, and the kernels spread orbits towards q → 0.
- **Effect on the threshold.** None that matters: without these orbits, D* changes by −0.03 to −0.06 %.

## The variant (fixed now, not tuned)

- **Unchanged from VERA v3.2:** the fitted density, the widths and the dates. The fits of the two halves are reused.
- **Calibration bins.** For each of the seven calibrated variables (q, e, i, Ω, ω, v_g, 1/a), the bins are the union of:
  - the 100 quantile bins of VERA;
  - 100 bins of equal width spanning the range of that variable in the catalogue.

  Quantile bins resolve a distribution where it is dense, and equal-width bins where it is sparse.
- **Everything else is unchanged:** pool, raking tolerance and selection.
- **The number 100 is not varied.**

## Tests and rule

**A. Jopek's design.** As in PROTOCOL.md:
- fitted on CAMSA and on CAMSB, with five samples each (seeds 0–4);
- the same 30 tests per half, under both binnings of q;
- the same rule.

**B. Copying and thresholds in his design,** for the variant and for VERA:
- **R:** the median nearest-neighbour D_SH distance from the synthetic sample to the input half, divided by that from the other observed half to the input half. Required: R ≥ 0.90.
- **D\*:** the 5th percentile of the nearest-neighbour D_SH within the sample (N = 29 014), compared with that of the other observed half. Required: within ±7 %.

**C. The round-2 evaluation of the paper,** run only if A and B pass:
- the 20 splits of CAMS and of GMN 2023;
- the saved fits of VERA, with the variant calibration;
- the criteria of round 2 and the threshold biases, reported beside those of VERA.

## What may be written

- "A variant of VERA … passes all the tests of Jopek (2021)": only if A passes all 60 tests under both binnings and B passes.
- "… and meets the criteria of the paper": only if C also passes them.
- Otherwise we report what fails.
- The variant was defined after the failure was seen and is not confirmed on unseen data. The confirmed method remains VERA v3.2.

## D. The data of the confirmation (post hoc)

Added on 2026-12-05 22:56, after A, B and C had passed, at the request of the author, and before any evaluation of the variant on these data. The results of VERA on these data are known (results/confirm/VEREDICTO.txt). The variant is the one fixed above, unchanged.

- **What is run** (`scripts/variant_confirm.py`):
  - the 60 evaluations of the confirmation (GMN 2020, 2021 and 2022, splits 0–19), with the saved fits of VERA and the variant calibration, through the splits, nulls and evaluation of `confirm.py`, with the same random numbers;
  - the scale and double-size tests of GMN 2022, in the same way;
  - not the positive and negative controls, which do not depend on the generator.
- **Check first.** The saved fits of split 0 of 2020 and of 2022, evaluated without the variant, must reproduce the stored results exactly. Otherwise nothing else is run.
- **Criteria.** Those of the confirmation, applied by `confirm.judge` unchanged:
  - P1, P2 and P3 for 2021 and 2022 (primary) and for 2020 (secondary);
  - C1a′ and the nodes as secondary criteria;
  - the scale and double-size tests as in `confirm.verdict`.
- **What may be written:**
  - If the variant meets P1–P3 in 2021 and 2022: "Applied afterwards to the data of the confirmation, the variant also meets its criteria", with its threshold biases beside those of VERA, and naming any failure in 2020, in the secondary criteria, or in the scale and double-size tests.
  - Otherwise: which criterion it fails, in which year, and by how much.
  - In every case: this is not a confirmation, because these data had been opened, and the method of the paper remains VERA v3.2.
