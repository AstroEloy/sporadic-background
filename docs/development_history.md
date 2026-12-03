# Development history

The generator reached its present form through the stages below, in the order in which they were run. The list includes the rounds whose criteria were not met, the stopping rules that were set aside, the changes of criteria, and the decisions that were taken with development data in view. Dates are 2026, from the time stamps of the criteria and result files.

**Notation.** R1–R8 are the validation rounds in the order run; R7 and R8 are the development rounds 1 and 2 of the paper.
- *10×2:* ten random splits into halves, each used in both directions (20 evaluations, dependent in pairs), with input subsamples of 29 015 orbits unless stated. *Independent:* one direction per split.
- *dup.:* GMN catalogue still containing duplicate trajectories. *blind:* built and opened only after the generator and the criteria had been frozen.
- *R:* nearest-neighbour ratio, the median distance from the synthetic orbits to the nearest input orbit over that from an independent observed sample.
- *D\* bias:* synthetic over observed threshold, minus one, per inclination partition (i < 30°, 30–90°, > 90°), at N = 4000 and at the size of the partition.
- *C1a:* each of the seven 1D distributions (q, e, i, Ω, ω, v_g, 1/a) below the 95th percentile of the null Kolmogorov–Smirnov distance between two observed halves, in ≥ 80 % of the evaluations. *C1a′* [c]: as C1a, but a marginal fails only if the synthetic sample is also further from the comparison half than the input half is.
- *C1b:* χ² (ω–q) ≤ 1.3 and worst of ten 2D pairs ≤ 1.5, relative to the values of two independent observed subsamples, in ≥ 80 %. *C2:* mean R ≥ 0.90. *C3:* all nodes within 0.05 au. *C4:* mean D\* bias within ±10 % in every partition.
- *P1–P3* [g]: the criteria of the confirmation (`protocol/PROTOCOL.md`).

### v1 (Aug 18–29)

- **Generator:** v1, PERT, perturbed copies of catalogue orbits [a]
- **Data:** CAMS halves; GMN 2025 (dup.)
- **Criteria fixed in advance:** None written; Jopek (2021) set of tests against the values of a single pair of observed subsamples
- **Outcome:** Battery passed on both catalogues
- **Change made afterwards:** Nearest-neighbour ratio measured

### Check (Oct 19)

- **Generator:** v1
- **Data:** CAMS halves
- **Criteria fixed in advance:** None
- **Outcome:** R=0.27; 68% of synthetic orbits closer to the input half than the 5th percentile of an independent sample
- **Change made afterwards:** Search for a generator that does not copy its seeds

### Pilot (Oct 19)

- **Generator:** GMM, KDE and normalising flows in heliocentric velocity; adaptive KDE in element coordinates
- **Data:** CAMS halves; GMN 2025 (dup.), 29 015 to 291 871 input orbits
- **Criteria fixed in advance:** Five conditions [b]: marginals and 2D ≲1.5× the values of a single pair of observed subsamples, χ²≤1.3; R≥0.9; all nodes within 0.05 au; D*(4000) within ±5%; threshold of the whole catalogue at twice the input size within ±5%
- **Outcome:** No candidate met all five. Element KDE: R=0.92; D*(4000) −6.5, −2, −5%; twice the input size −12%
- **Change made afterwards:** Marginals referred to a null of 400 random splits; C4 widened to ±10%; size test dropped; repeated splits; element KDE retained

### R1 (Oct 20)

- **Generator:** Element KDE, unchanged
- **Data:** CAMS 10×2; GMN 2025 (dup.), 3 splits and one informative fit on 100 000 orbits
- **Criteria fixed in advance:** C1a, C1b, C2, C3, C4; on GMN, C1a and C1b in ≥2 of 3
- **Outcome:** Not met: C1a on both catalogues; C4 on CAMS at i<30° (−9.0 and −11.9%). R=0.92–0.93
- **Change made afterwards:** Density on the sphere of velocity directions × energy, Abramson exponent by likelihood; variant chosen on four CAMS evaluations of R1

### R2 (Oct 20)

- **Generator:** Sphere KDE
- **Data:** As R1, new seeds
- **Criteria fixed in advance:** As R1; declared the last iteration (stopping rule)
- **Outcome:** Not met: C1a (CAMS: e, i, Ω, 1/a passed in 50–70%; GMN: 1/a in 1 of 3). C2–C4 met
- **Change made afterwards:** Stopping rule not applied; raking of the seven 1D marginals added, so C1a holds largely by construction

### R3 (Oct 20)

- **Generator:** Sphere KDE with raking
- **Data:** CAMS 10×2; GMN 2025 (dup.), 3 splits
- **Criteria fixed in advance:** As R1; stopping rule
- **Outcome:** CAMS: all met. GMN: C1a not met (Ω passed in 1 of 3)
- **Change made afterwards:** GMN rule of three evaluations judged too coarse; GMN repeated with 20, generator unchanged; stopping rule not applied

### R4 (Oct 20)

- **Generator:** Unchanged
- **Data:** GMN 2025 (dup.) 10×2
- **Criteria fixed in advance:** As for CAMS
- **Outcome:** All met; R=0.929; C4 +4 to +7%. Narrow angular kernel chosen in 3 of 23 GMN fits (R=0.84–0.87)
- **Change made afterwards:** Robustness study

### R5 (Oct 21)

- **Generator:** Widths by five-fold cross-validation on a finer grid
- **Data:** CAMS 10×2; GMN 2025 (dup.) 10×2; sensitivity, 2+2 cases; input sizes 29 015 to 583 742, widths rescaled as N^(−1/7)
- **Criteria fixed in advance:** As R4. Sensitivity: ≤3 points in D* and ≤0.02 in R. Size: R≥0.90, χ²≤1.3, 2D ≤1.5, D* within ±10%, ≤1 marginal failing
- **Outcome:** C2 not met on GMN (R=0.896); 291 871 input orbits: D* +10.1%. A date jitter of 0.5° or 2° instead of 1° changed the D* bias by up to 2.5–4.5 points
- **Change made afterwards:** One-standard-error rule; full-size cross-validation above 60 000 orbits, without rescaling

### R6 (Oct 21)

- **Generator:** One-standard-error rule; full-size cross-validation
- **Data:** CAMS 10×2; GMN 2025 (dup.) 10×2; 100 000 and 291 871 input orbits
- **Criteria fixed in advance:** As R5; method to be frozen after this round
- **Outcome:** CAMS: all met. C4 not met on GMN (+7.4 to +13.1%); size tests +10 to +13%
- **Change made afterwards:** R5 version frozen as v2, its C2 failure declared; the freeze was set aside the same day (v3)

### v3 dev. (Oct 21)

- **Generator:** v2 plus candidate changes: lower limit on R; date jitter of 0.25–2° or fitted; pilot on all orbits; full-size cross-validation
- **Data:** Split 0 of R5 (CAMS; GMN 2025, dup.), comparison halves used; GMN 2025 with 100 000 and 291 871 input orbits
- **Criteria fixed in advance:** None
- **Outcome:** Widening in grid steps too coarse (GMN D*(4000) +15%); fitted date width at its grid edge; 0.5° jitter lowered D* by 1–3 points; τ=0.90 at 100 000 orbits gave external R=0.904
- **Change made afterwards:** v3: h_d widened in 5% steps until internal R≥τ (τ=0.90; 0.92 above 60 000 orbits); jitter 0.5°

### R7 (Oct 21–22)

- **Generator:** v3, frozen
- **Data:** CAMS 10×2; GMN 2025 (dup.) 10×2; GMN 2024 (dup., blind) 10×2; size tests on GMN 2025; twice the input size on CAMS and GMN 2025
- **Criteria fixed in advance:** C1a–C4; size tests as R5; twice the size: D* within ±10%; no further development on these data
- **Outcome:** All met except C1a on CAMS (e, 1/a in 75%). GMN 2024: R=0.924, C4 −0.2 to +6.1%; size tests within +8%; twice the size −6.5 to +6.7%
- **Change made afterwards:** C1a′ [c] defined for R8, not applied to R7

### R8 (Oct 22)

- **Generator:** v3, unchanged
- **Data:** CAMS, 20 independent splits; GMN 2023 (dup., blind), 20 independent splits
- **Criteria fixed in advance:** C1a′, C1b, C2, C3, C4
- **Outcome:** All met on both, also under C1a. GMN 2023: R=0.918, C4 +0.8 to +3.4%
- **Change made afterwards:** none

### Appl. (Oct 22–23)

- **Generator:** v3
- **Data:** R8 splits; whole catalogues (dup.), so GMN 2023 and 2024 no longer blind
- **Criteria fixed in advance:** None (descriptive)
- **Outcome:** Cross-fitted D* within ±7% under five dissimilarity functions; whole GMN catalogues at N≥20 000, 30–90°: +10 to +16%
- **Change made afterwards:** Grid for large catalogues extended (v3.1)

### v3.1 (Oct 23–24)

- **Generator:** v3, extended grid above 60 000 orbits
- **Data:** GMN 2024, 2025, whole (dup.)
- **Criteria fixed in advance:** None
- **Outcome:** Optimum inside the grid and unchanged; models identical
- **Change made afterwards:** Minor-shower hypothesis tested

### Mask (Oct 24)

- **Generator:** v3.1 models
- **Data:** GMN 2024, 2025, whole (dup.); Jenniskens (2023) shower list as mask, with shifted control masks
- **Criteria fixed in advance:** Verdict rules for the minor-shower hypothesis
- **Outcome:** Not supported. Exploratory: duplicate trajectories (4.97, 1.45, 0.88% of GMN 2025, 2024, 2023) account for most of the 30–90° excess
- **Change made afterwards:** GMN deduplicated; every GMN part repeated

### Dedup. (Oct 25–29)

- **Generator:** v3, unchanged
- **Data:** GMN 2023–2025 deduplicated [d]; splits of R7 and R8
- **Criteria fixed in advance:** Rules of R7 and R8, part by part
- **Outcome:** All met; C4 within ±5% on GMN 2024 and 2025
- **Change made afterwards:** none

### Audit (Nov 21)

- **Generator:** v3
- **Data:** none
- **Criteria fixed in advance:** none
- **Outcome:** Error in the node term of D_SH and D_H; duplicate criterion other than the one behind the reported rates; text corrections
- **Change made afterwards:** v3.2; pre-registered confirmation

### v3.2 (Nov 21–30)

- **Generator:** v3.2: code corrections [e]; τ, grids, bins, jitter and pool unchanged
- **Data:** CAMS; GMN 2023, 2024 (multi-year summary), GMN 2025 (annual summary of Nov 21); deduplicated [e]
- **Criteria fixed in advance:** Rules of R7 and R8; results treated as development
- **Outcome:** Same verdicts as v3. Single evaluations not met: 100 000 input orbits (i>90°: +10.4, +11.5%); CAMS at twice the size, disjoint reference (30–90°: −10.9%)
- **Change made afterwards:** None; reported as obtained [f]

### Conf. (Nov 21–26)

- **Generator:** v3.2, frozen (SHA256 recorded)
- **Data:** GMN 2021, 2022 (primary), 2020 (secondary), not used before for fitting or testing; deduplicated
- **Criteria fixed in advance:** P1–P3 [g]; valid only if the PERT control fails P2
- **Outcome:** Confirmed in all three years: D* bias −3.3 to +6.1%; R=0.914–0.918; PERT control R=0.11–0.14
- **Change made afterwards:** None after the data were opened

## Notes

- [a] Each synthetic orbit is a catalogue orbit, drawn without replacement, with radiant, speed and date perturbed by a fraction of the mean measurement uncertainty and the speed re-solved to restore the seed's eccentricity. Not published; it is the PERT generator of the comparisons.
- [b] Stated in the project log while the tests of the pilot were running, before its results; no dated criteria file exists for the pilot.
- [d] Duplicate trajectories: begin times within 2 s, radiants within 3°, v_g within 10 %; the solution with most stations kept.
- [e] Node difference wrapped to (−180°, 180°] in D_SH and D_H; duplicate trajectories also require begin points within 10 km and are removed before the cuts, with any group containing a shower member; validation pilot with self-kernel weight 1/N; calibration pool ≥ 200 000; internal R over ten repetitions instead of three; warning at the widening limit.
- [f] New analyses requested by the audit (power, frontiers, solar-longitude nulls, night splits, injection and recovery, shower mask, measurement errors, transfer between years) ran in parallel. A second audit (30 November) reproduced the confirmation; no result of the confirmation changed.

The audits mentioned here were systematic reviews of the code and of the results made with AI-assisted tools, as the paper declares.
