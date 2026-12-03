# Log of changes during the v3.2 runs

English translation of the log kept during the runs (in Spanish), with local paths left out. It records every change with respect to the plan of corrections and to the protocol of the confirmation, with its date and reason. F3 stands for the development rounds and the applications, F4 for the analyses, F5 for the confirmation, and F6 for the manuscript and the repository. Times are UTC−3. *Twins* are duplicate trajectories, *memorisation* is R, *straw men* are the deliberately degraded generators, and *placebo* groups are the control windows of the paper.

## 2026-11-21, start (no result of v3.2 seen yet)
- **GMN 2025:** the catalogue comes from the yearly summary downloaded that day (generated 2026-11-21 20:13 UTC, SHA256 a5982c35…), because the previous file lacks the begin position. It gives 558 034 orbits, against 554 740 in v3.0 (another reprocessing).
- **Tolerance of v_g for twins:** now symmetric, |Δv_g| < 10 % of the mean of the two; v3.0 used 10 % of the first.
- **Two queues instead of one:** lane A (F3, then F5) with 10 processes and lane B (F4) with 6. Steps of B that need results of A wait for their mark. The computations are deterministic, so this does not change any number.
- **Models of each split cached,** keyed by a tag and a digest of the training orbits. The extra tests, the sensitivity study and F4 reuse the fit of round 2, which gives identical numbers.
- **Double size in CAMS:** the fit uses one third and the reference is the other two thirds, disjoint (v3.0 used the whole catalogue as reference).
- **Scope of F4:** power and frontiers on 3 splits per catalogue; split by night on 10 splits (CAMS, GMN 2023) and by blocks of 10 days on 5 (GMN 2023); injection on split k0.
- **Duplicate criterion in the confirmation:** as in development (v3.2). The confirmation also includes a positive control (real orbits of the floor) that was not in the plan of corrections.

## 2026-11-21 23:05, crash, no results seen
- The first fit (CAMS k0) crashed when pickled, because the model kept a local `lambda` (`generator._kde`). It was replaced by `functools.partial(GS.SphereKDE, **kw)`, equivalent and without numerical effect.
- New test: `test_fitted_generator_pickles`. The fits of each split now keep checkpoints, with identical results. New entry in the checksum log.

## 2026-11-21 23:27, crash without a trace
- `f3_r2_cams` ended with code 1 after fitting and saving CAMS k0, without a trace in the log. Run again by hand, the same evaluation ends without errors. The most likely cause is that the cloud folder replaced the log file while it was being written.
- The logs moved to a local folder, and a step that fails is tried once more before the queue stops. Everything is deterministic and cached, so the retry does not change any number.

## 2026-11-21 23:39, execution outside the cloud folder
- `f4_night_cams` also ended with code 1 and without a trace; that runner still wrote its log in the cloud folder. Neither process died for lack of memory or disk.
- All the execution moved to a local folder. After each step, the results are copied back. What had been computed was kept, and no number changes.

## 2026-11-22 06:20, key of D* in three new scripts; blocks of nearest neighbours
- `f4_extrapolate` failed with `KeyError: 'obs'`. `thresholds.dstar_curve` takes the distance function from `key[1]`, and `transfer.py`, `showermask.py` and `errors.py cuts` had something else there. Corrected: the key now has `"D_SH"` in position 1. Only the seeds of the subsampling of those new steps change; no existing result does.
- `thresholds.nn_within`: the number of rows per task adapts so that each block has at most 3·10⁶ pairs, which keeps the memory bounded at large N. The distances do not depend on the blocks (difference 0.0 against the direct computation).

## 2026-11-22 06:45, review before F4; two changes in `injection.py`
- A quick test with small subsamples of every step of F4 not yet run. All of them pass; its numbers are not a measurement and are not used.
- **Showers:** the members of each shower are now cleaned of twin trajectories (one per group, the one with most stations and then the largest Qc), as the sporadics are.
- **Conservative p:** `p_up` is computed with the 95 % upper bound of λ from the R samples, χ²₀.₉₅(2T+2)/(2R), with T the total of counts. Both p and p_up are stored, and p_up is the one reported.
- Neither change touches the preregistered code of the confirmation: `confirm.py` and `common.py` are the same. `src/sporadic_bg/thresholds.py` does change, with the blocks of the 06:20 entry, which alter no result. New entry in the checksum log before GMN 2019–2022 is opened.
- **Review of `confirm.py` against the protocol:** they agree. In the positive control, χ² and 2D are trivially 1, because the real orbits of the control are those of the floor. The protocol sets it so, and no criterion uses those two numbers of the control.

## 2026-11-23 11:30, order of the queues
- The 15 `f5_*` steps, the preregistered confirmation, moved from lane A to lane B, because lane B was going to wait for more than a day and the confirmation does not depend on F3. No computation changes: the code, the seeds and the criteria are the same.

## 2026-11-27 11:51, order of lane B
- Steps that were waiting for others were reordered by when their dependencies are ready. The set of steps and their commands do not change.

## 2026-11-27 16:20, memory: the fit of GMN 2025 with 6 processes
- During the fit of GMN 2024 each process used about 3.8 GB and the system ran out of memory at some point. GMN 2025 was fitted with 6 processes. The number of processes only divides the rows of the computation and does not change any result.

## 2026-11-28, pause
- Both queues were stopped (SIGSTOP) and continued on 2026-11-29 20:47 (SIGCONT), at the point where they were. Only the wall-clock time of the step changes.

## 2026-11-30, audit of v3.2 and corrections
The audit of the code and results found no errors in the core or in the confirmation; the result of F5 was reproduced independently. This entry records what had not been recorded before.

- **Gaps with respect to the plan that had not been declared:**
  - the cross-fitted law uses one split and one direction, and its standard error comes from the scatter of the subsamples; there is no bootstrap with refits;
  - the split by night did not include the null of R;
  - KDns is missing from the frontiers;
  - there is no null for the node. The large shift of solar longitude was added, and `nulls.py` filters e < 1, which removes 3–4 % of the orbits;
  - the tests did not cover several of the corrections, and the comparison with WMPL used 2×10⁴ pairs without ρ₁ or D_N.
- **Errors in scripts and in a diagnostic,** corrected without redoing the computations already made. The original results are kept and the new ones go to other files:
  - `errors.py twins` did not select disjoint stations, although it said so. It now writes `twins_disjoint_<year>.json`;
  - `catalogues.twin_pairs`: the chance rate (list shifted by 1000 s) counted a window of 4 s, twice that of the real test. It now uses the one-sided window. Neither the real detection nor the catalogues change. The corrected numbers are in `chance_twins.json`; the `dedup_*.json` files keep the old ones;
  - `transfer.extrapolate`: the observed curve included the 10 % used in the fit. The new one uses only the other 90 % (`extrapolate_heldout_gmn2025.json`);
  - summaries: `application.py` (α on the common range of N), `transfer.py` (errors scaled by √(χ²/dof), α of the other real samples), `power.py` (C1a′), `frontier.py` (interpolation of the common rule), `errors.py` (synthetic against observed with the same cut, local slope of the tails), and `injection.py` (upper bound of the false positives).
- **New analyses:** the null of R by blocks (`nightsplit.py floor`), the classifier test between years without the node (`transfer.py years_c2st`), and the calibration of the test of GMN showers with placebos (`injection.py placebo`).
- **Code:** new entry in the checksum log. `confirm.py` and `common.py` do not change, and the 32 tests pass (8 are skipped for lack of local data).

## 2026-11-30, F6: manuscript and repository
- **`errors.py dupeffect` (new):** the effect of the duplicates on the observed threshold with the criterion of v3.2.
- **`scripts/run_all.sh`:** now contains every step of v3.2 (development, confirmation and later analyses), in the order in which they were run.
- README and pyproject updated to v3.2; `scikit-learn` is an optional dependency (`analysis`). New files: `CITATION.cff` and `.zenodo.json`. The code of the package (`src/`), `confirm.py` and `common.py` do not change.

## 2026-12-02, repository
- **Frozen files.** Eleven of the 35 files of the 22 November record (34 of code and the protocol) had changed on 30 November, and no copy had been kept. Two were recovered from the git history and nine rebuilt from the record of the editing session; the SHA256 of all 35 agree with the record (`SHA256SUMS`).
- **Text.** The earlier drafts said that GMN 2019–2022 had not been opened before the checksums were recorded. They had been read on 25 October to count duplicate trajectories, as the protocol states, and the text now says so.
- `scripts/paper_numbers.py` (new): numbers of the paper that no other summary printed. `figures/` updated to the figures of the paper. `results/` added, with the local paths of the input files reduced to their names.

## 2026-12-02, after a review of the manuscript
The review asked for a larger calibration of Test I and for details of the method. `src/`, `confirm.py` and `common.py` do not change, and no earlier result is recomputed.

- **Test I (`injection.py calibrate`, new).** The 30 random groups per size were too few for the statement that Test I shows no excess of false positives. With the groups of 2000 random centres, 6 of 16 000 (0 in CAMS, 6 in GMN 2023) have p_up < 0.001 in synthetic samples taken as the catalogue, to which the generator is fitted from scratch (label `refitted`; the null hypothesis holds by construction), and 5 (CAMS) and 76 (GMN 2023) of 8000 in the observed subsamples. Most of those of GMN 2023 belong to showers left in the catalogue. The text gives these rates instead. The label `synthetic` is the count alone: the same groups against the model that generated the sample, also 6 of 16 000 (4 and 2). A first version of the text took these as the calibration of Test I.
- **The two tests compared (`injection.py summary`).** The injected streams and random groups of F4, at equal false-positive rates, with a bootstrap of the difference.
- **Confirmation (`paper_numbers.py years`).** Interval of the threshold bias with the three years as replicates. It was not part of the protocol.
- **Other numbers:** `extra_tests.py closeness` (R and f₅ under the five functions), `joint_widths.py` (the bandwidth rule against the optimum of the constrained problem: in the first split of GMN 2023, the rule is the constrained optimum on the grid of h_s and γ), and `paper_numbers.py sources`, `raking`, `gamma` and `ellipse`.
- **Figure 1:** larger lettering.

## 2026-12-02, after a second review of the manuscript
Nothing is recomputed; `src/`, `confirm.py` and `common.py` do not change. The summaries print more numbers from the stored results.

- **Test I (`injection.py summary`).** The rates of the observed groups, separated by the fraction of their members inside the windows of the listed showers. With less than a quarter, 1 of 7204 (CAMS) and 9 of 7191 (GMN 2023) have p_up < 0.001; with at least a quarter, 4 of 796 and 67 of 809.
- **The two tests compared (`injection.py summary`, `paper_numbers.py lead`).** Points of the ROC curves. Test I detects at least as many streams as Test II when 1 to 9 of the 30 random groups pass, for each size in both catalogues. When none passes, Test II detects more in GMN 2023, because of one random group (18 of 20 members in the window of the sigma Hydrids). The statement of the text is now limited to false-positive rates of 3–30 %.
- **Text.** The statement that Test I keeps its nominal rate is limited to the groups that were tested, which were not selected by a search. The abstract, which exceeded the limit of the class by four words, was shortened.

## 2026-12-03, sources and text
`confirm.py`, `common.py` and the package (except its version string) do not change, and no earlier result is recomputed.

- **`sources.py` (new):** the threshold, its exponent and the bias of the generator within the antihelion, apex and toroidal sources, the terms of D_SH between nearest neighbours, and the same biases with the windows of the listed showers masked. Within single sources, the thresholds of the generator in GMN are 2–14 % high (3 % or less in the antihelion and apex sources once the windows are masked; +13 % remains in the southern toroidal source of 2023).
- **Text:** rewritten for style. The days of November 2026 and the number of frozen files are given only here.
- **Repository:** labels of internal reviews removed from comments and printed lines, package version 3.2.0 (that of the generator, until now 1.1.0), summaries renamed (`RESUMEN_F3`, `F4`, `POSTAUDIT`, `REVISION3` are now `summary_main`, `tests`, `additional`, `significance`), README shortened.
