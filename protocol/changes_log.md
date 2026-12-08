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

## 2026-12-03, second set of control windows, after a third review of the manuscript
Nothing in `src/`, `confirm.py` or `common.py` changes, and no earlier result is recomputed.

- **`injection.py placebo gmn2023 240` (new run, same code):** the control windows of the GMN showers shifted by 240 deg, after those shifted by 120 deg. The result was to be reported whatever it was. 198 windows; Test II finds 32 % of them significant at p_up < 0.001 (31 % at 120 deg). Test I finds 1 of 198 (0 of 193 at 120 deg), a window of 73 orbits with K = 226, mu = 172 and p_up = 8.5e-4; one-sided 95 % upper bounds 2.4 and 1.5 %. The fraction of GMN showers that are significant when calibrated to the control windows is 44 % (55 % at 120 deg), so the paper now gives both. The two sets share 1396 of their 13 080 and 14 027 orbits.
- **Text:** the bias within the sporadic sources is in the abstract; the remark on the interval of P1 is next to the result of the confirmation; the recommendations say that groups returned by a search should be compared with those of the same search in synthetic samples, and that this was not tested; conclusion 7 says that p refers to one group.

## 2026-12-03, shorter body of the manuscript
Text only. Details of the method and of the tests were moved from the body to the appendices and repetitions were removed; no number or criterion changes. The remark on groups and *p* that the previous entry places in conclusion 7 is now in conclusion 6.

## 2026-12-04, revision by the author
Nothing in `src/`, `confirm.py`, `common.py`, `compare.py` or `baselines.py` changes, and no earlier result is recomputed.

- **`jopek.py` (new):** method ME4 of Jopek (2021, Appendix A.1), implemented from its description (no code was published), behind the interface of the other generators and run as `compare.py` runs them, on the 20 splits of round 2 of CAMS and GMN 2023 (`compare_<cat>_jopek-me4_0-20.json`). The splits were run in two halves of ten and merged in split order; split 0 of CAMS, run again with `jopek.py`, gives identical results. R = 1.351 (CAMS) and 1.458 (GMN 2023); the joint criterion is met in no evaluation; q and 1/a fail the marginal test in every evaluation, as q did in Jopek (2021); the threshold biases at the size of the partition are +18.9 to +43.3 % (CAMS) and +37.4 to +54.3 % (GMN 2023). Table 3 and Figure 2 include it. `run_all.sh` gains the line that runs it.
- **`paper_numbers.py law`:** prints the threshold law under every function, so that the values of rho_2 added to Table 4 can be read.
- **Text:** the generator is named VERA (velocity direction, energy, R limit, adaptive kernels); "speed" is now "velocity"; Figure 1 explains the map of directions; the appendices were merged and shortened; the recommendations are a numbered list. No other number or criterion changes.
- **Figures:** `fig_schematic.py` (wording of the steps, colour scale, ecliptic and labels of the sources), `fig_frontier.py` (ME4, labels with years), `fig_nn.py` (label).

## 2026-12-04, second revision by the author
Text and metadata only. No code, result or criterion changes.

- **Title** of the paper: "A synthetic background of observed sporadic meteoroid orbits for estimating the probability of chance orbital similarity", also in `README.md`, `CITATION.cff` and `.zenodo.json`.
- **Abstract and introduction:** the abstract no longer gives the scale of R, the comparison with the law of Lindblad or the reference to Jopek (2021). The introduction says that VERA reproduces the sporadic background as the network observes it, and attributes the normalisation of R to the data-copying test of Meehan et al. (2020).
- **Body:** less dense. The labels of the criteria (P1–P3, C1b, C4) appear only in the appendix, and each section of results opens with its physical question and closes with the answer. Details of the catalogues and sources, of the calibration, of the settings of the tests, of the confirmation and of the false-positive counts were moved to the appendices without changing any number.
- **Comparison with Jopek (2021):** conclusion 3 and Sect. 8.1 now say that his two-dimensional K-S test rejected all the generators he examined, that our joint test uses the same statistics but judges them by their ratio to two independent observed subsamples, with the K-S statistic on 2500 orbits, and that VERA passes it in 90–100 % of the evaluations and is the only generator compared that meets all the criteria. No number changes.

## 2026-12-04, the tests of Jopek (2021) as he applied them
Added after the confirmation. Nothing in `src/`, `confirm.py`, `common.py`, `compare.py`, `baselines.py` or `jopek.py` changes, and no earlier result is recomputed.

- **Protocol** (`results/jopek_tests/PROTOCOL.md`): written before any sample of VERA was compared with these tests. It fixes his design, his tests and the rule:
  - design: the 58 029 CAMS orbits in the order of the loader of Vida et al. (2017), split by the parity of their ordinal number into two halves of 29 014 orbits; each generator is fitted on one half and compared with it;
  - tests: 1D chi^2 and K-S tests of q, e, i, omega and node; chi^2 histogram distance and 2D K-S test of the ten pairs, with 62 bins; NN_N, H_N and OS_N;
  - rule: median p over five samples of at least 0.05, or median chi^2 distance at most 1.3 times that of the observed halves. The sentence "VERA passes all the tests of Jopek (2021)" may be written only if all 30 tests pass.
  - An amendment, written after the calibration check and before any sample of VERA was drawn, adds a second binning of q and applies the rule to both halves, because his CAMSA turned out to be our CAMSB.
- **`jopek_tests.py` (new):** runs the protocol. It was first run from a scratch directory with a copy of the code of Vida et al. (2017). The repository script gives identical statistics (checked on four files). It writes to `results/jopek_tests/` (statistics, `summary.txt`, `posthoc.txt`) and to `models/jopek_tests/` (halves, samples, fits). `run_all.sh` gains the block that runs it.
- **Calibration:** between the two observed halves, the 1D and 2D K-S probabilities are those of his Tables 3 and 4 (within 0.1 points). His chi^2 distances (Table 4) are reproduced exactly when q is binned up to its largest value (1.0167 au) instead of 1.068 au. With that binning, the 1D chi^2 probabilities differ from his by up to 3.4 points. ME4 and KDns fail as in his paper: q gives p < 1e-8, and the 2D K-S test gives p < 0.01 in 9 (ME4) and 10 (KDns) of the 10 pairs.
- **Result:** VERA, fitted on either half, passes all the tests except the 1D chi^2 test of q in one half (his design) with his bins of q: median p = 0.033 (0.122 with the bins that reproduce his distances). Under the rule, the sentence is therefore not written; the paper says which test fails.
- **NN_N and H_N** (D_SH, D_H, rho_1, whole samples): for the observed halves, ME4 and KDns they agree with his Table 5 to within 0.001 and 0.008. Those of VERA differ from those of the input half by less than 2 % (NN_N) and are 0.003-0.016 smaller (H_N); those of ME4 are 15-17 % and 0.15-0.17 larger; those of KDns differ by less than 2 % and 0.03, although KDns fails the other tests.
- **Post hoc** (not in the protocol): a resampling of the training half passes all 30 chi^2 and K-S tests in his design (1D chi^2 p close to 1, chi^2 distances 0.44-0.51 times the reference), so the design cannot reveal copying. Against the other half, the resampling fails 14-15 of the 30 tests and VERA 4-6.
- **Text:** conclusion 3, Sect. 8.1 and the cover letter replace the wording of the previous entry ("tests based on the same statistics", "90-100 %") by the result of the replication. New Appendix B.7. Numerical Recipes in C (Press et al. 1992) added to the references.

## 2026-12-04, the cause of the failed test and a variant of VERA (post hoc)
Nothing in `src/`, `confirm.py`, `common.py`, `compare.py`, `baselines.py` or `jopek.py` changes, and no earlier result is recomputed. The method of the paper remains VERA v3.2.

- **Cause of the one failure of VERA:**
  - VERA puts 0.3 % of its orbits at q < 0.034 au (80-108 per sample), the observed halves 0.1 % (30 and 41).
  - The calibration fixes the number of orbits in its first quantile bin of q (q < 0.065 au), but not their distribution within it.
  - Without the two first bins of q, the median p of the failed test is 0.62.
  - Without these orbits, D* changes by less than 0.1 %.
  - The same excess (two to four times the catalogue) is seen in four splits of CAMS and four of GMN 2023.
- **Variant** (`scripts/vera_variant.py`), defined after this result in `results/jopek_tests/PROTOCOL_variant.md`, before any of its samples was drawn:
  - the calibration bins of each variable are the union of the 100 quantile bins of VERA and 100 bins of equal width over the range of the catalogue;
  - the fitted density, widths and dates are those of VERA; nothing was tuned.
- **Results in the design of Jopek (2021):** `jopek_tests.py gen veraew`, `close` and `variant`.
  - The variant passes all 30 tests in both halves under both binnings of q.
  - R = 0.926-0.929 (VERA 0.927-0.930), and D* is 1.5-2.3 % below that of the other observed half (VERA 1.1-1.6 %).
- **Round 2 with the variant** (`scripts/variant_round2.py`, `results/variant_round2_*`):
  - It uses the saved fits of round 2 and the same random numbers. The saved VERA fit of split 0 of CAMS, evaluated again, reproduces its stored result exactly.
  - The variant meets the criteria C1a' to C4 in CAMS and GMN 2023, as VERA does: joint test 100 %, memorisation 0.930 and 0.923 (VERA 0.930 and 0.924).
  - Its mean threshold biases differ from those of VERA by at most 1.1 points (largest +5.4 %, GMN 2023, i > 90 deg, N = 4000).
  - In CAMS, its out-of-sample test of e fails in 20 % of the evaluations, the limit of C1a', against 5 % for VERA; the mean K-S distance of e to the test half rises from 0.0079 to 0.0085.
  - The tests of the package pass (22 passed, 10 skipped), and `src/` and the frozen files are unchanged.
- **The data of the confirmation, post hoc** (`scripts/variant_confirm.py`, `results/variant_confirm/`):
  - Pre-registered in PROTOCOL_variant.md, D, on 2026-12-05 at 22:56, before any evaluation of the variant on these data.
  - It covers the 60 evaluations of the confirmation and the scale and double-size tests of GMN 2022, with the saved fits of VERA and the variant calibration, judged by `confirm.judge` unchanged.
  - It is not a confirmation, because these data had been opened. `confirm.py` and its results are unchanged.
  - The saved fits of split 0 of 2020 and of 2022, evaluated again without the variant, reproduce their stored results exactly.
  - The variant meets P1, P2 and P3 in 2021, 2022 and 2020:
    - mean threshold biases −3.3 to +6.2 % (VERA −3.3 to +6.1 %), within 0.7 points of those of VERA;
    - R 0.912–0.918 (VERA 0.914–0.918);
    - joint tests passed in 95–100 % (VERA 95–100 %);
    - C1a′ and the nodes met.
  - Double-size test of GMN 2022: passed, −2.0 to +4.6 % (VERA −3.5 to +4.2 %).
  - Scale test of GMN 2022, a single evaluation: failed. The threshold for i > 90° at N = 4000 is +10.6 %, against the ±10 % allowed (VERA +8.5 %); the biases span −1.1 to +10.6 % (VERA −0.1 to +9.4 %).
  - B.7 gives this result, as section D of the protocol allows, and states that the method remains VERA. It also gives, from round 2, the 1–2 % smaller χ² distance of the variant in the ω–q plane.
- **Text:** B.7 gives the cause and the variant. Sect. 8.1, conclusion 3, the limitations and the cover letter mention both. `run_all.sh` gains step 2c, and the README two rows.
- **Abstract** (2026-12-05, at the author's request):
  - The sentence on the biases within single sporadic sources of GMN is replaced by "VERA passes all the tests of Jopek (2021) but one, which a variant with finer calibration bins passes." The removed sentence stays in the conclusions and the body.
  - "produce orbits that cannot meet the Earth" becomes "may not meet the Earth", since some of these orbits meet it by chance; "groups that contain only sporadic orbits" becomes "groups with only sporadic orbits".
  - 300 words by the count of the A&A class.

## 2026-12-06, synthetic orbits drawn from the same kernel (post hoc)
Nothing in `src/`, `confirm.py`, `common.py`, `compare.py`, `baselines.py` or `jopek.py` changes, and no earlier result is recomputed. The method of the paper remains VERA v3.2.

- **Origin:** after the variant above, the author looked for a generator that would reproduce the thresholds better than VERA, with a protocol and a log of candidates kept outside the repository. No candidate did, and the search was closed the same day without changing the method. One of its diagnostics explains part of the higher thresholds of the scale tests, so it is added here and to the paper.
- **`siblings.py` (new):**
  - It draws again the synthetic samples of stored evaluations, with the saved fits and the same random numbers, and keeps the kernel from which each orbit was drawn.
  - The thresholds are computed as in `validation.evaluate`, and also with the nearest neighbours of each synthetic orbit sought only among orbits drawn from other kernels.
  - Every stored ratio that it recomputes is reproduced exactly: the 40 splits of round 2 of CAMS and GMN 2023, and split 0, the scale test and the double-size test of GMN 2022.
  - Results in `results/siblings/`.
- **Results:**
  - With as many generated as input orbits, 63 % of the synthetic orbits share their kernel with at least one other orbit of the sample, as expected for draws with replacement. In the double-size test the share is 86 %.
  - Without the neighbours drawn from the same kernel, the thresholds of round 2 at the size of the partition are on average +4.8 to +11.0 % above the observed ones in CAMS and +12.3 to +13.9 % in GMN 2023. With them, the biases are −4.3 to −0.2 % and +1.1 to +3.5 %, so the difference is 6.6 to 12.6 points.
  - The generator of the scale test of GMN 2022 (91 659 input orbits) has h_d = 0.055 rad, against 0.072 rad for that of split 0 (29 015). 27 % of its synthetic orbits share a kernel.
  - Both generators were compared on the comparison subsample of split 0, with five sets of random numbers each. The six thresholds of the scale generator (three partitions, N = 4000 and the size of the partition) are 0.7 to 3.6 points higher, 2.2 on average. Without the neighbours drawn from the same kernel, they are 1.6 to 3.2 points lower.
  - The search had first compared five sets of the scale generator with the single stored set of split 0, which gave 0.3 to 7 points and 3.5 on average. That comparison is not used.
- **Text:** a paragraph in Appendix C.1, and a sentence in the limitations saying that the generator is best built from the catalogue to which the thresholds are applied. The abstract does not change. `run_all.sh` gains step 5c, and the README one row.

## 2026-12-07, abstract: the failed test of Jopek (2021)
At the author's request, the abstract gives the margin of the one test of Jopek (2021) that VERA fails, and its effect on the threshold. No number, script or result changes.

- "VERA passes all the tests of Jopek (2021) but one, which a variant with finer calibration bins passes." becomes "VERA fails only one of the tests of Jopek (2021), narrowly (p = 0.03) and without effect on the threshold."
  - p is the median over five samples of the χ² test of q in the half where it fails, with the bins of q given in his paper (`results/jopek_tests/summary.txt`). With the bins that reproduce his distances it is 0.12, and in the other half 0.30 and 0.49.
  - The effect on the threshold is that of the entry of 2026-12-04: without the orbits with q < 0.034 au, D* changes by less than 0.1 %.
  - The abstract does not call the failure not significant. The rule for passing, fixed before any sample was drawn, has no correction for the number of tests, and the excess of orbits with q < 0.034 au is real.
- The variant leaves the abstract. It stays in Sect. 8.1, conclusion 3, the limitations, B.7 and the cover letter.
- "within the ±7% allowed" becomes "(±7% allowed)". 300 words by the count of the A&A class.
