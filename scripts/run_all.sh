#!/bin/bash
# Everything in the paper (version 3.2), in the order it was run. Long: the
# whole-catalogue GMN fits take hours to a day each, and each round tens of
# fits of ~30 min. Every step writes its own file and skips work already done,
# so the script can be stopped and rerun.
#
#   SPORADIC_DATA=data SPORADIC_RESULTS=results SPORADIC_MODELS=models \
#   CV_PROCS=4 NN_PROCS=4 \
#   CAMS_RAW=CAMS-v2-2013.csv GMN_ALL=GMN_traj_summary_all.txt \
#   GMN2025_FILE=traj_summary_yearly_2025.txt \
#   KDNS_DIR=GenMeteorSporadics JENNISKENS_LIST=Jenniskens-2023-listofshowers1.txt \
#       bash scripts/run_all.sh
#
# CAMS_RAW: CAMS-v2-2013.csv of Vida et al. (2017); GMN_ALL: the GMN multi-year
# trajectory summary (2025-04-23); GMN2025_FILE: the GMN yearly summary of 2025;
# KDNS_DIR: a checkout of GenMeteorSporadics (KDns); JENNISKENS_LIST: the shower
# list used for the shower mask. The confirmation (step 5) opens GMN 2019-2022:
# in the paper it was run once, after the code had been fingerprinted.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=${PYTHON:-python}

# 0. tests and catalogues
$P -m pytest -q tests
for c in cams gmn2023 gmn2024 gmn2025; do $P scripts/build_data.py $c; done

# 1. development rounds: round 2 (20 splits), round 1 (10 splits x 2 directions), scale and size
for c in cams gmn2023; do $P scripts/validate.py round2 $c 0 20; done
for c in cams gmn2025 gmn2024; do $P scripts/validate.py round1 $c 0 10; done
$P scripts/validate.py double cams
$P scripts/validate.py double gmn2025
$P scripts/validate.py scale 100000
$P scripts/validate.py scale half

# 2. other generators and solar-longitude nulls on the round-2 splits (KDns needs KDNS_DIR)
for c in cams gmn2023; do
  for g in seed-based element-kde shober shober-isj sol-shift sol-shift-big sol-perm sol-uniform; do
    $P scripts/compare.py $c $g 0 20
  done
done
[ -n "$KDNS_DIR" ] && $P scripts/compare.py cams kdns 0 20
for c in cams gmn2023; do $P scripts/jopek.py $c 0 20; done      # ME4 of Jopek (2021), added in the revision

# 2b. the tests of Jopek (2021) as he applied them, on his two halves of CAMS (added after the
# confirmation; needs KDNS_DIR; protocol in results/jopek_tests/PROTOCOL.md; not resumable, so
# it is skipped once its summary exists)
if [ -n "$KDNS_DIR" ] && [ ! -f "${SPORADIC_RESULTS:-results}/jopek_tests/summary.txt" ]; then
  J="$P scripts/jopek_tests.py"
  $J split
  $J check2d
  $J stats camsB A
  for h in A B; do
    for g in me4 kdns vera boot; do $J gen $g $h; done
    $J stats me4_${h}_s0 $h
    $J stats kdns_${h}_s0 $h
    for s in 0 1 2 3 4; do
      for o in A B; do $J stats vera_${h}_s$s $o; $J stats boot_${h}_s$s $o; done
    done
  done
  for n in camsA camsB me4_A_s0 me4_B_s0 kdns_A_s0 kdns_B_s0; do $J nn $n; done
  for h in B A; do for s in 0 1 2 3 4; do $J nn vera_${h}_s$s; done; done
  $J nn boot_A_s0
  $J posthoc
  $J summary
fi

# 2c. the variant of VERA with equal-width calibration bins (post hoc; results/jopek_tests/PROTOCOL_variant.md):
# his tests, R and D* in his design, then round 2 on the saved fits of step 1
if [ -n "$KDNS_DIR" ] && [ ! -f "${SPORADIC_RESULTS:-results}/jopek_tests/variant_summary.txt" ]; then
  J="$P scripts/jopek_tests.py"
  for h in A B; do
    $J gen veraew $h
    for s in 0 1 2 3 4; do for o in A B; do $J stats veraew_${h}_s$s $o; done; done
  done
  $J close camsB A
  $J close camsA B
  for k in veraew vera; do for h in A B; do for s in 0 1 2 3 4; do $J close ${k}_${h}_s$s $h; done; done; done
  $J variant
  for c in cams gmn2023; do $P scripts/variant_round2.py run $c 0 20; done
  $P scripts/variant_round2.py summary > "${SPORADIC_RESULTS:-results}/variant_round2_summary.txt"
fi

# 3. thresholds under five functions, Jopek's statistics, seasons, sensitivity
for c in cams gmn2023; do
  $P scripts/extra_tests.py functions $c 0 20
  $P scripts/extra_tests.py sensitivity $c
done

# 4. whole-catalogue models: the law D*(N) = A N^-alpha, small N
for c in cams gmn2023 gmn2024 gmn2025; do $P scripts/application.py fit $c; done
for c in cams gmn2023 gmn2024 gmn2025; do
  $P scripts/application.py law $c
  $P scripts/application.py smalln $c
done

# 5. preregistered confirmation on GMN 2020-2022 (protocol: docs/ or the Zenodo archive)
for y in 2019 2020 2021 2022; do $P scripts/confirm.py build $y; done
$P scripts/confirm.py eval 2021 0 20
$P scripts/confirm.py eval 2022 0 20
$P scripts/confirm.py negative 2021
$P scripts/confirm.py negative 2022
$P scripts/confirm.py eval 2020 0 20
$P scripts/confirm.py scale 2022
$P scripts/confirm.py double 2022
$P scripts/confirm.py verdict
$P scripts/confirm.py functions 2022
$P scripts/confirm.py full 2021
$P scripts/confirm.py full 2022

# 5b. the variant of VERA on the data of the confirmation, with the saved fits of step 5 (post hoc;
# results/jopek_tests/PROTOCOL_variant.md, D)
if [ ! -f "${SPORADIC_RESULTS:-results}/variant_confirm/VERDICT.json" ]; then
  for y in 2021 2022 2020; do $P scripts/variant_confirm.py eval $y 0 20; done
  $P scripts/variant_confirm.py scale 2022
  $P scripts/variant_confirm.py double 2022
  $P scripts/variant_confirm.py verdict > "${SPORADIC_RESULTS:-results}/variant_confirm/VERDICT.txt"
fi

# 5c. synthetic orbits drawn from the same kernel (post hoc), with the saved fits of steps 1 and 5
$P scripts/siblings.py confirm 2022 5
for c in cams gmn2023; do $P scripts/siblings.py round2 $c 0 20; done
$P scripts/siblings.py summary > "${SPORADIC_RESULTS:-results}/siblings/summary.txt"

# 6. additional analyses
for y in 2023 2024 2025; do $P scripts/errors.py twins $y; done
$P scripts/errors.py chance 2019 2020 2021 2022 2023 2024 2025
$P scripts/nightsplit.py run cams night 0 10
$P scripts/nightsplit.py run gmn2023 night 0 10
$P scripts/nightsplit.py run gmn2023 10d 0 5
$P scripts/nightsplit.py floor cams night 0 10
$P scripts/nightsplit.py floor gmn2023 night 0 10
$P scripts/nightsplit.py floor gmn2023 10d 0 5
for c in cams gmn2023; do
  $P scripts/power.py run $c 0 3
  $P scripts/frontier.py run $c 0 3
  $P scripts/injection.py inject $c
  $P scripts/injection.py random $c
  $P scripts/injection.py calibrate $c
  $P scripts/extra_tests.py closeness $c 0 3
done
$P scripts/joint_widths.py run gmn2023 0
$P scripts/power.py null gmn2023 0 10
for c in gmn2023 gmn2024 cams gmn2025; do $P scripts/transfer.py halves $c; done
$P scripts/transfer.py extrapolate
$P scripts/transfer.py extrapolate_heldout
$P scripts/transfer.py years
$P scripts/transfer.py years_c2st
for c in gmn2023 gmn2024; do $P scripts/injection.py showers $c; done
for s in 120 240; do $P scripts/injection.py placebo gmn2023 $s; done
for c in gmn2023 gmn2024 gmn2025; do $P scripts/showermask.py run $c; done
for c in gmn2023 gmn2024; do $P scripts/errors.py cuts $c; done
for c in cams gmn2023 gmn2024 gmn2025; do $P scripts/sources.py run $c; $P scripts/sources.py mask $c; done
$P scripts/sources.py speeds
for c in cams gmn2023 gmn2024 gmn2025; do $P scripts/errors.py tails $c; done
for c in gmn2023 gmn2024 gmn2025; do $P scripts/errors.py dupeffect $c; done

# 7. summaries
for s in validate compare jopek extra_tests application power frontier injection nightsplit transfer showermask errors joint_widths sources; do
  echo "=== $s"; $P scripts/$s.py summary
done > "${SPORADIC_RESULTS:-results}/SUMMARY.txt" 2>&1
$P scripts/confirm.py verdict
