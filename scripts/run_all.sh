#!/bin/bash
# Everything in the paper, in order. Long: the whole-catalogue GMN fits take
# hours each, and each confirmation round tens of fits of ~30 min. Every step
# writes its own file, so the script can be stopped and rerun.
#
#   SPORADIC_DATA=data SPORADIC_RESULTS=results SPORADIC_MODELS=models CV_PROCS=4 NN_PROCS=4 \
#       bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=${PYTHON:-python}

# 1. confirmation, round 1 (10 splits x 2 directions) and round 2 (20 splits)
for c in cams gmn2025 gmn2024; do $P scripts/validate.py round1 $c 0 10; done
for c in cams gmn2023; do $P scripts/validate.py round2 $c 0 20; done
$P scripts/validate.py scale 100000
$P scripts/validate.py scale half
$P scripts/validate.py double cams
$P scripts/validate.py double gmn2025
$P scripts/validate.py summary

# 2. other generators on the round-2 splits (KDns needs KDNS_DIR)
for g in seed-based element-kde shober shober-isj; do
  for c in cams gmn2023; do $P scripts/compare.py $c $g 0 20; done
done
[ -n "$KDNS_DIR" ] && $P scripts/compare.py cams kdns 0 20
$P scripts/compare.py summary

# 3. thresholds under five functions, Jopek's statistics, seasons, sensitivity
for c in cams gmn2023; do
  $P scripts/extra_tests.py functions $c 0 20
  $P scripts/extra_tests.py sensitivity $c
done
$P scripts/extra_tests.py summary

# 4. the threshold law with whole-catalogue models
for c in cams gmn2023 gmn2024 gmn2025; do
  $P scripts/application.py fit $c
  $P scripts/application.py law $c
  $P scripts/application.py smalln $c
done
$P scripts/application.py summary

# 5. figures
$P figures/data_marginals.py cams 0
$P figures/data_marginals.py gmn2023 0
for f in fig_schematic fig_frontier fig_marginals fig_dstar; do $P figures/$f.py; done
