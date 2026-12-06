# sporadic-background

VERA, a generator of synthetic sporadic meteoroid orbits, and the code of the paper

> Peña-Asensio, E., *A synthetic background of observed sporadic meteoroid
> orbits for estimating the probability of chance orbital similarity*, A&A,
> submitted.

The generator is fitted to a sporadic catalogue (CAMS, GMN, or any network
that gives geocentric radiants and velocities) and produces as many synthetic
orbits as needed, to calibrate association thresholds or to be used as the
background model of a significance test.

Each orbit is represented by its heliocentric velocity at the Earth, i.e. a
direction on the unit sphere and an energy `s = ln(2a/r - 1)`, so every
synthetic orbit is bound and crosses the Earth's orbit. The density is
estimated with one kernel per catalogue orbit (von Mises-Fisher in direction,
Gaussian in `s`), adapted to the local density. The bandwidths are chosen by
five-fold cross-validation (the values that best predict the orbits left out
of the fit), with a lower limit on the nearest-neighbour ratio R: the median distance from the synthetic to the input orbits must be at least
0.90 times that of independent observed orbits (0.92 above 60 000 orbits). The
one-dimensional distributions of q, e, i, Ω, ω, v_g, and 1/a are finally
calibrated by raking, and no synthetic orbit is a catalogue orbit. The name VERA
stands for the velocity direction and the energy that represent each orbit,
the limit on R, and the adaptive kernels. The method and the tests are
described in the paper.

## Installation

```bash
git clone https://github.com/AstroEloy/sporadic-background.git
cd sporadic-background
pip install -e .            # or: conda env create -f environment.yml
```

Python ≥ 3.10 with numpy, scipy, pandas, and matplotlib. Some of the analysis
scripts also need scikit-learn. The numbers of the paper were obtained with
numpy 2.4.4, scipy 1.17.1, pandas 3.0.2, and scikit-learn 1.9.1.

## Use

From the command line:

```bash
# sporadic catalogues
sporadic clean-cams CAMS-v2-2013.csv -o cams.csv
sporadic clean-gmn traj_summary_yearly_2024.txt --year 2024 -o gmn2024.csv

# fit (CAMS: about 30 min with 4 processes; GMN years: hours to a day)
sporadic fit cams.csv -o cams.pkl --procs 4 --summary cams_fit.json

# synthetic orbits
sporadic sample cams.pkl -n 100000 -o synthetic.csv --seed 1

# threshold D*(N) per inclination partition, observed and synthetic
sporadic threshold cams.csv --model cams.pkl --function D_SH D_N -o law.json
```

The output has the columns `lam_sc, beta_g, vg, sol` (Sun-centred ecliptic
radiant, km/s, and solar longitude) and `q, e, i, w, node, a, inva` (au and
degrees). Two other commands, `sporadic dedup` and `sporadic validate`, remove
the duplicate trajectories of a GMN catalogue and run the tests. Each command
has `--help`, and long fits can be resumed with `--checkpoint DIR`.

From Python:

```python
import numpy as np
from sporadic_bg import SporadicBackground, load_catalogue

cat = load_catalogue("cams.csv")
gen = SporadicBackground(procs=4).fit(cat)
synthetic = gen.sample(100_000, np.random.default_rng(1))
gen.save("cams.pkl")
print(gen.summary())
```

A catalogue needs at least the columns `lam_sc`, `beta_g`, `vg`, `sol`, and,
for the calibration, `q`, `e`, `i`, `node`, `w`, and `inva` (1/a).

## Significance tests

Fit the generator to the catalogue with the candidate group in it, and compare
the number of catalogue orbits around the group with the numbers in synthetic
samples of the same size, using the upper bound of the expected count (p_up).
In synthetic catalogues, 6 of 16 000 random groups have p_up < 0.001. In the
observed ones the fraction is 0.06 % (CAMS) and 0.95 % (GMN 2023), or 0.01 %
and 0.13 % without the groups that have at least a quarter of their members in
the windows of listed showers.

If the group is left out of the model (`sample(..., exclude=...)`), or if it is
tested against a catalogue from which its association window was emptied, as
happens with the GMN showers, the test is not calibrated (46-53 % of the random
groups and 31-32 % of the control windows are significant). Groups returned by a
search should be compared with those that the same search returns in synthetic
samples.

## Data

No catalogue data are included.

* CAMS v2: `CAMS-v2-2013.csv`, distributed with Vida et al. (2017) at
  <https://github.com/dvida/GenMeteorSporadics>. `clean-cams` applies the
  selection of their loader (Qc ≥ 15°, σ_vg < 0.1 v_g, no shower, e < 1), drops
  the repeated orbits (58 029 remain), and keeps the order of the rows to which
  the splits of the paper refer.
* GMN: trajectory summaries from <https://globalmeteornetwork.org/data/> (Vida
  et al. 2021; CC BY 4.0). `clean-gmn` keeps the sporadic meteors with
  Qc ≥ 15°, e < 1, and a finite, positive σ_vg, and removes the duplicate
  trajectories (begin times within 2 s, begin points within 10 km, Sun-centred
  radiants within 3°, v_g within 10 %; see
  [WesternMeteorPyLib#168](https://github.com/wmpg/WesternMeteorPyLib/issues/168)).
  They are linked over all the trajectories before any cut, the groups with a
  shower trajectory are discarded, and of the others the solution with most
  stations is kept, then the one with the largest Qc.

## Contents

| directory | content |
|---|---|
| `src/sporadic_bg/` | the package |
| `scripts/` | the analyses of the paper |
| `figures/` | the figures of the paper (`make_all.sh`) |
| `results/` | result files (JSON) and the summaries printed from them |
| `protocol/` | protocol of the confirmation, frozen files with their checksums, log of changes |
| `docs/development_history.md` | the development rounds, with their criteria and outcome |
| `tests/` | automatic tests (`pytest`) |

The scripts read the cleaned catalogues from `$SPORADIC_DATA` and write to
`$SPORADIC_RESULTS` (by default `results/`, which holds those of the paper) and
`$SPORADIC_MODELS`. `scripts/run_all.sh` runs everything in order; its header
lists the input files. A full run needs hundreds of fits of about 30 min, and
hours to a day for each GMN year. Random numbers are keyed by text, so a rerun
with the same inputs and library versions gives the same numbers.

| script | content |
|---|---|
| `build_data.py` | cleaned catalogues |
| `validate.py` | development rounds, scale and double-size tests |
| `confirm.py` | confirmation on GMN 2020-2022 |
| `compare.py`, `nulls.py` | other generators (KDns needs `KDNS_DIR`) and solar-longitude nulls |
| `jopek.py` | method ME4 of Jopek (2021) on the same splits (added in the revision of the paper) |
| `jopek_tests.py` | the tests of Jopek (2021) as he applied them, on his halves of CAMS (added in the revision; protocol in `results/jopek_tests/`) |
| `vera_variant.py`, `variant_round2.py`, `variant_confirm.py` | a variant of VERA with equal-width calibration bins, defined after those tests; round 2 and the data of the confirmation with it (post hoc) |
| `siblings.py` | synthetic orbits drawn from the same kernel, and how they affect the thresholds (post hoc) |
| `power.py`, `frontier.py` | degraded generators; trade-off between R and the threshold bias |
| `extra_tests.py`, `joint_widths.py` | other D-functions, seasons, free settings; check of the bandwidth rule |
| `nightsplit.py` | splits by night and by blocks of solar longitude |
| `application.py`, `transfer.py`, `sources.py` | threshold law: whole catalogues, out of sample, per sporadic source |
| `injection.py` | significance tests: calibration, injected streams, GMN showers |
| `showermask.py`, `errors.py` | unassigned showers, duplicates, measurement noise, quality cuts |
| `paper_numbers.py` | other numbers of the paper |

Some of the tests compare the package with WMPL or with earlier code, and are
skipped unless the paths listed in `tests/conftest.py` are set.

## Notes

Claude (Anthropic) was used to assist with code development, data analysis, and
reviews of the code and results, as declared in the paper. MIT licence. The
reference and the Zenodo DOI will be added on publication.
