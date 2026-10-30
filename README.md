# sporadic-background

A synthetic sporadic meteoroid background that crosses the Earth's orbit by
construction and does not copy the catalogue it was fitted to.

Deciding whether a group of meteoroid orbits is a stream means deciding
whether they are more alike than unrelated orbits would be by chance. That
needs a model of the sporadic background that can be sampled at will. This
package fits one to a sporadic catalogue (CAMS, GMN or any network with
geocentric radiants and speeds) and draws as many synthetic orbits as you
need.

**How it works**, in four steps:

1. **Representation.** Each orbit is its heliocentric velocity at the Earth:
   a direction on the unit sphere and an energy
   `s = logit(|V|²/V_esc²) = ln(2a/r − 1)`. Every point of that space is a
   bound orbit that meets the Earth, so every synthetic orbit is
   Earth-crossing, and the sphere has no edges where a kernel could spill
   over.
2. **Density.** There is one kernel per catalogue orbit: von Mises–Fisher
   on the direction times a Gaussian on the energy. The kernels adapt to the
   local density (Abramson 1982).
3. **Widths.** The kernel widths maximise the 5-fold held-out likelihood,
   subject to a measured no-memorisation constraint. Synthetic orbits must be
   at least 90 % as far from the fitting orbits as an independent sample is
   (92 % above 60 000 orbits). The angular width rises in 5 % steps until
   they are.
4. **Calibration.** A pool 20 times larger than requested is raked
   (Deming & Stephan 1940), so that the one-dimensional distributions of
   q, e, i, Ω, ω, v_g and 1/a match the catalogue. The sample is then drawn
   from the pool without replacement. No synthetic orbit is a catalogue
   orbit.

The method and its validation are described in the accompanying paper
(Peña-Asensio, *A&A*, submitted; reference to be added). It was validated
on four catalogues and 100 cross-fitted evaluations: CAMS v2 and the Global
Meteor Network years 2023, 2024 and 2025. Two of those catalogues were
never used during development.

## Install

```bash
git clone https://github.com/AstroEloy/sporadic-background.git
cd sporadic-background
pip install -e .            # or: conda env create -f environment.yml
```

Python ≥ 3.10 with numpy, scipy, pandas and matplotlib. The paper's numbers
were produced with numpy 2.4.4, scipy 1.17.1 and pandas 3.0.2.

## Quick start: command line

```bash
# 1. a sporadic catalogue
sporadic clean-cams CAMS-v2-2013.csv -o cams.csv                       # 58 029 orbits
sporadic clean-gmn traj_summary_yearly_2024.txt --year 2024 -o gmn2024.csv  # duplicates removed

# 2. fit the generator (CAMS: ~30 min with 4 processes; GMN years: hours)
sporadic fit cams.csv -o cams.pkl --procs 4 --summary cams_fit.json

# 3. draw synthetic orbits
sporadic sample cams.pkl -n 100000 -o synthetic.csv --seed 1

# association threshold D*(N) per inclination band, observed and synthetic
sporadic threshold cams.csv --model cams.pkl --function D_SH D_N -o law.json
```

`synthetic.csv` has the columns `lam_sc, beta_g, vg, sol` (Sun-centred
ecliptic radiant, km/s and solar longitude, degrees) and
`q, e, i, w, node, a, inva` (au and degrees).

Other commands:

| command | what it does |
|---|---|
| `sporadic dedup in.csv -o out.csv` | removes duplicate trajectories from a GMN catalogue |
| `sporadic validate train.csv test.csv model.pkl -o eval.json` | runs the validation battery |

Each command has `--help`. Long fits can be made resumable with
`--checkpoint DIR`.

## Quick start: Python

```python
import numpy as np
from sporadic_bg import SporadicBackground, load_catalogue, load

cat = load_catalogue("cams.csv")
gen = SporadicBackground(procs=4).fit(cat)
synthetic = gen.sample(100_000, np.random.default_rng(1))
gen.save("cams.pkl")            # later: gen = load("cams.pkl")
print(gen.summary())            # widths, likelihood optimum, memorisation path
```

To fit your own catalogue, it needs at least these columns:
- **Geocentric:** `lam_sc`, `beta_g`, `vg`, `sol`.
- **Elements for the calibration:** `q`, `e`, `i`, `node`, `w`, `inva` (= 1/a).

## Data

- **CAMS v2:** use `CAMS-v2-2013.csv`, distributed with Vida et al. (2017) at
  <https://github.com/dvida/GenMeteorSporadics>.
  - `clean-cams` applies the selection of their loader: Qc ≥ 15°,
    σ_vg < 0.1 v_g, no shower, e < 1. It then drops repeated orbits, leaving
    58 029.
  - It returns the rows in the fixed order that the paper's splits refer to.
- **GMN:** use the trajectory summaries of the Global Meteor Network
  (Vida et al. 2021), from <https://globalmeteornetwork.org/data/>, either
  yearly or the multi-year file. The data are released under CC BY 4.0.
  - `clean-gmn` keeps sporadic meteors with Qc ≥ 15°, e < 1, at least two
    stations and σ_vg > 0.
  - It then removes duplicate trajectories, meaning the same meteor solved
    twice from different station sets. A pair counts as a duplicate when the
    begin times are within 2 s, the radiants within 3° and v_g within 10 %.
    The solution with most stations is kept, then the one with the largest Qc
    (see [wmpg/WesternMeteorPyLib#168](https://github.com/wmpg/WesternMeteorPyLib/issues/168)).
  - In the paper this removed 4.97 % (2025), 1.45 % (2024) and 0.88 % (2023)
    of the sporadic orbits.

No catalogue data are included in this repository.

## Reproducing the paper

The scripts read the cleaned catalogues from `$SPORADIC_DATA`
(`cams.csv`, `gmn2023.csv`, `gmn2024.csv`, `gmn2025.csv`). They write JSON
results to `$SPORADIC_RESULTS` and models to `$SPORADIC_MODELS`. Every random
draw is keyed by text, with the keys of the runs reported in the paper, so the
numbers are reproduced exactly.

| script | content |
|---|---|
| `scripts/validate.py` | the two confirmation rounds, with criteria fixed in advance; scale and twice-the-size tests; `summary` applies the criteria |
| `scripts/compare.py` | the seed-based generator, a KDE in orbital elements, KDns (Vida et al. 2017; needs `KDNS_DIR`), and the geocentric KDE of Shober (2026), on the same splits |
| `scripts/extra_tests.py` | thresholds under D_SH, D_H, ρ₁, ρ₂ and D_N; Jopek's (2021) nearest-neighbour statistics; seasons; sensitivity to the fixed settings |
| `scripts/application.py` | whole-catalogue fits and the law D\*(N) = A N^−α per band and function |
| `figures/*.py` | the six figures of the paper (`data_marginals.py` first for `fig_marginals`) |
| `scripts/run_all.sh` | all of the above, in order |

Full runs are long: tens of fits per confirmation round, and hours per
whole GMN year.

## Tests

```bash
pytest                      # self-contained checks, run anywhere
```

These tests check the geometry round trip, that every synthetic orbit has a
node on the Earth's orbit, and the dissimilarity functions.

`tests/test_equivalence.py` and `tests/test_cams_split.py` compare the
package with the research code and data used for the paper, number by
number. Point the environment variables listed in `tests/conftest.py` at
local copies to run them. They check the following, and are skipped
otherwise:
- **Numerical identity:** the geometry, metrics, density, cross-validation
  and raking are bit-identical to the research code.
- **`clean-cams`:** reproduces the 58 029 orbits exactly.
- **Duplicate removal:** drops exactly 2304 of 263 154 GMN 2023 orbits.
- **Refit on CAMS split k = 0:** the published widths and the published
  sample are reproduced exactly.

## Citation

Peña-Asensio, E., *A synthetic sporadic meteoroid background*, A&A
(submitted). The full reference will be added on publication.

## License

MIT; see [LICENSE](LICENSE).
