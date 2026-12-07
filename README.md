# Gaia DR4 Milky Way rotation curve vs the locked MSTG/RNG MC4 prediction

Benjamin John Schulz

This repository measures the Milky Way's circular-speed curve from Gaia DR4 (released 2 December 2026) and scores it against the MSTG/RNG MC4 prediction that was locked on 9 October 2026, before the release:

- Prediction repo: [HiroSakuraba/mstg-mw-prediction](https://github.com/HiroSakuraba/mstg-mw-prediction), lock commit `0b25f72`, zip SHA-256 `bcc9eb6d…60cd`.
- The prediction table is copied verbatim into `locked/mw_calibrated_prediction.json`. Its SHA-256 is checked against the locked package's `SHA256SUMS` every time it is loaded, so the code refuses to compare against anything else.

The analysis choices here (cuts, distances, binning, Jeans assumptions) are **not** pre-registered. They are meant to be iterated on. Every run saves the exact config it used and that config's SHA-256 next to its results, so each curve can be traced to the choices behind it.

## What it does

Two independent tracer populations:

1. **Red giants with RVS radial velocities** (`gaiadr4.gaia_source` + `gaiadr4.ap_xp`). The circular speed comes from the axisymmetric Jeans equation (as in Eilers et al. 2019): v_c² = ⟨v_φ²⟩ − ⟨v_R²⟩(1 − R/h_R − R/h_σ).
2. **Classical Cepheids** (`gaiadr4.vari_cepheid`, DCEP fundamental and first overtone). Distances come from a period–Wesenheit relation, W = G − 1.90 (BP − RP), using intensity-averaged magnitudes. The relation's slope, zero point and first-overtone offset are **fitted to the sample's own corrected parallaxes**, in parallax space, so there is no Lutz–Kelker bias and no imported calibration. The mean RVs are pulsation-averaged (`average_rv`).

In each radial bin, a Gaussian velocity ellipsoid (plus an optional broad outlier component) is fitted by projecting it onto every star's own observables. Stars **with** a radial velocity contribute (pmra, pmdec, v_los). Stars **without** one contribute their two proper motions. Both kinds go into the same likelihood. That is what lets faint outer-disc Cepheids without RVS spectra reach the 20–30 kpc window. Errors come from a bootstrap that resamples stars and redraws their distances.

Corrected parallax = `parallax − tentative_parallax_bias`, per the DR4 data model. The DR4 known-issues page flags this correction for some quasar subsets (typically 10–20% of the parallax error). It can be switched off in the config.

## Scoring against the lock

The locked falsification criteria for DR4 disc tracers are:

- **C1:** MC4 fails if the 20–30 kpc curve is flat at ≥ 215 km/s.
- **C2:** MC4 fails if the curve falls below 185 km/s at 25 kpc.

The lock does not define "flat" or a confidence level. `mwdr4/compare.py` makes these operational as a straight-line fit over 20–30 kpc, v(R) = v₂₅ + s (R − 25), with 95% intervals:

- C1 is triggered if v₂₅'s lower bound is ≥ 215 **and** a zero or positive slope is allowed.
- C2 is triggered if v₂₅'s upper bound is < 185.

This is an analysis choice, not part of the lock. All fit numbers are written out so other readings can be applied. For reference, MC4 predicts v₂₅ = 199.4 km/s and a slope of −1.58 km/s/kpc over 20–30 kpc.

The outer-halo criteria (M(<50), M(<100) from streams) are not tested here.

## Usage

```bash
pip install -r requirements.txt

python -m mwdr4 fetch               # download both tracers into data/ (async TAP jobs)
python -m mwdr4 run --name first    # -> results/first/: curves, score.json, rotation_curve.png
python -m mwdr4 sweep               # rerun under systematics variants -> systematics_<tracer>.csv
```

Any config key can be overridden from the command line, e.g. `--set kinematics.n_bootstrap=20` or `--set tracers.giants.distance_method=gspphot`.

On busy days the Gaia Archive limits anonymous users to a shared job queue. You get your own queue with an archive account: put the username and password on two lines of a local file (never commit it) and set `archive.credentials_file` to its path.

### Mock test (no network)

```bash
python -m mwdr4 mock --truth mc4         # or --truth flat:225
python -m mwdr4 --set archive.out_dir=data_mock \
  --set tracers.giants.distance_method=external \
  --set tracers.giants.external_distances=data_mock/giants_external_distances.csv run --name mock
python -m pytest -q tests
```

The mocks obey the Jeans assumptions by construction. They test the code (frames, projection, likelihood, distances, bootstrap), not the physics. On an MC4-truth mock, both tracers recover v_c to within about 1 km/s from 7 to 31 kpc, and C1/C2 are not triggered. On a flat 225 km/s mock, C1 is triggered.

## Published curves

`literature/` holds four published circular-velocity curves. Each was extracted from the table in its paper's arXiv LaTeX source, and each CSV header records the citation, DOI, which table it came from, the source file's SHA-256, and what the error bars include:

| File | Paper | Data | Errors in the table |
|---|---|---|---|
| `eilers2019.csv` | Eilers et al. 2019, ApJ 871, 120 | APOGEE giants, Gaia DR2 | statistical only (paper quotes ~2–5% systematics) |
| `ou2024.csv` | Ou et al. 2024, MNRAS 528, 693 | APOGEE DR17 giants, Gaia DR3 | statistical only (paper quotes 2–4% to 22 kpc, >15% beyond) |
| `jiao2023.csv` | Jiao et al. 2023, A&A 678, A208 | Gaia DR3 (Wang et al. sample) | include systematics |
| `wang2023.csv` | Wang et al. 2023, ApJ 942, 12 | Gaia DR3 anticentre | as published |

Every `run` draws them under the DR4 points (set `literature.overlay_on_run: false` to turn this off). To score each one against the locked criteria on its own, run:

```bash
python -m mwdr4 literature     # -> results/literature/: score table (md + json) and plot
```

Each curve is scored twice: with its published error bars, and with the systematic fractions its paper quotes added in quadrature (`literature.sys_fraction`). The curves use each paper's own solar parameters. They are **not independent** (Jiao reanalyses Wang's sample, and Ou extends the Eilers method), so they are never combined into one fit.

## MC4 on M31 and M33 (out-of-sample, not part of the lock)

`python -m mwdr4 external` runs the locked MC4 model on M31 and M33. Neither galaxy is in the SPARC sample MC4 was fitted to. Results go to `results/external/`: a score table (md and json) and one plot per galaxy.

**The model.** `mwdr4/mc4.py` loads the locked pipeline and SPARC fit from `locked/`. It checks both against the SHA-256 values in the locked package and evaluates MC4 exactly as `mw_locked.py` did. A test checks that it reproduces the locked Milky Way curve to the digit.

**Baryon models** (`external_galaxies/galaxies.yaml`, data in `external_galaxies/data/`, every file with a provenance header):

| | Stars | Gas | Primary curve | Cross-check |
|---|---|---|---|---|
| M33 (840 kpc) | Tabulated stellar surface density from SED fitting, 4.9e9 Msun (Corbelli et al. 2014) | Tabulated HI + H2 profile, ×1.33 for helium (same paper) | Corbelli et al. 2014 HI, to 22.7 kpc | Kam et al. 2015 Hα, to 8 kpc |
| M31 (785 kpc) | Sérsic bulge (n = 1.1, Re = 1.3 kpc) + exponential disc (Rd = 5.6 kpc). Two published mass choices: **SSP** (6.4e10 + 7.1e10) and **HYB** (2.4e10 + 7.1e10) (Chemin et al. 2009) | Tabulated HI ×1.33, plus 3.5e8 Msun of H2 spread like the HI (same paper) | Corbelli et al. 2010 HI (warped tilted rings), 8.5–36.5 kpc | Chemin et al. 2009 HI, R ≥ 4 kpc |

M33's Table 1 comes from the published A&A online table (the arXiv source has only a placeholder row). It was transcribed twice, independently, with identical results, and its stellar column integrates to the paper's stated mass.

**Protocols.**
- *Zero-parameter:* published masses, nothing fitted.
- *Inner-calibrated:* one stellar-mass scale factor is fitted on R ≤ 2.2 Rd and the rest of the curve is predicted. `all_baryons` also scales the gas, as the Milky Way lock did. A 3 Rd version shows how sensitive the result is to that radius.

Scores are χ² inside and outside the calibration radius, plus the mean residual in a "mid" band and a "far" band (the outer half of the curve).

**Caveats.**
- The disc solver treats each disc as thin (softening 0.02 kpc), within ~1% of the exact exponential disc.
- M31's disc is a smooth exponential. Chemin used the observed profile, which carries its wiggles.
- Chemin and Corbelli disagree in M31's warped outer disc (beyond ~30 kpc). That region dominates the Chemin cross-check χ².
- The tabulated gas ends at the last measured radius, which puts a small kink in M33's MC4 curve at 22.7 kpc.

## Things to know before trusting a number

- **Giant reach depends on distances.** With parallax alone, and the default floor of parallax/error ≥ 3 (without it the distance prior sets the outer bins), giants stop around 20–22 kpc. To reach farther, swap in spectrophotometric distances with `distance_method: external` (for example, DR4-based Bailer-Jones or StarHorse catalogues once they are released). `gspphot` is also available.
- **The 20–30 kpc window therefore rests mainly on the Cepheids**, for now.
- Neglected terms: the tilt term in the Jeans equation, the warp (|z| is measured from z = 0), and non-axisymmetry. Use the azimuth wedge and |z| cuts to probe these.
- The tracer scale lengths h_R are assumed, not measured. `sweep` varies them along with R0, U_sun, the distance prior and the Wesenheit coefficient.
- `compare.sys_floor_kms` (default 3 km/s) is a placeholder. Replace it with the `sweep` output.
- Speed: each bootstrap re-transforms all stars with astropy. Expect about 6 s per bootstrap per 20k stars.

## Layout

```
config/default.yaml   all analysis choices
locked/               verbatim locked MC4 prediction (hash-checked)
mwdr4/fetch.py        ADQL + async TAP download
mwdr4/distances.py    parallax posterior, GSP-Phot, external, Cepheid P-W self-calibration
mwdr4/frames.py       galactocentric frame and exact velocity -> observable map
mwdr4/kinematics.py   per-bin ellipsoid likelihood (5D + 6D) and Jeans v_c
mwdr4/analysis.py     binning, cuts, bootstrap
mwdr4/compare.py      scoring and locked falsification criteria
mwdr4/mock.py         mock catalogues with known v_c
mwdr4/literature.py   published curves: loading, overlay, scoring
mwdr4/mc4.py          locked MC4 model for any baryon model (hash-checked)
mwdr4/baryons.py      Newtonian curves: tabulated discs, exponential disc, Sersic bulge
mwdr4/external.py     M31/M33 test: protocols, scoring, plots
external_galaxies/    galaxy definitions and rotation-curve data
literature/           published curves with provenance headers
```
