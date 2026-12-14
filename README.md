# Inverse_model_CMC_1

Code for Saraswat & O'Reilly, *How much does resting EEG constrain estimates of local
excitation-inhibition ratios? A variance-ratio check of prior dependence in a canonical
microcircuit model.*

The paper asks how much a resting EEG cross-spectrum narrows six local E/I ratios of a
six-population canonical microcircuit model (CMC), compared with how much the priors
narrow them. For each ratio it computes the variance ratio κ (posterior over prior
variance) with bounds that account for numerical error, under three treatments of the
other parameters: data only, the model's priors, and all other directions fixed. It then
repeats the test at more saturated operating points and at points fitted to 16 HBN
recordings.

Everything here is the code needed to reproduce the paper's numbers, tables and figures,
and nothing else.

## Install

Python 3.12. The versions below are the ones the paper's results were produced with.

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
make install
```

`make install` runs `pip install -r requirements.txt` (exact pins: PyTorch 2.5.1, NumPy
2.3.5, SciPy 1.17.0, MNE 1.13.2, PyPREP 0.10.0, …) and installs the package from `src/`
without touching those pins. All computation is in float64 on the CPU.

## Check the install (under 5 minutes)

```bash
make smoke
```

This runs the numerical property tests (κ intervals, Proposition 1's η-form bound, the
prior tolerance γ*, the widening analysis) and recomputes seed 11 of the main run,
comparing every number with the record behind Table 1
(`tests/data/paper_stationary_a3_seed_00011.json`). `make test` runs the full suite
(about 2 minutes).

## Repository layout

| Path | Contents |
|---|---|
| `src/cmc_inverse/` | the package: model (`cmc/`, `wholebrain/`), EEG forward model and HBN loading (`eeg/`), κ, bounds and γ* (`evaluation/`), and one module per analysis (`scripts/`) |
| `scripts/` | table builders and small checks that read saved run records |
| `data/derived/` | small inputs: electrode selection, lead fields, the 200 operating points (see `data/README.md`) |
| `protocol/` | the saturation-experiment protocol and hash file from commit `aa0d43f` (see `protocol/NOTE.md`) |
| `results/` | the tables as CSV and Markdown; `results/paper_reference/` holds summaries from the paper's own runs for comparison |
| `figures/` | figures written by the commands below |
| `outputs/` | run records (not tracked; written by the commands below) |
| `tests/` | unit tests and the smoke test |

## From figure or table to command

Run every command from the repository root. Times are wall-clock on an Apple M-series
laptop. The main run uses three shards (`SHARDS=3`); "summed" means the total over
points, which parallelises with `--shard i/n` where a script offers it.

| Paper item | Command | Main script(s) | Output | Time |
|---|---|---|---|---|
| Table 1; §3.1 (168 points, data-only bound ≥ 1−10⁻¹⁰ in all 1,008 cases) | `make table1` | `run_stationary_test`, `scripts/make_table1.py` | `results/table1.csv` | 25 min |
| §3.1 Spearman −0.59 / −0.80 | `make spearman` | `scripts/compute_spearman_responsive.py` | `results/spearman_responsive.json` | seconds |
| §3.1 flat directions 36–85 (median 61); Table S3 | `make null-space` | `run_null_space_population`, `run_null_space_probe` | `outputs/null_space_*` | 7 min |
| §3.1 noise ×1 and ×100 | `make stationary-a2` | `run_stationary_test`, `analyse_stationary_full` | `outputs/stationary_full_summary_20261123.json` | 75 min |
| §3.2 adversarial search (48 of 60, 0.709) | `make supp-sensitivity` (last line) | `analyse_raise_form_counterexamples` | `outputs/raise_form_counterexamples_20261119` | 1 min |
| §3.2, S6 same-target widening (3.7×) | `make figure-data` | `analyse_target_widening` | `outputs/target_widening_a6_20261123.json` | needs `supp-original-obs` |
| §2.6, S2 error budget, Table S2 | `make error-budget` | `run_error_budget_audit`, `analyse_error_budget`, `run_transient_qr_audit` | `outputs/error_budget_a3_*` | 6 h summed |
| S2 SVD routines (85–99.9 %, 144th value) | `make svd-drivers` | `scripts/compare_svd_drivers.py` | `results/svd_driver_comparison.json` | seconds, after the float64 Jacobian (1–3 h) |
| Proposition 3 (3,000 problems) | `python scripts/check_floor_bound.py` | — | `results/floor_bound_check.json` | 1 s |
| Fig. 1 | `make fig1` | `make_stationary_figures --only fig6` | `figures/fig6_population_s.pdf` | seconds |
| Fig. 2 | `make fig2` | `build_stationary_figure_data`, `make_stationary_figures --only fig8` | `figures/fig8_prior_trust_s.pdf` | 20 min |
| Table 2; §3.4 saturation | `make saturation table2` | `run_stationary_test` (8 levels), `analyse_saturation_experiment` | `results/table2.csv` | 3 h |
| Table 3; §3.5 HBN | `make hbn-download hbn-prep hbn-fits hbn-test table3` | `run_hbn_prep`, `fit_hbn_stationary`, `run_hbn_test`, `analyse_hbn_test`, `analyse_stop_point` | `results/table3.csv` | 24 h fits + 10 h tests |
| S5, Table S4, Fig. S2–S3 | `make supp-worked-example` | `run_worked_example_stationary` | `outputs/worked_example_a5_seed203_20261124` | minutes (local part) |
| S8 prior shifts and modes, Fig. S6 | `make supp-worked-example` | same, `--parts shift,modes` | same | 16 h |
| S8 profiles, Fig. S7 | `make supp-profiles` | `run_stationary_profile` | `outputs/stationary_profile_a4_20261124` | 2.8 h |
| Fig. S1, Fig. S5 | `make supp-figures` | `make_manuscript_figures` | `figures/fig1_setup.pdf`, `figures/fig0_two_parameter.pdf` | seconds |
| Fig. S4 | `make supp-figures` | `make_stationary_figures --only fig9` | `figures/fig9_scale_s.pdf` | after widening |
| S10, Table S6 | `make supp-second-obs` | `run_stationary_second_obs`, `analyse_stationary_second_obs` | `outputs/stationary_second_obs_a7_*` | 50 min |
| S11, Table S7 | `make supp-original-obs` | `run_heteroscedastic_population`, `analyse_prior_trust`, `run_per_node_saturation`, `analyse_rank1_ceiling` | `outputs/heteroscedastic_20261114`, … | 1 h; 570 MB |
| S12, Tables S8–S9 | `make supp-simulation` | `validate_stationary_vs_simulation` | `outputs/stationary_vs_simulation_*` | 12 min |
| S13 covariance validation, permutation test | `make supp-sensitivity` | `run_covariance_validation`, `run_sensor_permutation_null` | `outputs/*_prep_20261126` | needs HBN |
| S1 reparameterisation (0.5577–0.8624) | `python scripts/check_reparameterisation.py` | — | `results/reparameterisation_check.json` | 1 s |
| Table S5, S13 region sets and lead-field rotation (3.65°, 13.35°) | `make supp-august` | `run_matched_jacobian`, `run_whitened_certificate`, `run_invariant_*`, `run_box_floor_probe`, `compare_label_sets`, `decompose_subspace_rotation`, `scripts/make_table_s5.py` | `results/table_s5.json`, `outputs/invariant_*` | about 1 h per Jacobian (six); needs HBN for the legacy one |
| S14 posterior check (optional) | see below | `run_posterior_validation`, `analyse_posterior_validation`, `probe_posterior_curvature` | `outputs/postval_*` | 3 h per chain |
| S15–S16 numerical properties | `make test` | `tests/test_spectral_kappa.py`, `tests/test_eta_form_bounds.py`, `tests/test_prior_tolerance.py` | — | 2 min |

### Posterior check (optional, long)

Twelve NUTS chains (seed 11, SNR 40, four datasets, three chains each), about 3 hours
per chain:

```bash
python -m cmc_inverse.scripts.run_posterior_validation --seed 11 --dataset 0 --snr 40 --mode linear --chain 0 --out outputs/postval_pilot_v2_20261128
```

Repeat for `--dataset 0..3` and `--chain 0..2`, then:

```bash
python -m cmc_inverse.scripts.analyse_posterior_validation --root outputs/postval_pilot_v2_20261128
```

## Seeds

Every random draw is seeded and the seed is recorded in each run's manifest.

* Operating points: connectome and parameter draws use seeds 11–210.
* Saturation bootstrap: `numpy.random.default_rng(20261127)`.
* PREP (RANSAC): seed 20261126.
* HBN fits: anchor seed 11; start *k* of subject *s* uses `default_rng(20000 + 100·s + k)`.
* Adversarial search: problem *i* uses `default_rng(seed_offset + i)`.
* Proposition 3 check: problem *i* uses `default_rng(3000 + i)`.
* NUTS: chain seed `1000·seed + 10·dataset + chain`.

## Two files that must not be edited

`src/cmc_inverse/scripts/run_stationary_test.py` and
`src/cmc_inverse/scripts/analyse_saturation_experiment.py` match the SHA-256 recorded
before the saturation runs (`make check-hashes`; details in `protocol/NOTE.md`). They
are excluded from formatting and linting.

## Licence and citation

Code: MIT (`LICENSE`). HBN-EEG data: CC-BY-SA 4.0, not redistributed here (see
`data/README.md`). Please cite the paper (`CITATION.cff`).
