# Reproduce the paper's tables and figures. Run every target from the repository root.
# Outputs go to outputs/ (run records), results/ (tables) and figures/.
# Times are wall-clock on an Apple M-series laptop with SHARDS=3.

PY      ?= python
M        = $(PY) -m cmc_inverse.scripts
SHARDS  ?= 3
THREADS ?= 3
ENV      = OMP_NUM_THREADS=$(THREADS) VECLIB_MAXIMUM_THREADS=$(THREADS)
POP      = data/derived/admissible_population_20261026
CERT     = data/derived/channel_certificate_20260804/channel_certificate.json
LF       = data/derived/matched_leadfield_20260804
JM       = data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json
JM64     = data/derived/matched_jacobian_f64_20260813/matched_jacobian_manifest.json
O        = outputs
HBN      = data/hbn/R11_mini_L100_bdf
# the 169 operating points that passed the gate on the original observation
SEEDS   := $(shell $(PY) -c "import json,glob;print(' '.join(str(json.load(open(f))['seed']) for f in sorted(glob.glob('$(POP)/seeds/*.json')) if json.load(open(f))['gate']['admissible']))" 2>/dev/null)

# run_stationary_test over the 169 points in $(SHARDS) parallel shards: $(call stationary,OUT,EXTRA_ARGS)
define stationary
	@for i in $$(seq 1 $(SHARDS)); do \
	  s=$$(echo $(SEEDS) | tr ' ' '\n' | awk -v k=$(SHARDS) -v i=$$i 'NR%k==i%k' | paste -sd, -); \
	  $(ENV) $(M).run_stationary_test --population $(POP) --seeds $$s $(2) --out $(1) & \
	done; wait
endef

.PHONY: help install test lint smoke check-hashes all tables figures \
        stationary stationary-a2 null-space table1 spearman figure-data fig1 fig2 supp-figures \
        error-budget saturation table2 hbn-download hbn-prep hbn-fits hbn-test table3 \
        supp-worked-example supp-profiles supp-second-obs supp-original-obs supp-simulation \
        supp-sensitivity supp-august supp-posterior svd-drivers

help:
	@echo "make install | test | smoke | check-hashes"
	@echo "make table1 spearman null-space fig1 fig2 supp-figures   (about 1 h)"
	@echo "make saturation table2                                     (about 3 h)"
	@echo "make hbn-download hbn-prep hbn-fits hbn-test table3        (about 1-2 days)"
	@echo "See README.md for every figure and table."

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

smoke:  ## under 5 minutes: unit tests for the numerical core, plus seed 11 against the paper's record
	$(PY) -m pytest -q tests/test_smoke_reproduce.py tests/test_spectral_kappa.py \
	  tests/test_eta_form_bounds.py tests/test_prior_tolerance.py tests/test_target_widening.py

check-hashes:
	shasum -a 256 protocol/PROTOCOL_SATURATION_20261127.md \
	  src/cmc_inverse/scripts/analyse_saturation_experiment.py \
	  src/cmc_inverse/scripts/run_stationary_test.py

all: tables figures

tables: table1 table2 table3 spearman
figures: fig1 fig2 supp-figures

# ---------------------------------------------------------------- inputs (already in data/derived)
inputs:  ## rebuild data/derived from scratch (needs HBN montage via MNE; ~30 min)
	$(M).build_channel_certificate --out $(O)/channel_certificate_20260804
	$(M).build_matched_leadfield --certificate $(CERT) --out $(O)/matched_leadfield_20260804
	$(M).run_admissible_population --certificate $(CERT) --matched-leadfield $(LF) \
	  --jacobian-manifest $(JM) --first-seed 11 --n-seeds 200 --out $(O)/admissible_population_20261026

# ---------------------------------------------------------------- main synthetic test (Sec. 3.1-3.3)
stationary:  ## Table 1, Sec. 3.1-3.3: 169 points, error budget x10 (~25 min)
	$(call stationary,$(O)/stationary_test_a3_eps10xtotal_r10_20261124,--neural-to-noise 10 --eps-relative 8.14e-13)

stationary-a2:  ## figure data, widening, noise x1 / x100 (~75 min)
	$(call stationary,$(O)/stationary_test_a2_r10_20261123,--neural-to-noise 10 --eps-relative 1.461e-14)
	$(call stationary,$(O)/stationary_test_a2_r1_20261123,--neural-to-noise 1 --eps-relative 1.461e-14)
	$(call stationary,$(O)/stationary_test_a2_r100_20261123,--neural-to-noise 100 --eps-relative 1.461e-14)
	$(M).analyse_stationary_full --run stationary_test_a2_r{ratio}_20261123 \
	  --out $(O)/stationary_full_summary_20261123.json

table1: stationary
	$(PY) scripts/make_table1.py --records $(O)/stationary_test_a3_eps10xtotal_r10_20261124 --out results/table1.csv

spearman: stationary
	$(PY) scripts/compute_spearman_responsive.py --records $(O)/stationary_test_a3_eps10xtotal_r10_20261124

null-space: stationary  ## Sec. 3.1 flat directions 36-85 (~5 min) and Table S3 (three seeds, ~2 min)
	$(M).run_null_space_population --out $(O)/null_space_population_20261207
	$(M).run_null_space_probe --seeds 203,11,30 --out $(O)/null_space_probe_20261128

# ---------------------------------------------------------------- figures
figure-data: stationary-a2 error-budget supp-worked-example supp-profiles
	$(M).build_stationary_figure_data --out $(O)/stationary_figure_data_a8_20261126
	$(M).analyse_target_widening --out $(O)/target_widening_a6_20261123.json

fig1: figure-data
	$(M).make_stationary_figures --only fig6 --out figures
fig2: figure-data
	$(M).make_stationary_figures --only fig8 --out figures
supp-figures: figure-data
	$(M).make_stationary_figures --only fig2,fig5,fig7,fig9,fig10 --out figures
	$(M).make_manuscript_figures --only fig1_setup,fig0_two_parameter --out figures

svd-drivers: $(O)/_jacobian_cache/jacobian_39df7f071992151b.npz  ## S2: the two SVD routines
	$(PY) scripts/compare_svd_drivers.py --out results/svd_driver_comparison.json

$(O)/_jacobian_cache/jacobian_39df7f071992151b.npz:  ## float64 seed-11 Jacobian (S1, S2, Table S5; 1-3 h)
	$(ENV) $(M).run_matched_jacobian --certificate $(CERT) --leadfield $(LF) --dtype float64 \
	  --out $(O)/matched_jacobian_f64_20260813

# ---------------------------------------------------------------- error budget (Sec. 2.6, S2)
error-budget:  ## ~6 h summed; shards with --shard i/n
	$(ENV) $(M).run_error_budget_audit --neural-to-noise 10 --out $(O)/error_budget_a3_r10_20261123
	$(M).analyse_error_budget --audit $(O)/error_budget_a3_r10_20261123 \
	  --out $(O)/error_budget_a3_summary_20261123.json
	$(ENV) $(M).run_transient_qr_audit --out $(O)/transient_qr_audit_a3_20261123

# ---------------------------------------------------------------- saturation experiment (Sec. 3.4, Table 2)
SAT = --seeds 11-210 --eps-relative 8.14e-13 --population $(POP)
MATCH = --selfconn-relative-sd 0.046289574774
saturation:  ## eight levels x 200 points (~20 min each), then the analysis fixed in protocol/
	$(ENV) $(M).run_stationary_test $(SAT) --background-drive 0.5 --self-gain 1.6875 --out $(O)/sat_base_d0.50_g1.6875_20261127
	$(ENV) $(M).run_stationary_test $(SAT) --background-drive 0.5 --self-gain 33.75 $(MATCH) \
	  --sigma-from $(O)/sat_base_d0.50_g1.6875_20261127 --out $(O)/sat_SENS_d0.50_g33.75_20261127
	$(ENV) $(M).run_stationary_test $(SAT) --background-drive 0.2 --self-gain 33.75 $(MATCH) --out $(O)/sat_S2M_d0.20_g33.75_20261127
	$(ENV) $(M).run_stationary_test $(SAT) --background-drive 0.5 --self-gain 33.75 $(MATCH) --out $(O)/sat_P1M_d0.50_g33.75_20261127
	$(ENV) $(M).run_stationary_test $(SAT) --background-drive 0.5 --self-gain 33.75 --out $(O)/sat_P1_d0.50_g33.75_20261127
	$(ENV) $(M).run_stationary_test $(SAT) --background-drive 0.35 --self-gain 33.75 $(MATCH) --out $(O)/sat_S2M_d0.35_g33.75_20261127
	for d in 0.20 0.35 0.70; do \
	  $(ENV) $(M).run_stationary_test $(SAT) --background-drive $$d --self-gain 1.6875 --out $(O)/sat_S1_d$${d}_g1.6875_20261127 || exit 1; \
	done
	$(M).analyse_saturation_experiment --baseline base=$(O)/sat_base_d0.50_g1.6875_20261127 \
	  --paper-baseline $(O)/stationary_test_a3_eps10xtotal_r10_20261124 \
	  --levels P1M_d0.50=$(O)/sat_P1M_d0.50_g33.75_20261127 P1_d0.50=$(O)/sat_P1_d0.50_g33.75_20261127 \
	  S2M_d0.35=$(O)/sat_S2M_d0.35_g33.75_20261127 S2M_d0.20=$(O)/sat_S2M_d0.20_g33.75_20261127 \
	  S1_d0.20=$(O)/sat_S1_d0.20_g1.6875_20261127 S1_d0.35=$(O)/sat_S1_d0.35_g1.6875_20261127 \
	  S1_d0.70=$(O)/sat_S1_d0.70_g1.6875_20261127 SENS_d0.50=$(O)/sat_SENS_d0.50_g33.75_20261127 \
	  --out $(O)/sat_analysis_20261127
	$(M).probe_drive_saturation --seeds 211-240 --drives 0.1,0.2,0.35,0.5,0.7,1.0,1.4 \
	  --out $(O)/drive_saturation_pilot_20261127
	$(M).run_error_budget_audit --seeds 11,30,52,77,101,123,150,161,188,203 --background-drive 0.5 \
	  --self-gain 33.75 --no-fd --out $(O)/sat_epscheck_d0.50_g33.75_20261127

table2:
	$(PY) scripts/make_table2.py --analysis $(O)/sat_analysis_20261127/saturation_analysis.json --out results/table2.csv

# ---------------------------------------------------------------- HBN recordings (Sec. 3.5, Table 3, S9)
hbn-download:
	bash scripts/download_hbn.sh

hbn-prep:  ## PyPREP with RANSAC, seed 20261126 (~10 min)
	$(M).run_hbn_prep --certificate $(CERT) --data-root $(HBN) --out $(O)/hbn_prep_20261126

FIT = --certificate $(CERT) --matched-leadfield $(LF) --jacobian-manifest $(JM) --data-root $(HBN) \
      --prep-dir $(O)/hbn_prep_20261126 --noise diag --feasible-starts --step-tol 1e-10 --n-starts 5 \
      --max-iter 2000 --stall-nats 3 --stall-window 300 --snapshot-iters 300,1000
hbn-fits:  ## ~73 CPU-hours; about 24 h in three shards
	@for i in 0 1 2; do $(ENV) $(M).fit_hbn_stationary $(FIT) --shard $$i/3 --out $(O)/hbn_a10_fits_v2_20261126 & done; wait

TEST = --certificate $(CERT) --matched-leadfield $(LF) --jacobian-manifest $(JM) --data-root $(HBN)
hbn-test:  ## ~3.3 h per end point
	@for i in 0 1 2; do $(ENV) $(M).run_hbn_test $(TEST) --fits $(O)/hbn_a10_fits_v2_20261126 --shard $$i/3 --out $(O)/hbn_a10_test_v2_20261126 & done; wait
	@for it in 0300 1000; do for i in 0 1 2; do $(ENV) $(M).run_hbn_test $(TEST) --fits $(O)/hbn_a10_fits_v2_20261126/snapshots/it$$it --shard $$i/3 --out $(O)/hbn_a10_test_v2_it$${it}_20261126 & done; wait; done
	$(M).analyse_hbn_test --fits $(O)/hbn_a10_fits_v2_20261126 --tests $(O)/hbn_a10_test_v2_20261126
	$(M).analyse_stop_point --tests it300=$(O)/hbn_a10_test_v2_it0300_20261126 it1000=$(O)/hbn_a10_test_v2_it1000_20261126 \
	  end=$(O)/hbn_a10_test_v2_20261126 --out $(O)/hbn_a10_v2_stop_point_20261126
	$(M).measure_hbn_exponents --out $(O)/hbn_exponents_20261128.json

table3:
	$(PY) scripts/make_table3.py --prep $(O)/hbn_prep_20261126 \
	  --summary $(O)/hbn_a10_test_v2_20261126/summary.json --out results/table3.csv

# ---------------------------------------------------------------- supplementary analyses
supp-worked-example: error-budget  ## S5, S8, Table S4: local part minutes; prior shifts and 64 modes ~16 h
	$(M).run_worked_example_stationary --seed 203 --parts local --out $(O)/worked_example_a5_seed203_20261124
	$(M).run_worked_example_stationary --seed 203 --parts shift,modes --out $(O)/worked_example_a5_seed203_20261124

supp-profiles:  ## S8 profiles, Fig. S7 (~2.8 h)
	$(M).run_stationary_profile --seeds 203,16,177,30 --out $(O)/stationary_profile_a4_20261124

supp-second-obs:  ## S10, Table S6 (~6 min + ~45 min)
	$(M).run_stationary_second_obs --check-transient --out $(O)/stationary_second_obs_a7_20261126
	$(M).analyse_stationary_second_obs --out $(O)/stationary_second_obs_a7_summary_20261126.json

supp-original-obs:  ## S11, Table S7 (regenerates ~570 MB of factors)
	$(ENV) $(M).run_heteroscedastic_population --certificate $(CERT) --matched-leadfield $(LF) \
	  --jacobian-manifest $(JM) --out $(O)/heteroscedastic_20261114
	$(M).analyse_prior_trust --eta-form --eps-relative 3.62e-13 --out $(O)/prior_trust_a3_eps10xtotal_20261123
	$(ENV) $(M).run_per_node_saturation --certificate $(CERT) --matched-leadfield $(LF) \
	  --jacobian-manifest $(JM) --out $(O)/per_node_saturation_20261118
	$(M).analyse_per_node_eta --saturation $(O)/per_node_saturation_20261118 \
	  --precision $(O)/jacobian_precision_rev_20261114 --out $(O)/per_node_eta_20261118
	$(M).analyse_rank1_ceiling --out $(O)/hbn_rank1_ceiling_20261126
	$(M).measure_observation_stats --seeds 11-210 --out $(O)/observation_stats_20261128.json

supp-simulation:  ## S12, Tables S8-S9 (~6 min per strength)
	for g in 1.6875 33.75; do \
	  $(M).validate_stationary_vs_simulation --seeds 11,30,161 --dt-ms 0.1 --self-gain $$g \
	    --out $(O)/stationary_vs_simulation_dt0.1_g$${g}_20261128 || exit 1; done

supp-sensitivity:  ## S13: covariance validation and the sensor-permutation test (needs HBN)
	$(M).run_covariance_validation --out $(O)/covariance_validation_prep_20261126
	$(M).run_sensor_permutation_null --out $(O)/permutation_null_invariant_prep_20261126
	$(M).analyse_raise_form_counterexamples --out $(O)/raise_form_counterexamples_20261119

supp-august: $(O)/_jacobian_cache/jacobian_39df7f071992151b.npz  ## S1, Table S5, S13 region sets (earlier box; ~1 h per Jacobian; needs HBN)
	# Jacobians: primary, perisylvian and medial region sets, a random lead field, and the
	# legacy point (random lead field, drive 0, self-gain 33.75; built from the HBN recordings)
	$(ENV) $(M).run_matched_jacobian --certificate $(CERT) --leadfield $(LF) --out $(O)/matched_jacobian_20260804
	$(ENV) $(M).run_matched_jacobian --certificate $(CERT) --leadfield data/derived/matched_leadfield_perisylvian_20260804 \
	  --out $(O)/matched_jacobian_perisylvian_20260804
	$(ENV) $(M).run_matched_jacobian --certificate $(CERT) --leadfield data/derived/matched_leadfield_medial_20260804 \
	  --out $(O)/matched_jacobian_medial_20260804
	$(ENV) $(M).run_matched_jacobian --certificate $(CERT) --random-lead-field --out $(O)/random_leadfield_control_20260804
	$(ENV) $(M).run_whitened_certificate --data-root $(HBN) --out $(O)/whitened_certificate_legacy
	# S1 and Table S5
	$(M).run_invariant_certificate --manifest $(JM64) --out $(O)/invariant_certificate_20260815
	$(M).run_invariant_prior_sensitivity --manifest $(JM64) --out $(O)/invariant_prior_sensitivity_20260815
	$(M).analyse_rho_rank_stability --sweep $(O)/invariant_prior_sensitivity_20260815/invariant_prior_sensitivity.json \
	  --out $(O)/rho_rank_stability_20260819
	$(ENV) $(M).run_box_floor_probe --certificate $(CERT) --matched-leadfield $(LF) \
	  --jacobian-manifest data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \
	  --out $(O)/box_floor_probe_20260815
	$(PY) scripts/check_reparameterisation.py --out results/reparameterisation_check.json
	$(PY) scripts/make_table_s5.py --sweep $(O)/invariant_prior_sensitivity_20260815/invariant_prior_sensitivity.json \
	  --box $(O)/box_floor_probe_20260815/box_floor_probe.json \
	  --reparam results/reparameterisation_check.json --out results/table_s5.json
	# S13: region sets and subspace rotation (3.65 and 13.35 degrees)
	$(M).run_matched_certificate --certificate $(CERT) --leadfield $(LF) \
	  --manifest $(O)/matched_jacobian_20260804/matched_jacobian_manifest.json --out $(O)/matched_certificate_20260804
	$(M).run_matched_certificate --certificate $(CERT) --leadfield data/derived/matched_leadfield_perisylvian_20260804 \
	  --manifest $(O)/matched_jacobian_perisylvian_20260804/matched_jacobian_manifest.json \
	  --out $(O)/matched_certificate_perisylvian_20260804
	$(M).run_matched_certificate --certificate $(CERT) --leadfield data/derived/matched_leadfield_medial_20260804 \
	  --manifest $(O)/matched_jacobian_medial_20260804/matched_jacobian_manifest.json \
	  --out $(O)/matched_certificate_medial_20260804
	$(M).compare_label_sets --certificates \
	  primary_lobar=$(O)/matched_certificate_20260804/matched_certificate.json \
	  perisylvian=$(O)/matched_certificate_perisylvian_20260804/matched_certificate.json \
	  medial=$(O)/matched_certificate_medial_20260804/matched_certificate.json \
	  --out $(O)/label_set_comparison_20260804
	$(M).run_invariant_decompositions --out $(O)/invariant_decompositions_20260815
	$(M).decompose_subspace_rotation --out $(O)/subspace_rotation_20260804

supp-posterior:  ## optional NUTS pilot: ~3 h per chain, 12 chains
	@echo "see README.md, section 'Posterior check'"
