# Results

| File | Source | Regenerate with |
|---|---|---|
| `table1.csv`, `table1.md` | rerun of the main stationary test in a fresh environment; identical to the paper's run in all 137,425 numbers | `make table1` |
| `spearman_responsive.json` | same rerun | `make spearman` |
| `floor_bound_check.json` | Proposition 3, 3,000 seeded problems | `python scripts/check_floor_bound.py` |
| `table2.csv`, `table2.md` | built from the paper's saturation analysis (`paper_reference/saturation_analysis.json`); the eight levels were not rerun for this release | `make saturation table2` (about 3 h) |
| `table3.csv`, `table3.md` | built from the paper's HBN test (`paper_reference/hbn_test_summary.json`) and PREP records; the fits were not rerun for this release | `make hbn-download hbn-prep hbn-fits hbn-test table3` (about 1.5 days) |
| `reparameterisation_check.json` | Supplementary S1, designed problem of the invariance test | `python scripts/check_reparameterisation.py` |
| `table_s5.json` | built from the prior-width sweep (rerun here; identical to the paper's run) and the paper's box-floor probe record, at the measured floor of 1e-14 | `make supp-august` |
| `paper_reference/` | summaries written by the paper's own runs, kept for comparison with a rerun | — |
