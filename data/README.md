# Data

## What is in this folder

`data/derived/` holds the small inputs every analysis starts from. All of them were
produced by scripts in this repository and can be rebuilt (see the README's command
table). None contains EEG signal.

| Folder | Made by | What it is |
|---|---|---|
| `channel_certificate_20260804/` | `build_channel_certificate` | the 16 electrodes chosen by farthest-point sampling from the 128-channel HBN montage, and the average-reference operator |
| `matched_leadfield_20260804/` | `build_matched_leadfield` | fsaverage BEM lead field for the eight primary source regions |
| `matched_leadfield_perisylvian_20260804/`, `matched_leadfield_medial_20260804/` | `build_matched_leadfield --labels …` | the two alternative region sets (Supplementary S13) |
| `matched_jacobian_20260804/`, `matched_jacobian_f64_20260813/` | `run_matched_jacobian` | manifests only: operating point and lead-field settings at seed 11 |
| `admissible_population_20261026/` | `run_admissible_population` | the 200 operating points (seeds 11–210) and their plausibility gates |

Paths inside the JSON files that start with `results_estimability/` record where the
file lived when it was made. They are provenance strings and are not read by the code.

The lead fields need MNE's fsaverage files, which `mne.datasets.fetch_fsaverage()`
downloads to `~/mne_data` on first use.

## HBN EEG (not included)

The real-data analyses (Section 3.5, Table 3, Supplementary S9, S11, S13) use 20
resting-state recordings from the mini release of HBN-EEG Release 11, downsampled to
100 Hz and converted to BDF ("R11_mini_L100_bdf"). The dataset is licensed CC-BY-SA
4.0 (its `dataset_description.json`). Cite Shirazi et al., bioRxiv
doi:10.1101/2024.10.03.615261, and Alexander et al., Sci Data 2017,
doi:10.1038/sdata.2017.181.

`scripts/download_hbn.sh` copies it from the public S3 bucket documented at
https://eeg2025.github.io/data (`s3://nmdatasets/NeurIPS25/R11_mini_L100_bdf`, no
credentials needed) to `data/hbn/R11_mini_L100_bdf/`, and checks that all 20
resting-state files arrived. The resting-state file of NDARAB678VYW in that bucket has
the same MD5 and size as the copy the paper's runs used. Without the AWS CLI, the same
set is linked from that page and from https://neuromechanist.github.io/data/hbn/.

Recordings used (16 retained after PREP): NDARAB678VYW, NDARAY977BZT, NDARAZ532KK0,
NDARCE912ZXW, NDARCM214WFE, NDARDL033XRG, NDARDT889RT9, NDAREV869CPW, NDARFN221WW5,
NDARFV289RKB, NDARGA890MKA, NDARHN206XY3, NDARHP518FUR, NDARJL292RYV, NDARKM199DXW,
NDARKW236TN7. Excluded by the PREP rules: NDARAG788YV9, NDARAM946HJE, NDARDZ794ZVP,
NDARFY623ZTE.
