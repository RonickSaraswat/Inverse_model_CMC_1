# Saturation-experiment protocol

`PROTOCOL_SATURATION_20261127.md` and `sat_protocol_hash_20261127.txt` are copied
byte for byte from commit `aa0d43f` of the original project repository
(github.com/RonickSaraswat/certified-ei-cmc-eeg). That commit added four files: the
protocol, its runbook, the hash file and `hbn_exponents_20261128.json`.

Commit `aa0d43f` holds the protocol text and the SHA-256 of the two analysis
scripts. It does not hold the scripts themselves. Both scripts are included here
unchanged, so their hashes can be checked against the last entries of the hash file:

| File | SHA-256 |
|---|---|
| `protocol/PROTOCOL_SATURATION_20261127.md` | `3e91a09c6596756786bae7347be76200be92f119fa9d0f43ad47e753bcadbdab` |
| `src/cmc_inverse/scripts/analyse_saturation_experiment.py` | `8e8ba5236265d1ec6060f6d7ad9b6220dafb2a25ed956857e6e9544baad9e003` |
| `src/cmc_inverse/scripts/run_stationary_test.py` | `b6eed6d9541b995b6df3bcb893131edae751381400c410391b3fff348bf803a3` |

Check them with:

    shasum -a 256 protocol/PROTOCOL_SATURATION_20261127.md \
      src/cmc_inverse/scripts/analyse_saturation_experiment.py \
      src/cmc_inverse/scripts/run_stationary_test.py

These two scripts are excluded from formatting and linting (see `pyproject.toml`) so
the hashes stay valid. Because they still name the original `results_estimability/`
directory, `cmc_inverse.utils.paths.resolve_input` maps those paths to `data/derived/`
or `outputs/`; pass `--population data/derived/admissible_population_20261026`
explicitly to `run_stationary_test`.

The original hash file gained one more line after the runs (a results section
appended to the protocol, protocol SHA-256 `23a3574a…`). That later version of the
protocol is not included; the file here is the one recorded at `aa0d43f`.
