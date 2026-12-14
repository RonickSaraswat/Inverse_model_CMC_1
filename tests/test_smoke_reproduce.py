"""Smoke test: seed 11 of the paper's main run, recomputed and compared number by number.

``tests/data/paper_stationary_a3_seed_00011.json`` is the record the paper's Table 1 uses
for seed 11 (neural-to-noise 10, error budget 8.14e-13 x ||J W||_F). The run takes about
10 seconds. Run from the repository root.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "data" / "paper_stationary_a3_seed_00011.json"
POPULATION = ROOT / "data" / "derived" / "admissible_population_20261026"
IGNORED = ("seconds",)


def _numbers(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if k not in IGNORED:
                yield from _numbers(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _numbers(v, f"{path}[{i}]")
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield path, float(node)


@pytest.mark.skipif(not POPULATION.is_dir(), reason="needs data/derived")
def test_seed_11_matches_the_paper_record(tmp_path, monkeypatch) -> None:
    from cmc_inverse.scripts import run_stationary_test

    monkeypatch.chdir(ROOT)
    run_stationary_test.main(
        [
            "--population",
            str(POPULATION),
            "--seeds",
            "11",
            "--neural-to-noise",
            "10",
            "--eps-relative",
            "8.14e-13",
            "--out",
            str(tmp_path),
        ]
    )
    new = json.loads((tmp_path / "seeds" / "seed_00011.json").read_text())
    ref = json.loads(REFERENCE.read_text())
    new_numbers = dict(_numbers(new))
    compared = 0
    for path, value in _numbers(ref):
        assert path in new_numbers, path
        other = new_numbers[path]
        assert other == value or (math.isnan(other) and math.isnan(value)), (path, value, other)
        compared += 1
    assert compared > 800
    for key in ("log_gain_ratio", "log_effective_drive_ratio"):
        assert new["rows"][key]["data_only_lower"] >= 1.0 - 1e-10
