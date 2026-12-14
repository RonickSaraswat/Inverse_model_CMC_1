"""Tests for the ρ rank-stability analysis.

The result this backs is a *negative* one — ρ's ordering of the estimands does not
survive the declared prior range — so the thing worth pinning is that the analysis
would have reported stability had the data been stable. A test that only checks it
detects a flip cannot distinguish the statistic from a function that always says
"changed".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cmc_inverse.scripts.analyse_rho_rank_stability import (
    analyse,
    kendall_tau,
    main,
    ranks_largest_first,
    spearman,
)

NAMES = ["a", "b", "c", "d"]


def _sweep(rho_by_regime: dict[str, list[float]], kappa: float = 1.0) -> dict[str, Any]:
    return {
        "regimes": {
            key: {
                "coordinate": "raw_theta",
                "width": 0.05 * (i + 1),
                "identified_dimension": 33 + i,
                "estimands": {
                    n: {"rho_invariant": v, "kappa_lower_bound": kappa}
                    for n, v in zip(NAMES, vals)
                },
            }
            for i, (key, vals) in enumerate(rho_by_regime.items())
        }
    }


def test_kendall_tau_and_spearman_on_the_two_extremes() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])

    assert kendall_tau(x, x) == pytest.approx(1.0)
    assert kendall_tau(x, -x) == pytest.approx(-1.0)
    assert spearman(x, x) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)


def test_kendall_tau_counts_a_single_adjacent_swap() -> None:
    """Six pairs among four items; swapping one adjacent pair discords exactly one."""

    tau = kendall_tau(np.array([4.0, 3.0, 2.0, 1.0]), np.array([3.0, 4.0, 2.0, 1.0]))

    assert tau == pytest.approx((5 - 1) / 6)


def test_ranks_are_assigned_largest_first() -> None:
    assert ranks_largest_first({"a": 0.1, "b": 0.9, "c": 0.5}) == {"b": 1, "c": 2, "a": 3}


def test_a_stable_ordering_is_reported_as_stable() -> None:
    """The control. ρ moves in level but never in order, and the analysis must say so
    rather than flagging every regime it is handed."""

    sweep = _sweep(
        {
            "raw_std_0.05": [0.9, 0.7, 0.5, 0.3],
            "raw_std_0.5": [0.8, 0.6, 0.4, 0.2],
            "raw_std_5": [0.5, 0.4, 0.3, 0.1],
        }
    )

    rep = analyse(sweep, baseline="raw_std_0.05")

    assert rep["n_regimes_with_a_changed_ordering"] == 0
    assert rep["worst_kendall_tau"] == pytest.approx(1.0)
    assert all(r["n_estimands_that_changed_rank"] == 0 for r in rep["regimes"])


def test_an_inverted_ordering_is_detected_and_localised() -> None:
    sweep = _sweep(
        {
            "raw_std_0.05": [0.9, 0.7, 0.5, 0.3],
            "raw_std_50": [0.3, 0.5, 0.7, 0.9],
        }
    )

    rep = analyse(sweep, baseline="raw_std_0.05")

    assert rep["n_regimes_with_a_changed_ordering"] == 1
    assert rep["worst_kendall_tau"] == pytest.approx(-1.0)
    flipped = rep["regimes"][1]
    assert flipped["ordering_largest_rho_first"] == ["d", "c", "b", "a"]
    assert flipped["rank_changes"] == {"a": 3, "b": 1, "c": -1, "d": -3}


def test_kappa_deviation_is_carried_so_the_invariance_can_be_read_off() -> None:
    """κ near 1 everywhere is half the result: the invariant statistic is also the
    one that ranks nothing. It has to be reported, not assumed."""

    rep = analyse(
        _sweep({"raw_std_0.05": [0.9, 0.7, 0.5, 0.3]}, kappa=1.0 - 3e-7), baseline="raw_std_0.05"
    )

    assert rep["kappa_max_abs_deviation_from_one_over_all_regimes"] == pytest.approx(3e-7)


def test_an_unknown_baseline_is_refused_rather_than_defaulted() -> None:
    with pytest.raises(SystemExit):
        analyse(_sweep({"raw_std_0.05": [0.9, 0.7, 0.5, 0.3]}), baseline="nope")


def test_profile_kappa_is_optional_and_absent_cleanly(tmp_path: Path) -> None:
    """The ranking result must not need the Tier 1 artefacts, which is what makes
    it non-circular."""

    sweep = tmp_path / "sweep.json"
    sweep.write_text(
        json.dumps(
            _sweep(
                {
                    "raw_std_0.05": [0.9, 0.7, 0.5, 0.3],
                    "raw_std_50": [0.3, 0.5, 0.7, 0.9],
                }
            )
        )
    )

    assert main(["--sweep", str(sweep), "--out", str(tmp_path / "out")]) == 0

    written = json.loads((tmp_path / "out" / "rho_rank_stability.json").read_text())
    assert written["report"]["n_regimes_with_a_changed_ordering"] == 1
    assert written["report"]["regimes"][0]["rho_vs_profile_kappa_pearson"] is None
