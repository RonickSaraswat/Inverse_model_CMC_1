"""The prior-trust curve and the standalone bound must be the same bound.

``analyse_prior_trust`` computes a lower bound on kappa at every gamma, and
``analyse_eta_bounds`` computes one at the declared prior and with no prior on the
other directions. They are separate implementations of the same Young/eta
substitution, reached by different algebra: the curve goes through Sherman-Morrison
on a diagonal-plus-rank-one prior precision, the standalone bound through a direct
sum. If they disagree, one of them is wrong, and the manuscript quotes both.

This also guards the thing that actually went wrong: ``analyse_prior_trust`` used to
raise every computed singular value by eps while keeping the computed singular
vectors, which the manuscript's own methods section refutes as not a bound.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds
from cmc_inverse.scripts.analyse_prior_trust import (
    ETA_GRID,
    kappa_lower_curve,
    target_only_lower,
)

FACTORS = Path("outputs/heteroscedastic_20261114/factors")
EPS_RELATIVE = 7.70e-15
MAX_DRAWS = 8


def _draws() -> list[Path]:
    if not FACTORS.is_dir():
        return []
    return sorted(FACTORS.glob("seed_*.npz"))[:MAX_DRAWS]


@pytest.mark.skipif(not _draws(), reason="heteroscedastic factors are gitignored")
def test_curve_and_standalone_bounds_agree() -> None:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
    worst_full, worst_target = 0.0, 0.0
    for npz in _draws():
        f = np.load(npz)
        root, theta = f["root"], f["theta_raw"]
        sigma = float(f["signal_std"]) / float(f["snr"])
        # R_iso factors the ALREADY whitened Jacobian, so the stored root divides out
        jw = (f["R_iso"] * (1.0 / root)[None, :]) * root[None, :]
        _, s, vt = np.linalg.svd(jw, full_matrices=False)
        eps = EPS_RELATIVE * float(np.linalg.norm(jw, "fro"))
        for name, fn in EI_ESTIMANDS.items():
            if name.startswith("log_tau"):
                continue
            cw = fn.raw_gradient(theta) * root
            ref = eta_bounds(vt @ cw, s, sigma, eps, float(cw @ cw))
            unit = vt @ (cw / np.linalg.norm(cw))
            got_full = float(kappa_lower_curve(unit, s, sigma, np.array([1.0]), eps, True)[0])
            got_target = target_only_lower(unit, s, sigma, eps, True)
            worst_full = max(worst_full, abs(got_full - ref["full_prior_lower"]))
            worst_target = max(worst_target, abs(got_target - ref["target_only_lower"]))
    assert worst_full < 1e-12, worst_full
    assert worst_target < 1e-12, worst_target


@pytest.mark.skipif(not _draws(), reason="heteroscedastic factors are gitignored")
def test_eta_form_is_at_or_below_the_raise_form() -> None:
    """The raise form is not a bound, and on these operating points it sits above.

    Section~bracket of the manuscript asserts exactly this, so it is worth holding
    the two apart in a test: if the eta form ever came out larger, the substitution
    or the grid would be wrong.
    """
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
    grid = np.array([1e-4, 1.0, 1e4])
    for npz in _draws()[:3]:
        f = np.load(npz)
        root, theta = f["root"], f["theta_raw"]
        sigma = float(f["signal_std"]) / float(f["snr"])
        jw = (f["R_iso"] * (1.0 / root)[None, :]) * root[None, :]
        _, s, vt = np.linalg.svd(jw, full_matrices=False)
        eps = EPS_RELATIVE * float(np.linalg.norm(jw, "fro"))
        for name, fn in EI_ESTIMANDS.items():
            if name.startswith("log_tau"):
                continue
            cw = fn.raw_gradient(theta) * root
            unit = vt @ (cw / np.linalg.norm(cw))
            eta = kappa_lower_curve(unit, s, sigma, grid, eps, True)
            raise_form = kappa_lower_curve(unit, s, sigma, grid, eps, False)
            assert np.all(eta <= raise_form + 1e-15), (name, eta, raise_form)


def test_eta_grid_matches_the_standalone_script() -> None:
    """One grid, so the two pipelines cannot drift apart silently."""
    from cmc_inverse.scripts.analyse_eta_bounds import ETA_GRID as REFERENCE

    assert np.array_equal(ETA_GRID, REFERENCE)
