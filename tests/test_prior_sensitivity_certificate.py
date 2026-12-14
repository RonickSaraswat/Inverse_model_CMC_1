from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.cmc.node_torch import N_PARAMS, PARAM_SAMPLING, THETA_PRIOR_STD
from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
from cmc_inverse.scripts.run_prior_sensitivity_certificate import (
    pinned_parameter_slots,
    prior_precision_with_gain_std,
    spearman,
)


def test_pinned_slots_are_derived_from_the_sampling_declaration() -> None:
    """Not hardcoded: widening PARAM_SAMPLING must change what counts as pinned."""

    pinned = pinned_parameter_slots()

    assert pinned == [i for i, (lo, hi) in enumerate(PARAM_SAMPLING) if lo == hi]
    # The four parameters the simulator actually draws must not be in the list.
    assert set(pinned).isdisjoint({0, 1, 2, 3})
    # g0..g8 and s0..s5 are all pinned in the current declaration.
    assert set(pinned) == set(range(4, N_PARAMS))


def test_gain_std_override_touches_only_the_pinned_slots() -> None:
    n_regions = 3
    published = local_theta_prior_precision_diag(n_regions)

    override = prior_precision_with_gain_std(n_regions=n_regions, gain_std=0.5)

    assert override.shape == published.shape
    per_region = override[:N_PARAMS]
    sampled = [i for i in range(N_PARAMS) if i not in pinned_parameter_slots()]
    np.testing.assert_allclose(per_region[sampled], published[:N_PARAMS][sampled], rtol=1e-12)
    np.testing.assert_allclose(per_region[pinned_parameter_slots()], 1.0 / 0.5**2, rtol=1e-12)
    # Untouched slots are bit-identical to the published prior, not merely close.
    np.testing.assert_array_equal(per_region[sampled], published[:N_PARAMS][sampled])
    # Tiled identically across regions.
    np.testing.assert_allclose(override, np.tile(per_region, n_regions), rtol=1e-12)


def test_the_floor_value_reproduces_the_published_prior_exactly() -> None:
    """0.05 is the std_floor, so it must be a no-op on the published prior.

    This is what makes the sweep's first column a reproduction check rather than
    a separate calculation.
    """

    published = local_theta_prior_precision_diag(2)

    at_floor = prior_precision_with_gain_std(n_regions=2, gain_std=0.05)

    # The published precision is exp(-2*log(std)) with the log in float32; the
    # override is 1/std**2 in float64. They agree to float32 round-trip, ~7e-8,
    # which is immaterial for kappa. The real reproduction guarantee is the
    # rho_A check the script asserts against the published values.
    np.testing.assert_allclose(at_floor, published, rtol=1e-6)
    std = THETA_PRIOR_STD.detach().cpu().numpy()
    np.testing.assert_allclose(std[pinned_parameter_slots()], 0.05, rtol=1e-6)


def test_certificate_report_default_prior_matches_an_explicit_one() -> None:
    """Injecting the default prior must change nothing.

    If it did, every regime in the sweep would be incomparable with the
    published numbers.
    """

    from cmc_inverse.scripts.run_whitened_certificate import certificate_report

    rng = np.random.default_rng(0)
    n_regions = 2
    p = n_regions * N_PARAMS
    root = rng.normal(size=(4 * p, p))
    fisher = root.T @ root
    theta_raw = rng.normal(size=(n_regions, N_PARAMS)) * 0.1

    default = certificate_report(
        fisher, theta_raw=theta_raw, n_regions=n_regions, kappa_star=0.05, rcond=1e-8
    )
    explicit = certificate_report(
        fisher,
        theta_raw=theta_raw,
        n_regions=n_regions,
        kappa_star=0.05,
        rcond=1e-8,
        prior_raw=local_theta_prior_precision_diag(n_regions),
    )

    assert default["n_identified_A_log"] == explicit["n_identified_A_log"]
    for a, b in zip(default["rows"], explicit["rows"], strict=True):
        assert a["estimand"] == b["estimand"]
        assert a["A_rho_log"] == pytest.approx(b["A_rho_log"], rel=1e-12)
        assert a["kappa_target"] == pytest.approx(b["kappa_target"], rel=1e-12)


def test_certificate_report_rejects_a_malformed_prior() -> None:
    from cmc_inverse.scripts.run_whitened_certificate import certificate_report

    rng = np.random.default_rng(1)
    n_regions = 2
    p = n_regions * N_PARAMS
    root = rng.normal(size=(4 * p, p))
    fisher = root.T @ root
    theta_raw = rng.normal(size=(n_regions, N_PARAMS)) * 0.1
    good = local_theta_prior_precision_diag(n_regions)

    with pytest.raises(ValueError, match="must have shape"):
        certificate_report(
            fisher,
            theta_raw=theta_raw,
            n_regions=n_regions,
            kappa_star=0.05,
            rcond=1e-8,
            prior_raw=good[:-1],
        )
    bad = good.copy()
    bad[0] = -1.0
    with pytest.raises(ValueError, match="finite and strictly positive"):
        certificate_report(
            fisher,
            theta_raw=theta_raw,
            n_regions=n_regions,
            kappa_star=0.05,
            rcond=1e-8,
            prior_raw=bad,
        )


def test_spearman_matches_hand_computed_cases() -> None:
    assert spearman([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert spearman([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == pytest.approx(-1.0)
    # Monotone but non-linear: rank correlation is still exactly 1.
    assert spearman([1.0, 2.0, 3.0, 4.0], [1.0, 4.0, 9.0, 1e6]) == pytest.approx(1.0)
    # One transposition out of four: 1 - 6*2/(4*15) = 0.8
    assert spearman([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 3.0]) == pytest.approx(0.8)


def test_spearman_averages_ties_rather_than_breaking_them_arbitrarily() -> None:
    """Two estimands can share a prior width; the ranking must not depend on order."""

    forward = spearman([1.0, 1.0, 2.0], [5.0, 7.0, 9.0])
    reversed_input = spearman([1.0, 1.0, 2.0], [7.0, 5.0, 9.0])

    assert forward == pytest.approx(reversed_input)
    assert np.isfinite(forward)


def test_spearman_is_nan_when_a_series_is_constant() -> None:
    """No ranking information; report it rather than dividing by zero."""

    assert np.isnan(spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
