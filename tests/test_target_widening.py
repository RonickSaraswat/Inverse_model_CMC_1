"""Checks for the same-estimand widening formulas (A6) against explicit posteriors."""

from __future__ import annotations

import numpy as np

from cmc_inverse.evaluation.target_widening import (
    alpha_star,
    kappa_alpha,
    sd_ratio_alpha,
    sd_ratio_limit,
)


def _explicit(jw: np.ndarray, u: np.ndarray, sigma: float, alpha: float) -> tuple[float, float]:
    """(kappa, posterior variance of u'z) with prior covariance I + (alpha-1) uu'."""
    p = u.size
    cov0 = np.eye(p) + (alpha - 1.0) * np.outer(u, u)
    post = np.linalg.inv(np.linalg.inv(cov0) + jw.T @ jw / sigma**2)
    v = float(u @ post @ u)
    return v / alpha, v


def test_closed_form_matches_explicit_posterior() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        jw = rng.standard_normal((25, 10)) * np.logspace(0, -5, 10)[None, :]
        u = rng.standard_normal(10)
        u /= np.linalg.norm(u)
        sigma = 10.0 ** rng.uniform(-3, 0)
        a, v1 = _explicit(jw, u, sigma, 1.0)
        for alpha in (0.1, 2.0, 8.4, 1e3):
            k, v = _explicit(jw, u, sigma, alpha)
            assert abs(float(kappa_alpha(a, alpha)) - k) < 1e-10 * max(1.0, k)
            assert abs(float(sd_ratio_alpha(a, alpha)) - np.sqrt(v / v1)) < 1e-8
        if a < 0.999:
            ast = float(alpha_star(a, 0.05))
            assert abs(_explicit(jw, u, sigma, ast)[0] - 0.05) < 1e-9
            big = _explicit(jw, u, sigma, 1e9)[1]
            assert abs(np.sqrt(big / v1) - float(sd_ratio_limit(a))) < 1e-4 * float(
                sd_ratio_limit(a)
            )


def test_monotone_in_a_so_bounds_carry_over() -> None:
    a = np.linspace(0.01, 0.99, 99)
    for alpha in (0.5, 3.0, 50.0):
        assert np.all(np.diff(kappa_alpha(a, alpha)) > 0)
        if alpha > 1:
            assert np.all(np.diff(sd_ratio_alpha(a, alpha)) > 0)
    assert np.all(np.diff(alpha_star(a, 0.05)) > 0)
