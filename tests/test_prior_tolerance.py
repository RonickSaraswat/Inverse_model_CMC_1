"""Checks for the two-sided gamma* bracket (A2)."""

from __future__ import annotations

import numpy as np

from cmc_inverse.evaluation.prior_tolerance import (
    gamma_star_interval,
    kappa_gamma_rows,
)


def _explicit_kappa(jw: np.ndarray, u: np.ndarray, sigma: float, gamma: float) -> float:
    """Posterior / prior variance of u'z with prior precision uu' + (I - uu')/gamma."""
    p = u.size
    prec0 = np.outer(u, u) + (np.eye(p) - np.outer(u, u)) / gamma
    cov0 = np.linalg.inv(prec0)
    post = np.linalg.inv(prec0 + jw.T @ jw / sigma**2)
    return float(u @ post @ u / (u @ cov0 @ u))


def test_clipping_at_zero_is_not_a_loewner_bound() -> None:
    """Why s2_lower_loewner and eta_bounds keep negative entries instead of clipping."""
    c = np.sqrt(1.9)
    f = np.array([[2.0, c], [c, 1.0]])
    low = np.diag([1.0, -1.0])
    assert np.linalg.eigvalsh(f - low).min() > 0.0 and np.linalg.eigvalsh(f).min() > 0.0
    clipped = np.diag([1.0, 0.0])
    gap = np.linalg.inv(np.eye(2) + f) - np.linalg.inv(np.eye(2) + clipped)
    assert np.linalg.eigvalsh(gap).max() > 0.0  # some target's true kappa exceeds it


def test_eta_bounds_bracket_true_kappa_under_perturbation() -> None:
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds

    for seed in range(30):
        jw, u, sigma = _problem(seed)
        _, s, vt = np.linalg.svd(jw, full_matrices=False)
        eps = 1e-3 * s[0]
        b = eta_bounds(vt @ u, s, sigma, eps, 1.0)
        rng = np.random.default_rng(seed)
        for _ in range(10):
            d = rng.standard_normal(jw.shape)
            d *= eps / np.linalg.norm(d, 2)
            post = np.linalg.inv(np.eye(u.size) + (jw + d).T @ (jw + d) / sigma**2)
            k = float(u @ post @ u)
            assert b["full_prior_lower"] <= k * (1 + 1e-9)
            assert k <= b["full_prior_upper"] * (1 + 1e-9)


def test_fast_interval_matches_eta_bounds() -> None:
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds
    from cmc_inverse.scripts.run_error_budget_audit import fast_interval

    for seed in range(20):
        jw, u, sigma = _problem(seed)
        _, s, vt = np.linalg.svd(jw, full_matrices=False)
        for eps in (0.0, 1e-8 * s[0], 1e-3 * s[0]):
            w = vt @ u * 3.0
            a, b = eta_bounds(w, s, sigma, eps, 9.0), fast_interval(w, s, sigma, eps, 9.0)
            for k, v in b.items():
                assert abs(a[k] - v) <= 1e-12 * max(1.0, abs(v)), (seed, eps, k)


def _problem(seed: int, n: int = 30, p: int = 12) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    jw = rng.standard_normal((n, p)) * np.logspace(0, -6, p)[None, :]
    u = rng.standard_normal(p)
    return jw, u / np.linalg.norm(u), 1e-2


def test_formula_matches_explicit_posterior() -> None:
    for seed in range(5):
        jw, u, sigma = _problem(seed)
        _, s, vt = np.linalg.svd(jw, full_matrices=False)
        for g in (1e-6, 1e-2, 1.0, 1e3):
            k = float(kappa_gamma_rows(vt @ u, (s**2)[None, :], sigma, g)[0])
            assert abs(k - _explicit_kappa(jw, u, sigma, g)) < 1e-9


def test_bracket_contains_true_gamma_star_and_is_monotone() -> None:
    hits = 0
    for seed in range(40):
        jw, u, sigma = _problem(seed)
        _, s, vt = np.linalg.svd(jw, full_matrices=False)
        w = vt @ u
        eps = 1e-3 * s[0]
        out = gamma_star_interval(w, s, sigma, eps, 0.05)
        assert out["gamma_star_lower"] <= out["gamma_star_upper"]
        assert out["kappa_at_1_lower"] <= out["kappa_at_1_upper"]
        g_true = gamma_star_interval(w, s, sigma, 0.0, 0.05)
        assert (
            abs(
                np.log10(max(g_true["gamma_star_lower"], 1e-300))
                - np.log10(max(g_true["gamma_star_upper"], 1e-300))
            )
            < 1e-7
        )
        gl, gu, gt = out["gamma_star_lower"], out["gamma_star_upper"], g_true["gamma_star_lower"]
        assert gl <= gt * (1 + 1e-7) and gt <= gu * (1 + 1e-7)
        # perturbed Jacobians within the budget keep gamma* inside the bracket
        rng = np.random.default_rng(1000 + seed)
        for _ in range(5):
            d = rng.standard_normal(jw.shape)
            d *= eps / np.linalg.norm(d, 2)
            _, sp, vtp = np.linalg.svd(jw + d, full_matrices=False)
            gp = gamma_star_interval(vtp @ u, sp, sigma, 0.0, 0.05)["gamma_star_lower"]
            assert gl <= gp * (1 + 1e-7) and gp <= gu * (1 + 1e-7)
        if 0.0 < gl < gu < np.inf:
            hits += 1
    assert hits > 0  # at least some problems exercise a non-trivial bracket
