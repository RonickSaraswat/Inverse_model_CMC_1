"""Sampler checks for the posterior-validation study (S0)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

pytest.importorskip("pyro")

from cmc_inverse.evaluation.posterior_mcmc import (  # noqa: E402
    LinearProblem,
    OutsideSupport,
    kappa,
    laplace_cov,
    run_nuts,
)


@dataclass
class _Gauss:
    """N(m, S), optionally truncated to x[0] < upper."""

    m: np.ndarray
    prec: np.ndarray
    upper: float = np.inf
    mu: np.ndarray = None  # type: ignore[assignment]
    sd: np.ndarray = None  # type: ignore[assignment]
    n_eval: int = 0
    n_outside: int = 0

    def log_density(self, params: torch.Tensor) -> torch.Tensor:
        self.n_eval += 1
        if float(params[0]) >= self.upper:
            self.n_outside += 1
            raise OutsideSupport("outside")
        d = params - torch.as_tensor(self.m)
        return -0.5 * d @ torch.as_tensor(self.prec) @ d


def test_correlated_gaussian_moments() -> None:
    s = np.array([[1.0, 0.8], [0.8, 2.0]])
    prob = _Gauss(np.array([1.0, -2.0]), np.linalg.inv(s))
    out = run_nuts(prob, np.zeros(2), np.eye(2), n_warmup=300, n_draws=2000, seed=1)
    x = out["params"]
    assert np.allclose(x.mean(axis=0), prob.m, atol=0.15)
    assert np.allclose(np.cov(x.T), s, rtol=0.2, atol=0.1)
    assert len(out["grad_evals_per_iter"]) == 2300


def test_truncation_is_respected() -> None:
    # standard normal on x < 1: mean -phi(1)/Phi(1) = -0.2876
    prob = _Gauss(np.zeros(1), np.eye(1), upper=1.0)
    out = run_nuts(
        prob, np.array([-0.5]), np.eye(1), n_warmup=300, n_draws=3000, seed=2, init_scale=0.1
    )
    x = out["params"][:, 0]
    assert x.max() < 1.0
    assert abs(x.mean() + 0.2876) < 0.08
    assert sum(out["outside_evals_per_iter"]) > 0


def test_linear_problem_exact_and_sampled() -> None:
    rng = np.random.default_rng(3)
    d, n = 5, 60
    jac = rng.standard_normal((n, d))
    sd = np.array([1.0, 0.5, 2.0, 1.0, 0.1])
    mu, ref = rng.standard_normal(d), rng.standard_normal(d)
    y0 = rng.standard_normal(n)
    truth = mu + sd * rng.standard_normal(d)
    sigma = 3.0
    y = y0 + jac @ (truth - ref) + sigma * rng.standard_normal(n)
    prob = LinearProblem(y0=y0, jac=jac, ref=ref, mu=mu, sd=sd, y=y, sigma=sigma)
    mean, cov, root = prob.exact_posterior()
    assert np.allclose(root @ root.T, cov)
    assert np.allclose(cov, np.linalg.inv(jac.T @ jac / sigma**2 + np.diag(1.0 / sd**2)))
    assert np.allclose(laplace_cov(jac, sd, sigma), cov)
    # the exact mean maximises the log density
    with torch.no_grad():
        best = float(prob.log_density(torch.as_tensor(mean)))
        for k in range(d):
            e = np.zeros(d)
            e[k] = 1e-3
            assert float(prob.log_density(torch.as_tensor(mean + e))) < best
    out = run_nuts(prob, mean, root, n_warmup=300, n_draws=3000, seed=4)
    x = out["params"]
    assert np.allclose(np.var(x, axis=0) / np.diag(cov), 1.0, atol=0.15)
    c = np.array([1.0, -1.0, 0.0, 0.5, 0.0])
    k_exact = kappa(c, cov, sd)
    k_mc = float(np.var(x @ c)) / float(np.sum((c * sd) ** 2))
    assert abs(k_mc / k_exact - 1.0) < 0.15


def test_kappa_prior_only() -> None:
    sd = np.array([1.0, 2.0])
    assert kappa(np.array([1.0, 1.0]), np.diag(sd**2), sd) == pytest.approx(1.0)
