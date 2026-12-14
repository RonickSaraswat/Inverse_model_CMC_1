"""B3 Laplace/MAP math: analytic linear-Gaussian anchor and Gauss-Newton fitters.

This module is intentionally numpy-only at import time. The Torch Gauss-Newton
fitter imports torch lazily inside the function so the analytic anchor and the
linear-Gaussian closed form can be tested without a torch install.

The B3 posterior precision is always ``J.T @ J / noise_std**2 + prior_precision``
(Gauss-Newton data term + Gaussian prior precision). The full residual Hessian is
never used because its second-order term can be indefinite and would break the
PSD Laplace comparison. ``pinv(F)`` is never used as a posterior covariance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Callable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class GaussianPrior:
    mean: Array
    precision: Array


@dataclass(frozen=True)
class LinearGaussianPosterior:
    posterior_mean: Array
    posterior_covariance: Array
    posterior_precision: Array


@dataclass(frozen=True)
class LaplaceMapResult:
    theta_map: Array
    posterior_precision: Array
    posterior_covariance: Array
    objective_initial: float
    objective_final: float
    gradient_norm: float
    n_iter: int
    converged: bool


@dataclass(frozen=True)
class ContrastGaussianSummary:
    prior_mean: float
    posterior_mean: float
    truth: float
    prior_sd: float
    posterior_sd: float
    contraction_ratio: float
    truth_z_score: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _as_vector(value: Array, *, name: str) -> Array:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_square(value: Array, *, name: str, n: int | None = None) -> Array:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got {arr.shape}")
    if n is not None and arr.shape != (n, n):
        raise ValueError(f"{name} must have shape {(n, n)}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return 0.5 * (arr + arr.T)


def _solve_spd(precision: Array, rhs: Array) -> Array:
    try:
        return np.linalg.solve(precision, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(precision, rhs, rcond=None)[0]


def _inverse_spd(precision: Array) -> Array:
    eye = np.eye(precision.shape[0], dtype=np.float64)
    return _solve_spd(precision, eye)


def linear_gaussian_closed_form(
    *,
    design: Array,
    y: Array,
    noise_std: float,
    prior: GaussianPrior,
) -> LinearGaussianPosterior:
    a = np.asarray(design, dtype=np.float64)
    obs = _as_vector(y, name="y")
    prior_mean = _as_vector(prior.mean, name="prior.mean")
    prior_precision = _as_square(
        prior.precision,
        name="prior.precision",
        n=prior_mean.size,
    )
    if a.ndim != 2 or a.shape[1] != prior_mean.size or a.shape[0] != obs.size:
        raise ValueError(
            "design must have shape [n_observations, n_parameters] matching y and prior"
        )
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError(f"noise_std must be finite and positive, got {noise_std}")
    data_precision = (a.T @ a) / float(noise_std**2)
    posterior_precision = 0.5 * (
        data_precision + prior_precision + data_precision.T + prior_precision.T
    )
    rhs = (a.T @ obs) / float(noise_std**2) + prior_precision @ prior_mean
    posterior_mean = _solve_spd(posterior_precision, rhs)
    posterior_covariance = _inverse_spd(posterior_precision)
    return LinearGaussianPosterior(
        posterior_mean=posterior_mean,
        posterior_covariance=0.5 * (posterior_covariance + posterior_covariance.T),
        posterior_precision=posterior_precision,
    )


def gauss_newton_precision(
    *,
    jacobian: Array,
    noise_std: float,
    prior_precision: Array,
) -> Array:
    j = np.asarray(jacobian, dtype=np.float64)
    if j.ndim != 2:
        raise ValueError(f"jacobian must be 2-D, got {j.shape}")
    prior_p = _as_square(prior_precision, name="prior_precision", n=j.shape[1])
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError(f"noise_std must be finite and positive, got {noise_std}")
    data_precision = (j.T @ j) / float(noise_std**2)
    return 0.5 * (data_precision + prior_p + data_precision.T + prior_p.T)


def negative_log_posterior_gradient(
    *,
    theta: Array,
    prediction: Array,
    jacobian: Array,
    y: Array,
    noise_std: float,
    prior: GaussianPrior,
) -> Array:
    th = _as_vector(theta, name="theta")
    pred = _as_vector(prediction, name="prediction")
    obs = _as_vector(y, name="y")
    j = np.asarray(jacobian, dtype=np.float64)
    prior_mean = _as_vector(prior.mean, name="prior.mean")
    prior_precision = _as_square(prior.precision, name="prior.precision", n=th.size)
    if pred.shape != obs.shape or j.shape != (obs.size, th.size):
        raise ValueError("prediction, jacobian, y, and theta shapes are inconsistent")
    residual = pred - obs
    return (j.T @ residual) / float(noise_std**2) + prior_precision @ (th - prior_mean)


def fit_gauss_newton_map_numpy(
    *,
    predict: Callable[[Array], Array],
    jacobian: Callable[[Array], Array],
    y: Array,
    noise_std: float,
    prior: GaussianPrior,
    initial_theta: Array,
    max_iter: int = 100,
    gradient_tol: float = 1e-8,
) -> LaplaceMapResult:
    theta = _as_vector(initial_theta, name="initial_theta").copy()
    obs = _as_vector(y, name="y")
    prior_mean = _as_vector(prior.mean, name="prior.mean")
    prior_precision = _as_square(prior.precision, name="prior.precision", n=theta.size)
    if prior_mean.shape != theta.shape:
        raise ValueError("prior mean and initial theta shapes differ")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError(f"noise_std must be finite and positive, got {noise_std}")

    def objective(th: Array) -> float:
        residual = _as_vector(predict(th), name="prediction") - obs
        delta = th - prior_mean
        return float(
            0.5 * np.dot(residual, residual) / float(noise_std**2)
            + 0.5 * delta @ (prior_precision @ delta)
        )

    objective_initial = objective(theta)
    converged = False
    last_grad_norm = float("inf")
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        pred = _as_vector(predict(theta), name="prediction")
        j = np.asarray(jacobian(theta), dtype=np.float64)
        grad = negative_log_posterior_gradient(
            theta=theta,
            prediction=pred,
            jacobian=j,
            y=obs,
            noise_std=noise_std,
            prior=prior,
        )
        last_grad_norm = float(np.linalg.norm(grad))
        if last_grad_norm <= gradient_tol:
            converged = True
            break
        precision = gauss_newton_precision(
            jacobian=j,
            noise_std=noise_std,
            prior_precision=prior_precision,
        )
        step = _solve_spd(precision, grad)
        candidate = theta - step
        old_obj = objective(theta)
        step_scale = 1.0
        accepted = False
        for _ in range(30):
            trial = theta - step_scale * step
            if objective(trial) <= old_obj:
                candidate = trial
                accepted = True
                break
            step_scale *= 0.5
        theta = candidate
        if not accepted:
            break

    final_j = np.asarray(jacobian(theta), dtype=np.float64)
    posterior_precision = gauss_newton_precision(
        jacobian=final_j,
        noise_std=noise_std,
        prior_precision=prior_precision,
    )
    posterior_covariance = _inverse_spd(posterior_precision)
    posterior_covariance = 0.5 * (posterior_covariance + posterior_covariance.T)
    objective_final = objective(theta)
    if not converged:
        final_grad = negative_log_posterior_gradient(
            theta=theta,
            prediction=_as_vector(predict(theta), name="prediction"),
            jacobian=final_j,
            y=obs,
            noise_std=noise_std,
            prior=prior,
        )
        last_grad_norm = float(np.linalg.norm(final_grad))
        converged = last_grad_norm <= gradient_tol
    return LaplaceMapResult(
        theta_map=theta,
        posterior_precision=posterior_precision,
        posterior_covariance=posterior_covariance,
        objective_initial=objective_initial,
        objective_final=objective_final,
        gradient_norm=last_grad_norm,
        n_iter=n_iter,
        converged=converged,
    )


def contrast_gaussian_summary(
    *,
    contrast: Array,
    prior_mean: Array,
    prior_covariance: Array,
    posterior_mean: Array,
    posterior_covariance: Array,
    truth: Array,
) -> ContrastGaussianSummary:
    c = _as_vector(contrast, name="contrast")
    prior_m = _as_vector(prior_mean, name="prior_mean")
    post_m = _as_vector(posterior_mean, name="posterior_mean")
    true_v = _as_vector(truth, name="truth")
    prior_cov = _as_square(prior_covariance, name="prior_covariance", n=c.size)
    post_cov = _as_square(posterior_covariance, name="posterior_covariance", n=c.size)
    if prior_m.shape != c.shape or post_m.shape != c.shape or true_v.shape != c.shape:
        raise ValueError("contrast, means, and truth must share shape")
    prior_var = max(float(c @ (prior_cov @ c)), 0.0)
    post_var = max(float(c @ (post_cov @ c)), 0.0)
    prior_sd = float(np.sqrt(prior_var))
    post_sd = float(np.sqrt(post_var))
    prior_scalar = float(c @ prior_m)
    post_scalar = float(c @ post_m)
    truth_scalar = float(c @ true_v)
    return ContrastGaussianSummary(
        prior_mean=prior_scalar,
        posterior_mean=post_scalar,
        truth=truth_scalar,
        prior_sd=prior_sd,
        posterior_sd=post_sd,
        contraction_ratio=post_var / max(prior_var, 1e-300),
        truth_z_score=(truth_scalar - post_scalar) / max(post_sd, 1e-300),
    )


# Terminal states of the Gauss-Newton loop. Only the first two are convergence;
# the rest are failures that must survive into the artifact under their own name
# rather than being folded into a single ``converged=False``.
MAP_STATUS_NEWTON_DECREMENT = "converged_newton_decrement"
MAP_STATUS_GRADIENT_NORM = "converged_gradient_norm"
MAP_STATUS_OBJECTIVE_PLATEAU = "stalled_objective_plateau"
MAP_STATUS_LINE_SEARCH = "stalled_line_search"
MAP_STATUS_MAX_ITER = "max_iter_exhausted"
_MAP_CONVERGED_STATUSES = frozenset({MAP_STATUS_NEWTON_DECREMENT, MAP_STATUS_GRADIENT_NORM})


class PriorRegime(StrEnum):
    MATCHED_SIMULATOR = "matched_simulator"
    TIGHT_DCM_REALISTIC = "tight_dcm_realistic"


@dataclass(frozen=True)
class LocalThetaPrior:
    mean: Array
    std: Array
    precision: Array
    regime: str
    source: str
    scale: float


def build_local_theta_prior(
    *,
    n_regions: int,
    regime: PriorRegime,
    tight_scale: float,
    tight_source: str | None = None,
    tight_std_override: Array | None = None,
) -> LocalThetaPrior:
    from cmc_inverse.cmc.node_torch import THETA_PRIOR_MEAN, THETA_PRIOR_STD

    if n_regions <= 0:
        raise ValueError("n_regions must be positive")
    if not np.isfinite(tight_scale) or tight_scale <= 0.0:
        raise ValueError("tight_scale must be finite and positive")
    mean = THETA_PRIOR_MEAN.detach().cpu().numpy().astype(np.float64)
    std = THETA_PRIOR_STD.detach().cpu().numpy().astype(np.float64)
    source = "simulator_raw_theta_moments"
    scale = 1.0
    if regime == PriorRegime.TIGHT_DCM_REALISTIC:
        if tight_std_override is None:
            std = std * float(tight_scale)
        else:
            override = np.asarray(tight_std_override, dtype=np.float64)
            if override.shape != std.shape:
                raise ValueError(
                    f"tight_std_override must have shape {std.shape}, got {override.shape}"
                )
            if not np.all(np.isfinite(override)) or np.any(override <= 0.0):
                raise ValueError("tight_std_override must be finite and positive")
            std = override
        source = (
            "dcm_realistic_placeholder_requires_source_before_manuscript"
            if tight_source is None
            else str(tight_source).strip()
        )
        if not source:
            raise ValueError("tight_source must be non-empty when provided")
        scale = float(tight_scale)
    elif regime != PriorRegime.MATCHED_SIMULATOR:
        raise ValueError(f"unknown prior regime {regime!r}")
    full_mean = np.tile(mean, int(n_regions))
    full_std = np.tile(std, int(n_regions))
    precision = np.diag(1.0 / np.square(full_std))
    return LocalThetaPrior(
        mean=full_mean,
        std=full_std,
        precision=precision,
        regime=str(regime),
        source=source,
        scale=scale,
    )
