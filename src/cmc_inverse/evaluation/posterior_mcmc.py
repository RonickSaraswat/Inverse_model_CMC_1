"""Exact posterior sampling for the stationary-CSD test, to check its Gaussian answer.

Plan: ``paper/PLAN_POSTERIOR_VALIDATION_20261128.md``. The test predicts each target's
posterior variance from the Jacobian at one point (a local linear-Gaussian, or Laplace,
calculation). Here the same model, likelihood and prior are sampled exactly with NUTS, so
the two can be compared.

* ``StationaryProblem``: the test's model. The log density is -inf where there is no stable
  fixed point; that is signalled by raising ``OutsideSupport``, which Pyro's NUTS treats
  as a divergent (zero-weight) state, so the truncation is respected exactly.
* ``LinearProblem``: the same with the prediction replaced by its first-order expansion. Its
  posterior is Gaussian and known in closed form, so it checks the sampler.
* ``run_nuts``: NUTS in whitened coordinates ``params = center + L w``. A linear change of
  variables with constant Jacobian leaves the posterior unchanged; it only conditions it.

Shapes: ``d = p_theta + n_noise`` parameters (152 + 36 in the paper), ``n_obs`` numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
import torch


class OutsideSupport(RuntimeError):
    """No stable fixed point: the stationary spectrum is undefined, log density is -inf."""


_REGISTERED = False


def _register_handler() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    from pyro.ops.integrator import register_exception_handler

    register_exception_handler(
        "cmc_outside_support", lambda e: isinstance(e, OutsideSupport), warn_on_overwrite=False
    )
    _REGISTERED = True


class Problem(Protocol):
    mu: np.ndarray
    sd: np.ndarray
    n_eval: int
    n_outside: int

    def log_density(self, params: torch.Tensor) -> torch.Tensor: ...


def _gaussian_terms(
    pred: torch.Tensor,
    params: torch.Tensor,
    y: np.ndarray,
    sigma: float,
    mu: np.ndarray,
    sd: np.ndarray,
) -> torch.Tensor:
    yt = torch.as_tensor(y, dtype=torch.float64)
    lik = -0.5 * torch.sum(((yt - pred) / sigma) ** 2)
    pri = -0.5 * torch.sum(((params - torch.as_tensor(mu)) / torch.as_tensor(sd)) ** 2)
    return lik + pri


@dataclass
class StationaryProblem:
    """Gaussian likelihood on the stationary cross-spectrum vector, diagonal Gaussian prior."""

    model: Any  # evaluation.stationary_csd.StationaryCSD
    mu: np.ndarray  # [d] prior mean
    sd: np.ndarray  # [d] prior SD
    y: np.ndarray  # [n_obs] data
    sigma: float  # noise SD of every number
    p_theta: int  # number of CMC parameters (the rest are noise parameters)
    x_fallback: np.ndarray | None = None  # second root-finder start (the fixed point at mu)
    n_eval: int = 0
    n_outside: int = 0
    n_solver_retry: int = 0
    n_two_stable: int = 0  # different stable fixed points from different starts
    _x_warm: np.ndarray | None = None

    def _solve(self, theta: np.ndarray, guess: np.ndarray, method: str) -> np.ndarray | None:
        """A fixed point from ``guess`` judged by its residual (as ``StationaryCSD`` does),
        or None. Leaves the model's own warm start untouched."""
        from scipy.optimize import root

        m = self.model
        th = torch.as_tensor(theta, dtype=torch.float64)
        u0 = torch.zeros(m.r, dtype=torch.float64)

        def fn(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return m.f(torch.as_tensor(x), u0, th).numpy()

        def jac(x: np.ndarray) -> np.ndarray:
            return torch.func.jacrev(m.f, argnums=0)(torch.as_tensor(x), u0, th).numpy()

        sol = root(fn, guess, jac=jac, method=method, tol=1e-13)
        x = np.asarray(sol.x, dtype=np.float64)
        resid = float(np.linalg.norm(fn(x))) / (float(np.linalg.norm(x)) + 1.0)
        return x if np.all(np.isfinite(x)) and resid <= 1e-9 else None

    def _abscissa(self, theta: np.ndarray, x: np.ndarray) -> float:
        m = self.model
        a = torch.func.jacrev(m.f, argnums=0)(
            torch.as_tensor(x),
            torch.zeros(m.r, dtype=torch.float64),
            torch.as_tensor(theta, dtype=torch.float64),
        ).numpy()
        return float(np.linalg.eigvals(a).real.max())

    def _attach(self, theta: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Stable fixed point x* and the constant A0^-1 used to attach it to the graph.

        hybr (the test's root-finder) can stall where a fixed point exists (seed 11 MAP,
        2026-11-28: hybr residual 1.2e-4, Levenberg-Marquardt 1.4e-18 from the same start), and
        a false failure would put a spurious -inf inside the support. So: hybr from the last
        stable solution, then LM from it, then hybr and LM from the operating point's x*.
        The first STABLE solution is used; an unstable one is never kept as a warm start.
        ``OutsideSupport`` only if all four find no stable fixed point."""
        starts: list[tuple[np.ndarray, str]] = []
        if self._x_warm is not None:
            starts += [(self._x_warm, "hybr"), (self._x_warm, "lm")]
        if self.x_fallback is not None:
            starts += [(self.x_fallback, "hybr"), (self.x_fallback, "lm")]
        if not starts:
            raise ValueError("StationaryProblem needs x_fallback (the fixed point at mu)")
        found = None
        for k, (guess, method) in enumerate(starts):
            x = self._solve(theta, guess, method)
            if x is not None and self._abscissa(theta, x) < 0.0:
                found = x
                if k:
                    self.n_solver_retry += 1
                break
        if found is None:
            raise OutsideSupport("no stable fixed point from any start")
        # uniqueness spot check: when a retry was needed, does the operating-point start
        # reach the same stable state?
        if k and self.x_fallback is not None and k < 2:
            alt = self._solve(theta, self.x_fallback, "lm")
            if (
                alt is not None
                and self._abscissa(theta, alt) < 0.0
                and np.abs(alt - found).max() > 1e-6 * (1.0 + np.abs(found).max())
            ):
                self.n_two_stable += 1
        self._x_warm = found
        xt = torch.as_tensor(found)
        u0 = torch.zeros(self.model.r, dtype=torch.float64)
        th = torch.as_tensor(theta, dtype=torch.float64)
        return xt, torch.linalg.inv(torch.func.jacrev(self.model.f, argnums=0)(xt, u0, th))

    def _predict_at(
        self, params: torch.Tensor, xt: torch.Tensor, a0_inv: torch.Tensor
    ) -> torch.Tensor:
        m = self.model
        return m.vector(m._csd(xt, a0_inv, params[: self.p_theta], params[self.p_theta :]))

    def predict(self, params: torch.Tensor) -> torch.Tensor:
        """Prediction, differentiable in params through the fixed point (implicit function
        theorem: one Newton step with A0 held constant, as in ``StationaryCSD``)."""
        xt, a0_inv = self._attach(params[: self.p_theta].detach().numpy())
        return self._predict_at(params, xt, a0_inv)

    def log_density(self, params: torch.Tensor) -> torch.Tensor:
        self.n_eval += 1
        try:
            pred = self.predict(params)
        except OutsideSupport:
            self.n_outside += 1
            raise
        return _gaussian_terms(pred, params, self.y, self.sigma, self.mu, self.sd)

    def jacobian(self, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Prediction [n_obs] and Jacobian [n_obs, d] at ``at`` (forward mode)."""
        p = torch.as_tensor(at, dtype=torch.float64)
        xt, a0_inv = self._attach(p[: self.p_theta].numpy())

        def fn(v: torch.Tensor) -> torch.Tensor:
            return self._predict_at(v, xt, a0_inv)

        y = fn(p).detach().numpy()
        return y, torch.func.jacfwd(fn)(p).detach().numpy()


@dataclass
class LinearProblem:
    """The prediction replaced by y0 + J (params - ref): exact Gaussian posterior."""

    y0: np.ndarray
    jac: np.ndarray  # [n_obs, d]
    ref: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    y: np.ndarray
    sigma: float
    n_eval: int = 0
    n_outside: int = 0
    _jt: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._jt = torch.as_tensor(self.jac, dtype=torch.float64)

    def log_density(self, params: torch.Tensor) -> torch.Tensor:
        self.n_eval += 1
        pred = torch.as_tensor(self.y0) + self._jt @ (params - torch.as_tensor(self.ref))
        return _gaussian_terms(pred, params, self.y, self.sigma, self.mu, self.sd)

    def exact_posterior(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean [d], covariance [d, d] and a square root R of it (cov = R R')."""
        cov, root, v, k = laplace_factor(self.jac, self.sd, self.sigma)
        jw = self.jac * self.sd[None, :]
        g = jw.T @ (self.y - self.y0) / self.sigma**2 + (self.mu - self.ref) / self.sd
        mean_w = v @ (k * (v.T @ g))
        return self.ref + self.sd * mean_w, cov, root


def laplace_factor(
    jac: np.ndarray, sd: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Newton posterior covariance (J'J/sigma^2 + diag(1/sd^2))^-1, the test's object,
    computed through the SVD of the prior-whitened Jacobian J W (W = diag(sd)), which is far
    better conditioned than the precision matrix itself. Returns (cov, root with
    cov = root root', V, k) with k_i = 1 / (1 + s_i^2 / sigma^2)."""
    jw = jac * sd[None, :]
    _, s, vt = np.linalg.svd(jw, full_matrices=True)
    d = sd.size
    s_full = np.zeros(d)
    s_full[: s.size] = s
    k = 1.0 / (1.0 + (s_full / sigma) ** 2)
    v = vt.T
    root = sd[:, None] * (v * np.sqrt(k)[None, :])
    return root @ root.T, root, v, k


def laplace_cov(jac: np.ndarray, sd: np.ndarray, sigma: float) -> np.ndarray:
    """Gauss-Newton posterior covariance; see ``laplace_factor``."""
    return laplace_factor(jac, sd, sigma)[0]


def kappa(c: np.ndarray, cov: np.ndarray, sd: np.ndarray) -> float:
    """Posterior over prior variance of the linear functional c'params."""
    return float(c @ cov @ c) / float(np.sum((c * sd) ** 2))


def find_map(
    problem: StationaryProblem, start: np.ndarray, max_iter: int = 40, tol: float = 1e-9
) -> tuple[np.ndarray, dict[str, Any]]:
    """Levenberg-Marquardt on the whitened residuals [(y - f)/sigma; (params - mu)/sd]."""
    x = np.asarray(start, dtype=np.float64).copy()

    def objective(v: np.ndarray) -> float:
        try:
            with torch.no_grad():
                f = problem.predict(torch.as_tensor(v)).numpy()
        except OutsideSupport:
            return np.inf
        return float(
            np.sum(((problem.y - f) / problem.sigma) ** 2)
            + np.sum(((v - problem.mu) / problem.sd) ** 2)
        )

    lam, obj, history = 1e-3, objective(x), []
    for it in range(max_iter):
        f, jac = problem.jacobian(x)
        r = np.concatenate([(problem.y - f) / problem.sigma, (problem.mu - x) / problem.sd])
        jw = np.vstack([jac / problem.sigma, np.diag(1.0 / problem.sd)])
        h, g = jw.T @ jw, jw.T @ r
        improved = False
        for _ in range(12):
            step = np.linalg.solve(h + lam * np.diag(np.diag(h)), g)
            new = objective(x + step)
            if new < obj:
                rel = (obj - new) / max(obj, 1.0)
                x, obj, lam, improved = x + step, new, max(lam / 3.0, 1e-9), True
                break
            lam *= 4.0
        history.append(obj)
        if not improved or rel < tol:
            break
    return x, {"objective": obj, "iterations": it + 1, "history": history}


def run_nuts(
    problem: Problem,
    center: np.ndarray,
    chol: np.ndarray,
    n_warmup: int,
    n_draws: int,
    seed: int,
    init_scale: float = 2.0,
    max_tree_depth: int = 10,
    target_accept: float = 0.8,
    progress_every: int = 0,
    full_mass: bool = False,
    w_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """One NUTS chain in whitened coordinates. Returns draws of params [n_draws, d] and
    diagnostics, including gradient evaluations per iteration (the cost measure)."""
    import pyro
    from pyro.infer import MCMC, NUTS

    _register_handler()
    pyro.set_rng_seed(seed)
    ct = torch.as_tensor(center, dtype=torch.float64)
    lt = torch.as_tensor(chol, dtype=torch.float64)

    def potential(z: dict[str, torch.Tensor]) -> torch.Tensor:
        return -problem.log_density(ct + lt @ z["w"])

    rng = np.random.default_rng(seed)
    d = center.size
    # Dispersed start, but never outside what the local Gaussian calls plausible: a start
    # far up a curved wall makes Pyro's step-size search collapse (pilot v2, 2026-11-28:
    # starts at |w| = 25 and 13 gave step size 6.5e-42 and a chain that never moved). Accept
    # the first scale whose drop in log density from the centre is within the Gaussian
    # typical set, d/2 + 3 sqrt(d/2).
    with torch.no_grad():
        lp_center = float(problem.log_density(ct))
    max_drop = d / 2.0 + 3.0 * np.sqrt(d / 2.0)
    w0, init_used, init_drop = None, None, None
    if w_init is not None:
        # a fixed start (the MAP, or the true point) for the multimodality check: no
        # typical-set condition, since the point is chosen, not drawn
        with torch.no_grad():
            init_drop = lp_center - float(problem.log_density(ct + lt @ torch.as_tensor(w_init)))
        w0, init_used = np.asarray(w_init, dtype=np.float64), "fixed"
    for scale in () if w0 is not None else (init_scale, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.0):
        if scale > init_scale:
            continue
        cand = scale * rng.standard_normal(d)
        try:
            with torch.no_grad():
                drop = lp_center - float(problem.log_density(ct + lt @ torch.as_tensor(cand)))
        except OutsideSupport:
            continue
        if drop <= max_drop:
            w0, init_used, init_drop = cand, scale, drop
            break
    if w0 is None:
        raise OutsideSupport("no initial point inside the support")

    evals: list[int] = []
    outside: list[int] = []
    import time as _time

    t_start = _time.time()

    def hook(kernel: Any, samples: Any, stage: str, i: int) -> None:
        evals.append(problem.n_eval)
        outside.append(problem.n_outside)
        k = len(evals)
        if progress_every and k % progress_every == 0:
            recent = evals[-1] - (evals[-progress_every - 1] if k > progress_every else 0)
            print(
                f"  [{stage} {k}/{n_warmup + n_draws}] {(_time.time() - t_start) / 60:.1f} min, "
                f"{recent / progress_every:.0f} gradients/iteration recently, step size "
                f"{float(kernel.step_size):.3g}",
                flush=True,
            )

    kernel = NUTS(
        potential_fn=potential,
        adapt_step_size=True,
        adapt_mass_matrix=True,
        full_mass=full_mass,
        max_tree_depth=max_tree_depth,
        target_accept_prob=target_accept,
    )
    e0, o0 = problem.n_eval, problem.n_outside
    mcmc = MCMC(
        kernel,
        num_samples=n_draws,
        warmup_steps=n_warmup,
        initial_params={"w": torch.as_tensor(w0, dtype=torch.float64)},
        hook_fn=hook,
        disable_progbar=True,
    )
    mcmc.run()
    w = mcmc.get_samples()["w"].detach().numpy()
    params = center[None, :] + w @ chol.T
    per_iter = np.diff(np.concatenate([[e0], evals]))
    out_iter = np.diff(np.concatenate([[o0], outside]))
    diag = mcmc.diagnostics()
    div = diag.get("divergences", {})
    div_idx = sorted(int(i) for v in div.values() for i in v) if isinstance(div, dict) else []
    return {
        "params": params,
        "w": w,
        "init_w_norm": float(np.linalg.norm(w0)),
        "init_scale_used": init_used,
        "init_drop_log_density": init_drop,
        "grad_evals_per_iter": per_iter.tolist(),
        "outside_evals_per_iter": out_iter.tolist(),
        # post-warm-up indices; divergences in iterations that touched the stability
        # boundary (outside_evals_per_iter[n_warmup + i] > 0) are the truncation at work
        "divergent_draw_indices": div_idx,
        "step_size": float(kernel.step_size),
        "n_warmup": n_warmup,
        "n_draws": n_draws,
    }


def functional_draws(
    params: np.ndarray,
    p_theta: int,
    n_regions: int,
    funcs: dict[str, Callable[[np.ndarray], float]],
) -> dict[str, np.ndarray]:
    """Evaluate each nonlinear target on every draw: {name: [n_draws]}."""
    return {
        name: np.array([f(row[:p_theta].reshape(n_regions, -1)) for row in params])
        for name, f in funcs.items()
    }
