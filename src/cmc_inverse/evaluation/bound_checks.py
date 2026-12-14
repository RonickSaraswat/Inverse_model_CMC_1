"""Executable checks of Eqs. (4), (6) and the Weyl-raise lower bound in the manuscript.

All work is in prior-whitened coordinates: J is the whitened Jacobian (m x p), c the whitened
estimand gradient, sigma the noise SD. float64 throughout; seeds fixed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

Arr = NDArray[np.float64]


def kappa_target_only(J: Arr, c: Arr, sigma: float) -> float:
    """Eq. (3) directly: c^T (F + c c^T / nu)^+ c / nu, with F = J^T J / sigma^2."""
    nu = float(c @ c)
    A = J.T @ J / sigma**2 + np.outer(c, c) / nu
    return float(c @ np.linalg.pinv(A, rcond=1e-14) @ c) / nu


def kappa_eq4(s: Arr, w: Arr, sigma: float, nu: float) -> float:
    """Eq. (4): g/(1+g), g = sigma^2/nu * sum w_i^2 / s_i^2."""
    g = sigma**2 / nu * float(np.sum(w**2 / s**2))
    return g / (1.0 + g)


def kappa_gamma_direct(J: Arr, c: Arr, sigma: float, gamma: float) -> float:
    """Posterior/prior variance of u = c/|c| under precision uu^T + gamma^-1 (I - uu^T)."""
    p = c.size
    u = c / np.linalg.norm(c)
    P = np.outer(u, u) + (np.eye(p) - np.outer(u, u)) / gamma
    return float(u @ np.linalg.solve(J.T @ J / sigma**2 + P, u))


def kappa_gamma_eq6(s: Arr, w: Arr, sigma: float, gamma: float) -> float:
    """Eq. (6), with w = V^T u (unit u) and x_i = gamma s_i^2 / sigma^2."""
    x = gamma * s**2 / sigma**2
    A = gamma * float(np.sum(w**2 / (1.0 + x)))
    B = float(np.sum(w**2 * x / (1.0 + x)))
    return A / (A + B)


def sloppy_jacobian(rng: np.random.Generator, m: int, p: int, decades: float) -> Arr:
    """Random Jacobian whose singular values are log-spaced over `decades` decades."""
    U, _ = np.linalg.qr(rng.standard_normal((m, p)))
    V, _ = np.linalg.qr(rng.standard_normal((p, p)))
    s = np.logspace(0.0, -decades, p)
    return (U * s) @ V.T


def check_identities(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    m, p, sigma = 60, 12, 0.3
    J = sloppy_jacobian(rng, m, p, decades=5.0)
    c = rng.standard_normal(p)
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    w = Vt @ c
    err4 = abs(kappa_target_only(J, c, sigma) - kappa_eq4(s, w, sigma, float(c @ c)))
    wu = Vt @ (c / np.linalg.norm(c))
    err6 = max(
        abs(kappa_gamma_direct(J, c, sigma, g) - kappa_gamma_eq6(s, wu, sigma, g))
        for g in (1e-4, 1e-1, 1.0, 10.0, 1e4)
    )
    print(f"Eq.(4) vs direct Eq.(3): max abs error {err4:.2e}")
    print(f"Eq.(6) vs direct posterior variance over 5 gammas: max abs error {err6:.2e}")


def weyl_raise_bound(J: Arr, c: Arr, sigma: float, eps: float) -> float:
    """Manuscript Sec. 2.6: keep computed V, raise every computed s_i by eps."""
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    return kappa_eq4(s + eps, Vt @ c, sigma, float(c @ c))


def rigorous_bound(J: Arr, c: Arr, sigma: float, eps: float) -> float:
    """Valid for any ||Delta||_2 <= eps: (J+D)^T(J+D) <= (1+eta) J^T J + (1+1/eta) eps^2 I,
    and kappa is antitone in F (manuscript App. C iii). Maximise over the scalar eta."""
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    w = Vt @ c
    nu = float(c @ c)

    def neg(log_eta: Arr) -> float:
        eta = float(np.exp(log_eta[0]))
        s_eff = np.sqrt((1 + eta) * s**2 + (1 + 1 / eta) * eps**2)
        return -kappa_eq4(s_eff, w, sigma, nu)

    best = min(
        (minimize(neg, x0=np.array([x0]), method="Nelder-Mead") for x0 in (-8, -3, 0, 3)),
        key=lambda r: r.fun,
    )
    return -float(best.fun)


def adversarial_min_kappa(J: Arr, c: Arr, sigma: float, eps: float, seed: int) -> float:
    """Minimise true kappa over perturbations with ||Delta||_2 = eps (rank-1 and full)."""
    rng = np.random.default_rng(seed)
    m, p = J.shape
    best = np.inf

    # rank-1 perturbations eps * a b^T, |a|=|b|=1, optimised from random starts
    def f(z: Arr) -> float:
        a, b = z[:m], z[m:]
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return kappa_target_only(J + eps * np.outer(a, b), c, sigma)

    for _ in range(12):
        z0 = rng.standard_normal(m + p)
        r = minimize(f, z0, method="L-BFGS-B", options={"maxiter": 400})
        best = min(best, r.fun)
    # random full-rank perturbations rescaled to spectral norm eps
    for _ in range(300):
        D = rng.standard_normal((m, p))
        D *= eps / np.linalg.norm(D, 2)
        best = min(best, kappa_target_only(J + D, c, sigma))
    return float(best)


def check_weyl_bound() -> None:
    m, p, sigma = 30, 6, 1.0
    worst_ratio = np.inf
    n_viol = 0
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        J = sloppy_jacobian(rng, m, p, decades=4.0)
        c = rng.standard_normal(p)
        eps = 10.0 ** rng.uniform(-4.5, -2.5)
        lb_raise = weyl_raise_bound(J, c, sigma, eps)
        lb_rig = rigorous_bound(J, c, sigma, eps)
        true_min = adversarial_min_kappa(J, c, sigma, eps, seed)
        if true_min < lb_raise - 1e-9:
            n_viol += 1
            worst_ratio = min(worst_ratio, true_min / lb_raise)
        assert true_min >= lb_rig - 1e-9, "rigorous bound violated: bug"
        if seed < 6:
            print(
                f"seed {seed}: eps={eps:.1e}  raise-bound={lb_raise:.4f}  "
                f"rigorous={lb_rig:.4f}  adversarial min true kappa={true_min:.4f}"
            )
    print(
        f"Weyl-raise bound violated in {n_viol}/40 problems"
        + (f"; worst true/bound = {worst_ratio:.3f}" if n_viol else "")
    )


if __name__ == "__main__":
    check_identities()
    check_weyl_bound()
