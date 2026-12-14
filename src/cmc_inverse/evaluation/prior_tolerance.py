"""Two-sided bounds on the prior-tolerance curve kappa(gamma) and on gamma*.

In prior-rescaled coordinates let u be the unit vector along the target, w = V'u, and
let the prior precision be u u' + (1/gamma)(I - u u'). With x_i = gamma s_i^2/sigma^2,

    kappa(gamma) = A / (A + B),  A = gamma sum_i w_i^2/(1+x_i),  B = sum_i w_i^2 x_i/(1+x_i).

For a Fisher matrix F, kappa(gamma) = 1/(1 + u'F u - u'F_n (F_nn + I/gamma)^-1 F_n u),
whose Schur-complement term grows with gamma, so kappa(gamma) is nondecreasing in gamma
for every fixed F. kappa is also antitone in F. Under ||Delta||_2 <= eps the Young (eta)
substitutions bracket the Fisher matrix in the computed basis,

    lower Loewner:  s^2 -> max((1-eta) s^2 - (1/eta - 1) eps^2, 0),  eta in (0,1)
    upper Loewner:  s^2 -> (1+eta) s^2 + (1+1/eta) eps^2,            eta > 0,

so each eta gives an upper (respectively lower) bound on kappa(gamma) at every gamma.
The min (max) over an eta grid is still a bound, and it is still nondecreasing in gamma,
because a pointwise min or max of nondecreasing functions is nondecreasing. Bisection
on log10(gamma) is therefore valid for both bounds.

gamma* = sup{gamma : kappa(gamma) <= kappa*} is then bracketed:

    gamma*_lower = sup{gamma : kappa_upper(gamma) <= kappa*} <= gamma* <=
    gamma*_upper = sup{gamma : kappa_lower(gamma) <= kappa*}.

gamma*_lower is the certified value: at every gamma below it the target is identified
whatever the Jacobian error within the budget. Earlier versions reported gamma*_upper,
read off a grid, which is the optimistic end.

Conventions: 0.0 means "not identified even with every other direction fixed" (the
gamma -> 0 limit, 1/(1 + u'F u), exceeds kappa*), inf means "identified with no prior
on any other direction" (the data-only bound is at most kappa*).
"""

from __future__ import annotations

import numpy as np

ETA_GRID = np.logspace(-10.0, 4.0, 281)  # as analyse_eta_bounds, eta > 0
ETA_GRID_UP = 1.0 - np.logspace(-10.0, -1e-9, 281)  # as analyse_eta_bounds, eta in (0,1)
LOG10_GAMMA_RANGE = (-14.0, 16.0)
N_BISECT = 100


def s2_upper_loewner(s: np.ndarray, eps: float) -> np.ndarray:
    """Rows (1+eta) s^2 + (1+1/eta) eps^2: Fisher raised, kappa LOWER bounds."""
    out: np.ndarray = (1.0 + ETA_GRID)[:, None] * (s**2)[None, :] + (
        (1.0 + 1.0 / ETA_GRID) * eps**2
    )[:, None]
    return out


def s2_lower_loewner(s: np.ndarray, eps: float) -> np.ndarray:
    """Rows (1-eta) s^2 - (1/eta-1) eps^2, NOT clipped: Fisher lowered, kappa UPPER bounds.

    Entries may be negative. Clipping them at zero would not be valid: F >= A and F >= 0
    do not imply F >= A_+ for a matrix A (e.g. A = diag(1,-1), F = [[2, c], [c, 1]] with
    c^2 = 1.9). Instead the negative entries are kept, and a row is used only where the
    posterior precision Pi + V diag(row) V' stays positive definite, which is exactly where
    the inverse, and hence kappa, is antitone in the Fisher matrix.
    """
    out: np.ndarray = (1.0 - ETA_GRID_UP)[:, None] * (s**2)[None, :] - (
        (1.0 / ETA_GRID_UP - 1.0) * eps**2
    )[:, None]
    return out


def kappa_gamma_rows(
    w_u: np.ndarray, s2_rows: np.ndarray, sigma: float, gamma: float
) -> np.ndarray:
    """kappa(gamma) for each row of squared singular values; nan where not a valid bound.

    The precision is Pi_gamma + F with Pi_gamma = uu' + (I - uu')/gamma. With
    M = I/gamma + F diagonal in the V basis, Pi_gamma + F = M + (1 - 1/gamma) uu', which is
    positive definite iff every 1 + x_i > 0 and 1 + (1 - 1/gamma) u'M^-1 u = A + B > 0.
    """
    x = gamma * s2_rows / sigma**2
    e = (w_u**2)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = gamma * np.sum(e / (1.0 + x), axis=1)
        b = np.sum(e * x / (1.0 + x), axis=1)
        out: np.ndarray = a / (a + b)
    ok = np.all(1.0 + x > 0.0, axis=1) & (a + b > 0.0)
    out[~ok] = np.nan
    return out


def kappa_zero_rows(w_u: np.ndarray, s2_rows: np.ndarray, sigma: float) -> np.ndarray:
    """gamma -> 0 limit, every other direction fixed: 1 / (1 + u'F u); nan if not PD."""
    q = 1.0 + np.sum((w_u**2)[None, :] * s2_rows / sigma**2, axis=1)
    out: np.ndarray = np.where(q > 0.0, 1.0 / np.where(q > 0.0, q, 1.0), np.nan)
    return out


def _min_valid(v: np.ndarray) -> float:
    """Smallest valid upper bound; 1 (trivially valid) if no row gives one."""
    v = v[np.isfinite(v)]
    return float(min(1.0, np.min(v))) if v.size else 1.0


def data_only_rows(w_u: np.ndarray, s2_rows: np.ndarray, sigma: float) -> np.ndarray:
    """gamma -> infinity limit: g/(1+g), g = sigma^2 sum w^2/s^2; a zero carrying weight -> 1."""
    out = np.empty(s2_rows.shape[0])
    for k, row in enumerate(s2_rows):
        if np.any((row <= 0.0) & (w_u != 0.0)):
            out[k] = 1.0
            continue
        keep = row > 0.0
        g = sigma**2 * float(np.sum(w_u[keep] ** 2 / row[keep]))
        out[k] = g / (1.0 + g)
    return out


def _bisect(bound, at_zero: float, at_inf: float, ks: float) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """Bisection in log10(gamma) for the crossing of ks; returns (g_ok, g_fail).

    Invariant: bound(g_ok) <= ks < bound(g_fail). Because the TRUE kappa(gamma) is
    nondecreasing, any gamma where an upper bound is <= ks is a certified lower bound on
    gamma*, and any gamma where a lower bound is > ks is a certified upper bound on it.
    Neither claim needs the bound itself to be monotone. 0.0 / inf encode the limits;
    the ends of LOG10_GAMMA_RANGE are returned when the crossing lies outside it.
    """
    if at_zero > ks:
        return 0.0, 0.0
    if at_inf <= ks:
        return float("inf"), float("inf")
    lo, hi = LOG10_GAMMA_RANGE
    if bound(10.0**lo) > ks:
        return 0.0, float(10.0**lo)
    if bound(10.0**hi) <= ks:
        return float(10.0**hi), float("inf")
    for _ in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        if bound(10.0**mid) <= ks:
            lo = mid
        else:
            hi = mid
    return float(10.0**lo), float(10.0**hi)


def gamma_star_interval(
    w_u: np.ndarray, s: np.ndarray, sigma: float, eps: float, ks: float
) -> dict[str, float]:
    """Bracket gamma* and report both ends of kappa at gamma -> 0 and gamma = 1.

    w_u must be unit norm (the target's energy in the computed right-singular basis).
    """
    up_rows = s2_upper_loewner(s, eps)  # Fisher raised -> kappa lower bounds
    dn_rows = s2_lower_loewner(s, eps)  # Fisher lowered -> kappa upper bounds

    def k_lo(g: float) -> float:
        return float(np.max(kappa_gamma_rows(w_u, up_rows, sigma, g)))

    def k_hi(g: float) -> float:
        return _min_valid(kappa_gamma_rows(w_u, dn_rows, sigma, g))

    zero_lo = float(np.max(kappa_zero_rows(w_u, up_rows, sigma)))
    zero_hi = _min_valid(kappa_zero_rows(w_u, dn_rows, sigma))
    inf_lo = float(np.max(data_only_rows(w_u, up_rows, sigma)))
    inf_hi = float(np.min(data_only_rows(w_u, dn_rows, sigma)))  # negative entry -> 1
    return {
        "gamma_star_lower": _bisect(k_hi, zero_hi, inf_hi, ks)[0],
        "gamma_star_upper": _bisect(k_lo, zero_lo, inf_lo, ks)[1],
        "others_fixed_lower": zero_lo,
        "others_fixed_upper": zero_hi,
        "kappa_at_1_lower": k_lo(1.0),
        "kappa_at_1_upper": k_hi(1.0),
    }
