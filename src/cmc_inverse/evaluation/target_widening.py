"""Same-estimand prior widening (A6): how kappa and the posterior SD move when ONLY the
target's own prior is widened.

In prior-rescaled coordinates z ~ N(0, I) let u = cw/|cw| and nu = |cw|^2, the target's
prior variance. Widen the target's marginal prior by a factor alpha (in variance) and leave
everything else alone:

    Sigma(alpha) = I + (alpha - 1) u u'.

Then u'z ~ N(0, alpha), and the component of z orthogonal to u keeps its N(0, I - uu') prior
and stays independent of u'z, so the estimand, the data and every other prior are unchanged.
With F the prior-rescaled Fisher matrix and a = u'(I + F)^{-1} u = kappa_full at alpha = 1,
Sherman-Morrison on Sigma(alpha)^{-1} = I + (1/alpha - 1) u u' gives, exactly,

    kappa(alpha)          = a / (a + alpha (1 - a)),
    post_var(alpha) / nu  = alpha a / (a + alpha (1 - a)),
    SD(alpha) / SD(1)     = sqrt(alpha / (a + alpha (1 - a))).

The same formulas hold for the data-only kappa, with a the data-only value (then
a = g/(1+g) and kappa(alpha) = g/(g + alpha)).

Consequences used in the paper:
* kappa(alpha) -> 0 as alpha -> infinity for any a < 1. The criterion kappa <= kappa* is met at
      alpha* = a (1 - kappa*) / (kappa* (1 - a)),
  with no change in the data.
* The posterior SD rises with alpha, to sqrt(nu a/(1-a)) in the limit: the absolute
  uncertainty never falls when the criterion is met this way.

Rigour: every quantity above is increasing in a for alpha > 0, so the two-sided interval
[a_lo, a_hi] of Proposition 3 maps to [f(a_lo), f(a_hi)] with no further error term. For
alpha* the order reverses: the certified alpha* (smallest widening that guarantees
kappa <= kappa*) uses a_hi.
"""

from __future__ import annotations

import numpy as np


def kappa_alpha(a: float | np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """kappa after widening the target's prior variance by alpha; a = kappa at alpha = 1."""
    a = np.asarray(a, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    out: np.ndarray = a / (a + alpha * (1.0 - a))
    return out


def sd_ratio_alpha(a: float | np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """Posterior SD after widening, relative to the posterior SD at alpha = 1."""
    a = np.asarray(a, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    out: np.ndarray = np.sqrt(alpha / (a + alpha * (1.0 - a)))
    return out


def sd_ratio_limit(a: float | np.ndarray) -> np.ndarray:
    """alpha -> infinity limit of SD(alpha)/SD(1): sqrt(1/(1-a)); inf when a = 1."""
    a = np.asarray(a, dtype=np.float64)
    with np.errstate(divide="ignore"):
        out: np.ndarray = np.sqrt(1.0 / (1.0 - a))
    return out


def alpha_star(a: float | np.ndarray, kappa_star: float) -> np.ndarray:
    """Smallest widening (in variance) with kappa(alpha) <= kappa*; 1 or less if already met."""
    a = np.asarray(a, dtype=np.float64)
    with np.errstate(divide="ignore"):
        out: np.ndarray = a * (1.0 - kappa_star) / (kappa_star * (1.0 - a))
    return out
