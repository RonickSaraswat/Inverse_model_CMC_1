"""Prior-precision helpers shared by the invariant prior-sensitivity sweep.

Builds the local diagonal prior precision with the coupling-gain block set to a
given standard deviation (raw or log scale), lists the pinned parameter slots,
and gives the prior standard deviation of each E/I estimand. No command-line
entry point.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag


def pinned_parameter_slots() -> list[int]:
    """Slots the simulator holds constant, read from PARAM_SAMPLING itself.

    Derived rather than hardcoded so this stays correct if the sampling
    distribution is ever widened -- which is one of the fixes this analysis may
    recommend.
    """

    from cmc_inverse.cmc.node_torch import PARAM_SAMPLING

    return [i for i, (lo, hi) in enumerate(PARAM_SAMPLING) if float(lo) == float(hi)]


def prior_precision_with_gain_std(*, n_regions: int, gain_std: float) -> NDArray[np.float64]:
    """Published prior, with the pinned slots' SD replaced by ``gain_std``.

    Built by overriding entries of ``local_theta_prior_precision_diag`` rather
    than by recomputing the whole vector from ``THETA_PRIOR_STD``. The published
    precision is ``exp(-2 * log(std))`` with the log taken in float32, which
    differs from ``1 / std**2`` in float64 by about 7e-8 relative -- immaterial
    for kappa, but it would mean the sampled parameters' prior differed between
    regimes, and then the sweep would not be varying one thing at a time.
    """

    from cmc_inverse.cmc.node_torch import N_PARAMS

    if not np.isfinite(gain_std) or gain_std <= 0.0:
        raise ValueError(f"gain_std must be finite and positive, got {gain_std}")
    precision = local_theta_prior_precision_diag(int(n_regions)).copy()
    if precision.size != int(n_regions) * N_PARAMS:
        raise ValueError(
            f"expected {int(n_regions) * N_PARAMS} prior precisions, got {precision.size}"
        )
    pinned = pinned_parameter_slots()
    for region in range(int(n_regions)):
        for slot in pinned:
            precision[region * N_PARAMS + slot] = 1.0 / float(gain_std) ** 2
    return precision


def prior_precision_with_log_gain_std(
    *,
    n_regions: int,
    log_gain_std: float,
    theta_raw: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Give every pinned slot the same *fractional* prior width.

    Sweeping the raw-theta SD conflates two groups. g0-g8 sit mid-box, where
    ``d log(phi) / d theta`` is 0.37-0.59; s0-s5 sit on the clamp, where it is
    0.0019 -- a factor of ~310. So one raw SD means a 3 % fractional prior on the
    self-connections and a 950 % fractional prior on the cross-gains at the same
    time, and any verdict change cannot be attributed.

    Specifying the prior in log-physical units removes that: ``log_gain_std`` is
    a fractional uncertainty, and the raw SD needed to realise it is
    ``log_gain_std / g_log`` per slot. This is the form in which the clamp
    question can actually be asked, because it is the coordinate the estimands
    are defined in.
    """

    from cmc_inverse.cmc.node_torch import N_PARAMS
    from cmc_inverse.evaluation.log_contrasts import log_metric_jacobian_diag

    if not np.isfinite(log_gain_std) or log_gain_std <= 0.0:
        raise ValueError(f"log_gain_std must be finite and positive, got {log_gain_std}")
    precision = local_theta_prior_precision_diag(int(n_regions)).copy()
    g_log = log_metric_jacobian_diag(theta_raw)
    if g_log.size != precision.size:
        raise ValueError(
            f"log-metric Jacobian has {g_log.size} entries, prior has {precision.size}"
        )
    pinned = set(pinned_parameter_slots())
    for flat in range(precision.size):
        if flat % N_PARAMS in pinned:
            raw_std = float(log_gain_std) / abs(float(g_log[flat]))
            precision[flat] = 1.0 / raw_std**2
    return precision


def spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation. Implemented here to keep the dependency surface small.

    Ties are averaged, which matters: two estimands can share a prior width.
    """

    def _ranks(values: list[float]) -> NDArray[np.float64]:
        arr = np.asarray(values, dtype=np.float64)
        order = np.argsort(arr, kind="stable")
        ranks = np.empty(arr.size, dtype=np.float64)
        ranks[order] = np.arange(arr.size, dtype=np.float64)
        # Average ranks within tied groups.
        for value in np.unique(arr):
            mask = arr == value
            if mask.sum() > 1:
                ranks[mask] = ranks[mask].mean()
        return ranks

    ra, rb = _ranks(a), _ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt((ra @ ra) * (rb @ rb)))
    return float(ra @ rb / denom) if denom > 0.0 else float("nan")


def estimand_prior_sd(
    *,
    theta_raw: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
) -> dict[str, float]:
    """Prior SD of each estimand: ``sqrt(c' Pi^-1 c)`` with ``c`` its raw gradient.

    This is the number the certificate's kappa is measured against, and the one
    that motivated this script.
    """

    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    out: dict[str, float] = {}
    for name, func in EI_ESTIMANDS.items():
        c = func.raw_gradient(theta_raw)
        out[name] = float(np.sqrt(np.sum((c * c) / prior_precision_diag)))
    return out


# Published Analysis-A rho, PROJECT_STATUS_20260804.md 3.7, cache key
# f6ea7f2a9a63eb4c. The floor regime must reproduce these or this script is
# computing something other than the certificate.
_PUBLISHED_RHO_A: dict[str, float] = {
    "log_gain_ratio": 0.707,
    "log_effective_drive_ratio": 0.758,
    "log_coupling_ratio_effect_grouped": 0.496,
    "log_coupling_ratio_pyramidal": 0.499,
    "log_self_inhibition_ratio": 0.196,
    "log_self_inhibition_ratio_all_layers": 0.150,
}
