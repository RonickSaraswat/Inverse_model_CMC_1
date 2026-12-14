"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

FWD_REV_REL = 2.26e-6  # as run_admissible_population
ETA_GRID = np.logspace(-10.0, 4.0, 281)  # for the lower bound, eta > 0
ETA_GRID_UP = 1.0 - np.logspace(-10.0, -1e-9, 281)  # for the upper bound, eta in (0,1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--factors", type=Path, default=Path("outputs/per_node_saturation_20261109"))
    p.add_argument(
        "--population", type=Path, default=Path("data/derived/admissible_population_20261026")
    )
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument(
        "--eps-relative",
        type=float,
        default=None,
        help="override the per-draw error budget with this RELATIVE value, so "
        "eps = value * ||J W||_F. Pass 4.06e-15, the largest float64 "
        "forward-versus-reverse discrepancy measured by "
        "run_jacobian_precision_audit, to replace the float32 budget the "
        "stored bounds use. Omitted: the stored float32 budget.",
    )
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def _target_only(w: np.ndarray, s2: np.ndarray, sigma: float, nu: float) -> float:
    """g/(1+g) with g = sigma^2/nu * sum w_i^2 / s_i^2; zero s carrying weight -> 1."""
    if np.any((s2 <= 0.0) & (w != 0.0)):
        return 1.0
    keep = s2 > 0.0
    g = sigma**2 / nu * float(np.sum(w[keep] ** 2 / s2[keep]))
    return g / (1.0 + g)


def _full_prior(e: np.ndarray, s2: np.ndarray, sigma: float) -> float:
    """sum_i e_i / (1 + s_i^2/sigma^2), e the unit-normalised energy of the target."""
    return float(np.sum(e / (1.0 + s2 / sigma**2)))


def eta_bounds(
    w: np.ndarray, s: np.ndarray, sigma: float, eps: float, nu: float
) -> dict[str, float]:
    """Two-sided rigorous bounds, plus the as-computed values and the raise-form."""
    e = w**2 / nu
    s2 = s**2
    out: dict[str, float] = {
        "target_only_as_computed": _target_only(w, s2, sigma, nu),
        "full_prior_as_computed": _full_prior(e, s2, sigma),
        "target_only_raise": _target_only(w, (s + eps) ** 2, sigma, nu),
        "full_prior_raise": _full_prior(e, (s + eps) ** 2, sigma),
    }
    # lower bounds: F <= (1+eta) J'J + (1+1/eta) eps^2 I
    s2_up = (1.0 + ETA_GRID)[:, None] * s2[None, :] + ((1.0 + 1.0 / ETA_GRID) * eps**2)[:, None]
    out["target_only_lower"] = max(_target_only(w, row, sigma, nu) for row in s2_up)
    out["full_prior_lower"] = max(_full_prior(e, row, sigma) for row in s2_up)
    # upper bounds: F >= (1-eta) J'J - (1/eta - 1) eps^2 I, eta in (0,1).
    # The entries t_i are NOT clipped at zero: F >= L and F >= 0 do not imply
    # F >= max(L, 0) in the Loewner order (A2, 2026-11-23; counterexample in
    # tests/test_prior_tolerance.py). As in Proposition 3, a row is used for the full
    # prior only where every t_i > -sigma^2 (then I + F_dn/sigma^2 is positive definite
    # and the inverse is antitone), and the data-only bound is 1 if any t_i <= 0.
    t = (1.0 - ETA_GRID_UP)[:, None] * s2[None, :] - ((1.0 / ETA_GRID_UP - 1.0) * eps**2)[:, None]
    out["target_only_upper"] = min(
        1.0 if np.any(row <= 0.0) else _target_only(w, row, sigma, nu) for row in t
    )
    full_up = [_full_prior(e, row, sigma) for row in t if np.all(row > -(sigma**2))]
    out["full_prior_upper"] = min([1.0, *full_up])
    return out


def analyse_draw(npz: Path, ks: float, eps_relative: float | None = None) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    f = np.load(npz)
    root, theta = f["root"], f["theta_raw"]
    sigma = float(f["signal_std"]) / float(f["snr"])
    jw = f["R64"] * root[None, :]
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    fro = float(np.linalg.norm(jw, "fro"))
    if eps_relative is None:
        eps = max(float(np.linalg.norm(f["Rdiff"] * root[None, :], 2)), FWD_REV_REL * fro)
    else:
        eps = float(eps_relative) * fro
    rows: dict[str, Any] = {}
    for name, fn in EI_ESTIMANDS.items():
        if name.startswith("log_tau"):
            continue
        cw = fn.raw_gradient(theta) * root
        rows[name] = eta_bounds(vt @ cw, s, sigma, eps, float(cw @ cw))
    resolution = sigma * np.sqrt(1.0 / ks - 1.0)
    return {
        "eps": eps,
        "sigma": sigma,
        "s_max": float(s[0]),
        "eps_over_resolution_scale": eps / resolution,
        "rows": rows,
    }
