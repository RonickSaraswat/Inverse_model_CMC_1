"""Supplementary Section S1: the alignment statistic under reparameterisation.

Uses the designed problem of
``tests/test_spectral_kappa.py::test_invariant_alignment_survives_arbitrary_reparameterisation``
(seed 3, ten parameters, singular values 1e3 to 1e-3, six random invertible G).
For each G it computes

* the old statistic: the Euclidean norm of the contrast's projection onto the
  leading eigenvectors of F = J'J / sigma^2, over the norm of the contrast, with
  the number of eigenvectors fixed at the identified dimension of the base
  problem; and
* the invariant statistic ``rho`` from ``invariant_alignment`` (prior-whitened).

The old statistic moves across a wide range on identical physics; the invariant
one changes only by rounding error.

Usage::

    python scripts/check_reparameterisation.py --out results/reparameterisation_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cmc_inverse.evaluation.spectral_kappa import invariant_alignment


def euclidean_alignment(jac: np.ndarray, contrast: np.ndarray, sigma: float, k: int) -> float:
    """Norm of the contrast's projection onto the top-k eigenvectors of F, over its norm."""
    fisher = jac.T @ jac / sigma**2
    w, v = np.linalg.eigh(fisher)
    v = v[:, np.argsort(w)[::-1]]
    return float(np.linalg.norm(v[:, :k].T @ contrast) / np.linalg.norm(contrast))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/reparameterisation_check.json"))
    args = parser.parse_args(argv)

    rng = np.random.default_rng(3)
    n, n_obs, sigma = 10, 40, 1.0
    sv = 10.0 ** np.linspace(3.0, -3.0, n)
    left, _ = np.linalg.qr(rng.normal(size=(n_obs, n_obs)))
    right, _ = np.linalg.qr(rng.normal(size=(n, n)))
    jac = left[:, :n] @ np.diag(sv) @ right.T
    prior = np.eye(n)
    c = rng.normal(size=n)
    base = invariant_alignment(jac, prior_precision=prior, contrast=c, sigma=sigma)
    k = base.identified_dimension

    old, new = [], []
    for _ in range(6):
        g = rng.normal(size=(n, n))
        while abs(float(np.linalg.det(g))) < 1e-2:
            g = rng.normal(size=(n, n))
        old.append(euclidean_alignment(jac @ g, g.T @ c, sigma, k))
        moved = invariant_alignment(
            jac @ g, prior_precision=g.T @ prior @ g, contrast=g.T @ c, sigma=sigma
        )
        new.append(float(moved.rho))

    out = {
        "identified_dimension": int(k),
        "euclidean_base": euclidean_alignment(jac, c, sigma, k),
        "euclidean_under_G": old,
        "euclidean_range": [min(old), max(old)],
        "invariant_base": float(base.rho),
        "invariant_under_G": new,
        "invariant_max_abs_change": max(abs(x - float(base.rho)) for x in new),
        "numpy": np.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(
        f"Euclidean statistic {out['euclidean_range'][0]:.4f}-{out['euclidean_range'][1]:.4f}; "
        f"invariant statistic changes by at most {out['invariant_max_abs_change']:.2g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
