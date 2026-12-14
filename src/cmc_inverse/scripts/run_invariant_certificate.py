"""Section 3.7, recomputed so that the answer is a property of the model.

Why this replaces the published table
-------------------------------------
The certificate's alignment statistic ``rho`` was computed from the eigenvectors
of ``F`` alone with a Euclidean projection. Neither of those is a coordinate-free
object, so ``rho`` measured the parameterisation as much as the physics. Measured
cost of the omission: on a designed spectrum, six arbitrary invertible
reparameterisations of *identical physics* move the old statistic across
0.5577-0.8624, while the invariant one changes only by rounding error
(``scripts/check_reparameterisation.py``). On the real estimands
the log- and raw-coordinate versions differ by up to 187x
(``log_self_inhibition_ratio_all_layers``: 0.1496 vs 0.0008).

The repair is standard prior-preconditioning. Work with prior-normalised Fisher information ``(F, Pi)``
rather than with ``F``, and measure angles in the prior metric. Concretely, with
``W`` any matrix satisfying ``W' Pi W = I``, form ``J~ = J W`` and ``c~ = W' c``.
Under a reparameterisation ``theta = G phi`` we have ``J -> J G``,
``Pi -> G' Pi G``, ``c -> G' c`` and ``W -> G^-1 W``, so ``J~`` and ``c~`` are
*identical*, not merely equivalent. The coordinate system cancels before any
number is computed, and every quantity below inherits the invariance.

Per-direction membership uses ``kappa_i = 1 / (1 + lambda_i)`` with ``lambda_i``
the generalized eigenvalues of ``(F, Pi)`` -- the prior-to-posterior variance
ratio of the likelihood-informed-subspace literature (Cui et al. 2014; Spantini
et al. 2015; Spantini et al., arXiv:1607.01881 for the goal-oriented form). None
of that machinery is ours. What was ours was not using it.

What the table now says
-----------------------
``rho`` and ``kappa`` are different quantities and they disagree. ``rho`` is an
L2 average of the target's prior variance over directions; ``kappa`` is governed
by the *smallest* singular value the target touches. A functional can lie almost
entirely inside the identified subspace and still be entirely prior-determined,
because a few percent of its energy in near-null directions carries unbounded
variance. That is the headline, and it is measured here rather than asserted.

Columns deliberately removed relative to the published table: ``1 - kappa`` and
``kappa/(1-kappa)``. Both are round-off at this conditioning (wrong by 173x to
2190x) and are on the withdrawn list.

Example::

    python -m cmc_inverse.scripts.run_invariant_certificate \\
        --manifest data/derived/matched_jacobian_f64_20260813/\
            matched_jacobian_manifest.json \\
        --out outputs/invariant_certificate_20260815/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REFERENCE_SNR = 40.0
_DEFAULT_FLOOR = 1e-14  # justified by the LAPACK driver-agreement boundary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument("--snr", type=float, default=_REFERENCE_SNR)
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument("--floor-ratio", type=float, default=_DEFAULT_FLOOR)
    parser.add_argument("--top-terms", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.evaluation.jacobian_cache import load_cached_jacobian
    from cmc_inverse.evaluation.log_contrasts import (
        EI_ESTIMANDS,
        IDENTITY_AXES,
        PARAM_SLOT,
        log_metric_jacobian_diag,
        resolve_functional,
    )
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.spectral_kappa import (
        JacobianSpectrum,
        kappa_bracket,
    )

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cached = load_cached_jacobian(args.jacobian_cache, manifest["jacobian_cache_key"])
    if cached is None:
        raise SystemExit(f"no cached Jacobian for key {manifest['jacobian_cache_key']}")
    jac, signal_std, theta_raw, n_regions = cached
    sigma = float(signal_std) / float(args.snr)

    names = [""] * len(PARAM_SLOT)
    for nm, slot in PARAM_SLOT.items():
        names[int(slot)] = nm
    n_per_node = len(names)

    prior = local_theta_prior_precision_diag(n_regions)
    g_log = log_metric_jacobian_diag(theta_raw)
    root = 1.0 / np.sqrt(prior)  # W is diagonal: W = diag(1/sqrt(Pi))

    # Whitened problem. Never forms a Gram.
    jac_w = jac * root[None, :]
    _, sv, right_t = np.linalg.svd(jac_w, full_matrices=False)
    lam = (sv / sigma) ** 2
    kappa_dir = 1.0 / (1.0 + lam)
    identified = kappa_dir <= float(args.kappa_star)
    spectrum = JacobianSpectrum(singular_values=sv, right_vectors_t=right_t)

    print(
        f"whitened spectrum: s_max {sv[0]:.6e}  s_min {sv[-1]:.6e}  "
        f"identified {int(identified.sum())} of {sv.size} at kappa* {args.kappa_star:g}",
        flush=True,
    )

    axes_w = {
        nm: (lambda v: v / max(float(np.linalg.norm(v)), 1e-300))(
            resolve_functional(nm).raw_gradient(theta_raw) * root
        )
        for nm in IDENTITY_AXES
    }

    rows: list[dict[str, Any]] = []
    for name, func in EI_ESTIMANDS.items():
        c_raw = func.raw_gradient(theta_raw)
        c_w = c_raw * root
        w = right_t @ c_w
        energy = w**2
        total = float(np.sum(energy))

        rho = float(np.sqrt(float(np.sum(energy[identified])) / total))
        bracket = kappa_bracket(
            spectrum,
            contrast=c_w,
            prior_precision_diag=np.ones_like(c_w),  # already whitened: Pi = I
            sigma=sigma,
            floor_ratio=float(args.floor_ratio),
        )

        # Certified projection, as an invariant geometric object.
        coeff = np.where(identified, w, 0.0)
        c_par_w = right_t.T @ coeff
        par_bracket = kappa_bracket(
            spectrum,
            contrast=c_par_w,
            prior_precision_diag=np.ones_like(c_w),
            sigma=sigma,
            floor_ratio=float(args.floor_ratio),
        )
        d_star = c_par_w / max(float(np.linalg.norm(c_par_w)), 1e-300)
        cosines = sorted(
            ((nm, abs(float(d_star @ ax))) for nm, ax in axes_w.items()),
            key=lambda kv: -kv[1],
        )

        # Back to raw theta, then to log-physical exponents.
        c_par_raw = c_par_w / root
        exps = (c_par_raw / g_log).reshape(n_regions, n_per_node).sum(axis=0)
        scale = float(np.max(np.abs(exps)))
        order = np.argsort(np.abs(exps))[::-1][: int(args.top_terms)]
        monomial = "  ".join(f"{names[int(k)]}^{exps[int(k)] / scale:+.3f}" for k in order)

        rows.append(
            {
                "estimand": name,
                "rho_invariant": rho,
                "kappa_lower_bound": bracket.lower,
                "energy_outside_identified": float(np.sum(energy[~identified]) / total),
                "kappa_of_certified_projection": par_bracket.lower,
                "nearest_axis": cosines[0][0],
                "nearest_axis_abs_cosine": cosines[0][1],
                "identity_cosines": [{"axis": nm, "abs_cosine": v} for nm, v in cosines[:3]],
                "certified_monomial": monomial,
                "certified_exponents": exps.tolist(),
            }
        )

    # tau-plane, invariant. The published landmark diagnosis came from the
    # eigenvectors of F restricted to the plane with Euclidean landmark cosines,
    # so it carried the same coordinate dependence as the old rho.
    from cmc_inverse.evaluation.log_contrasts import (
        plane_prior_normalised_direction,
        restricted_fisher,
    )

    fisher = (jac.T @ jac) / sigma**2
    tangents = [
        IDENTITY_AXES["log_tau_e"].tangent(theta_raw),
        IDENTITY_AXES["log_tau_i"].tangent(theta_raw),
    ]
    tau_plane = plane_prior_normalised_direction(
        restricted_fisher(fisher, tangents),
        restricted_fisher(np.diag(prior), tangents),
    )
    _print_tau_plane(tau_plane)

    _print_table(rows)

    payload = {
        "meta": {
            "script": "run_invariant_certificate.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "manifest": str(args.manifest),
            "jacobian_cache_key": manifest["jacobian_cache_key"],
            "snr": float(args.snr),
            "sigma": sigma,
            "kappa_star": float(args.kappa_star),
            "floor_ratio": float(args.floor_ratio),
            "identified_dimension": int(identified.sum()),
            "n_directions": int(sv.size),
            "whitened_s_max": float(sv[0]),
            "whitened_s_min": float(sv[-1]),
            "construction": (
                "prior-normalised Fisher information (F, Pi) via the prior-whitened Jacobian J W, W'PiW = I. "
                "rho, kappa, the certified projection and the identity cosines are "
                "all invariant under any invertible reparameterisation; checked "
                "over random G in tests/test_spectral_kappa.py."
            ),
            "supersedes": (
                "PROJECT_STATUS_20260804.md 3.7. The published rho was computed "
                "from eigenvectors of F alone with a Euclidean projection and is "
                "coordinate-dependent. The 1-kappa and kappa/(1-kappa) columns are "
                "withdrawn: round-off at this conditioning."
            ),
            "not_a_claim": (
                "The prior-preconditioned LIS is standard (Cui 2014, Spantini 2015, "
                "Spantini arXiv:1607.01881). Nothing in the construction is novel; "
                "the finding is that rho and kappa disagree, and by how much."
            ),
        },
        "rows": rows,
        "tau_plane_invariant": tau_plane,
    }
    out = args.out / "invariant_certificate.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def _print_tau_plane(plane: dict[str, Any]) -> None:
    lam = plane["generalized_eigenvalues_descending"]
    kap = plane["kappa_descending"]
    print("\n" + "=" * 104)
    print(
        "tau-plane, on prior-normalised Fisher information. Supersedes the F-only landmark diagnosis."
    )
    print("=" * 104)
    print(
        f"  generalized eigenvalues {lam[0]:.6e} / {lam[1]:.6e}  "
        f"ratio {plane['eigenvalue_ratio']:.4g}"
    )
    print(f"  kappa on the two plane directions: {kap[0]:.6f} / {kap[1]:.6f}")
    print(
        f"  stiff direction {plane['stiff_eigenvector'][0]:+.4f} tau_e "
        f"{plane['stiff_eigenvector'][1]:+.4f} tau_i  "
        f"({plane['stiff_angle_deg_prior_metric']:.2f} deg in the prior metric)"
    )
    print("  landmark cosines, prior metric:")
    for item in plane["landmark_abs_cosines"]:
        print(f"    {item['direction']:<20} {item['abs_cosine']:.4f}")


def _print_table(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 104)
    print(
        "Section 3.7, invariant. rho = alignment (an average); kappa = contraction (an extremum)"
    )
    print("=" * 104)
    print(
        f"{'estimand':<38}{'rho_inv':>9}{'kappa':>10}{'out':>8}{'k(d*)':>10}{'nearest axis':>22}"
    )
    for r in rows:
        print(
            f"{str(r['estimand'])[:37]:<38}"
            f"{float(r['rho_invariant']):>9.4f}"
            f"{float(r['kappa_lower_bound']):>10.6f}"
            f"{float(r['energy_outside_identified']):>8.3f}"
            f"{float(r['kappa_of_certified_projection']):>10.2e}"
            f"{r['nearest_axis'] + ' ' + format(float(r['nearest_axis_abs_cosine']), '.3f'):>22}"
        )
    print("\ncertified projections (what the data does determine):")
    for r in rows:
        print(f"  {str(r['estimand']):<38} {r['certified_monomial']}")


if __name__ == "__main__":
    raise SystemExit(main())
