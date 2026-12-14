"""How much of the certificate's kappa is resolvable, and how much is round-off?

``sigma`` was the largest *declared* lever on the certificate. This is the
largest undeclared one. Every published kappa was computed from
``F = J' Sigma^-1 J``, and forming that Gram squares ``cond(J) = 1.06e13`` into
``1.13e26``, past float64. Under it, the Jacobian is float32 to begin with, and
its two differentiation modes disagree by 2.26e-06 relative -- so a large part
of the spectrum that the certificate integrates over is not measured at all.

This script answers three questions from the cached Jacobian, in seconds, and
writes them down:

1. **Where does ``g`` come from?** ``kappa = g/(1+g)``, so ``1 - kappa = 1/g``.
   If ``g`` is carried by singular directions below the pipeline's own
   resolution, then every digit of ``1 - kappa`` -- and every quantity derived
   from it, including ``kappa/(1-kappa)`` and any break-even SNR -- is fiction.
2. **Is the verdict a bound or a number?** With part of the spectrum
   unresolvable, kappa is an interval. The reportable end is the lower bound
   (``bounded`` convention); the naive truncation (``pinv``) sits outside the
   interval on the anti-conservative side and can invert a verdict. See
   ``cmc_inverse.evaluation.spectral_kappa``.
3. **What margin does the verdict have?** The floor at which the *lower bound*
   would fall below 0.95 and 0.5, expressed as a multiple of the measured
   forward-versus-reverse disagreement. That is "how much worse would the
   Jacobian have to be before this conclusion moved".

What this does not claim
------------------------
It does not assert that the declared floor is correct. ``--floor-ratio``
defaults to the *measured* disagreement between forward- and reverse-mode
differentiation of this model (PROJECT_STATUS_20260804.md 4.4), which is an
empirical property of this pipeline rather than a machine constant -- but it is
a declared input, recorded in the artefact, not a derived quantity.

Example::

    python -m cmc_inverse.scripts.run_kappa_truncation_audit \\
        --manifest data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \\
        --out outputs/kappa_truncation_20260813/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cmc_inverse.evaluation.spectral_kappa import (
    CONVENTION_MEANING,
    JacobianSpectrum,
    floor_at_which_kappa_falls_below,
    kappa_bracket,
    spectral_contributions,
    spectrum_from_jacobian,
    sub_floor_share_of_g,
)

# Measured disagreement between torch.func.jacfwd and the cached reverse-mode
# Jacobian for the same model at the same point (PROJECT_STATUS_20260804.md 4.4).
# An empirical property of this pipeline, not a machine constant.
FORWARD_REVERSE_DISAGREEMENT = 2.26e-06

_REFERENCE_SNR = 40.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument(
        "--floor-ratio",
        type=float,
        default=FORWARD_REVERSE_DISAGREEMENT,
        help=(
            "resolution floor as a fraction of the largest singular value. "
            "Default is the measured forward-versus-reverse differentiation "
            "disagreement for this model. A declared input, not a derived one."
        ),
    )
    parser.add_argument("--snr", type=float, default=_REFERENCE_SNR)
    parser.add_argument("--top-directions", type=int, default=8)
    parser.add_argument(
        "--kappa-star",
        type=float,
        default=0.05,
        help="the project's identification threshold; used only by the positive control.",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def _comparison_floors(primary: float) -> dict[str, float]:
    """Floors reported alongside the declared one, each with a stated origin."""

    return {
        "none": 0.0,
        "float64_gram_formation": float(np.sqrt(np.finfo(np.float64).eps)),
        "float32_storage": float(np.finfo(np.float32).eps),
        "declared_forward_reverse": float(primary),
    }


def _control_indices(spectrum: JacobianSpectrum, retained_rank: int) -> list[int]:
    """A ladder down the spectrum, plus the two directions straddling the floor."""

    n = spectrum.n_directions
    candidates = [0, 1, 2, 4, 9, 19, 39, retained_rank - 1, retained_rank, n - 1]
    return sorted({i for i in candidates if 0 <= i < n})


def eigen_direction_control(
    spectrum: JacobianSpectrum,
    *,
    prior_precision_diag: np.ndarray,
    sigma: float,
    floor_ratio: float,
    kappa_star: float,
) -> dict[str, Any]:
    """Does kappa ever return a small number under the same floor discipline?

    The six named estimands all sit at the prior. A statistic pinned at 1 by
    construction would look identical, so the certificate is not interpretable
    without a direction the data *does* determine, scored the same way, at the
    same sigma and the same floor. The leading right-singular vectors of ``J``
    are that control: they are the best-determined directions the likelihood
    has, and they are same-sigma by construction rather than being manufactured
    by an unrealistic SNR.

    Two properties make the control informative rather than circular:

    * for a resolved direction the bracket **collapses to a point** -- all of
      the contrast's energy is on retained directions, so no convention can
      disagree. A measured number, not a bound.
    * for a direction below the floor the bracket **opens to nearly [0, 1]**,
      which is the honest statement that it is unmeasured.

    ``n_directions_below_kappa_star`` recomputes the identified dimension from
    the lower bound. It is the same quantity as ``n_identified_B_raw`` in
    ``run_whitened_certificate.certificate_report`` -- the eigenvectors of the
    raw Fisher are the right singular vectors of ``J`` -- but reached by a
    different numerical route: SVD of ``J`` and the bounded convention, rather
    than ``eigh(J'J)`` and a least-squares solve. At the matched anchor both
    give **44** (sigma_sensitivity_20260813, SNR 40 column), which is an
    independent reproduction of the published raw-theta identified dimension.
    The published headline "40 of 152" is ``n_identified_A_log``, a *different*
    quantity computed in log coordinates; do not compare it with this one.
    """

    retained_rank = spectrum.rank_above(floor_ratio)
    rows: list[dict[str, Any]] = []
    for index in _control_indices(spectrum, retained_rank):
        direction = spectrum.right_vectors_t[index].copy()
        bracket = kappa_bracket(
            spectrum,
            contrast=direction,
            prior_precision_diag=prior_precision_diag,
            sigma=sigma,
            floor_ratio=floor_ratio,
        )
        rows.append(
            {
                "eigen_index": index,
                "singular_value": float(spectrum.singular_values[index]),
                "singular_value_ratio": float(spectrum.singular_values[index] / spectrum.largest),
                "below_floor": bool(index >= retained_rank),
                "kappa_lower_bound": bracket.lower,
                "kappa_upper_bound": bracket.upper,
                "kappa_pinv_trap": bracket.pinv,
                "bracket_width": bracket.upper - bracket.lower,
                "dropped_prior_energy_fraction": bracket.dropped_prior_energy_fraction,
            }
        )

    # Identified dimension from the lower bound, over the whole spectrum.
    lower_bounds = np.array(
        [
            kappa_bracket(
                spectrum,
                contrast=spectrum.right_vectors_t[i].copy(),
                prior_precision_diag=prior_precision_diag,
                sigma=sigma,
                floor_ratio=floor_ratio,
            ).lower
            for i in range(spectrum.n_directions)
        ],
        dtype=np.float64,
    )
    smallest = float(np.min(lower_bounds))
    return {
        "purpose": (
            "same-sigma, same-floor positive control: the leading right-singular "
            "directions of J. If kappa never returns a small number here, the "
            "statistic has no dynamic range at this operating point and none of "
            "the estimand rows are interpretable."
        ),
        "kappa_star": float(kappa_star),
        "retained_rank": retained_rank,
        "rows": rows,
        "smallest_kappa_lower_bound": smallest,
        "argmin_eigen_index": int(np.argmin(lower_bounds)),
        # ``<=`` matches the published gate in certificate_report, so the count
        # is comparable to n_identified_B_raw without an off-by-one.
        "n_directions_below_kappa_star": int(np.count_nonzero(lower_bounds <= kappa_star)),
        "n_identified_B_raw_equivalent": True,
        "control_returns_small_kappa": bool(smallest < kappa_star),
    }


def audit_estimand(
    spectrum: JacobianSpectrum,
    *,
    name: str,
    contrast: np.ndarray,
    prior_precision_diag: np.ndarray,
    sigma: float,
    floors: dict[str, float],
    primary_floor: float,
    top_directions: int,
) -> dict[str, Any]:
    brackets = {
        label: kappa_bracket(
            spectrum,
            contrast=contrast,
            prior_precision_diag=prior_precision_diag,
            sigma=sigma,
            floor_ratio=ratio,
        ).as_dict()
        for label, ratio in floors.items()
    }
    contributions = [
        {
            "index": d.index,
            "singular_value": d.singular_value,
            "singular_value_ratio": d.singular_value_ratio,
            "share_of_g": d.share_of_g,
            "below_floor": d.below_floor,
        }
        for d in spectral_contributions(
            spectrum,
            contrast=contrast,
            prior_precision_diag=prior_precision_diag,
            sigma=sigma,
            floor_ratio=primary_floor,
            top=top_directions,
        )
    ]
    margins: dict[str, Any] = {}
    for target in (0.95, 0.5):
        flip = floor_at_which_kappa_falls_below(
            spectrum,
            contrast=contrast,
            prior_precision_diag=prior_precision_diag,
            sigma=sigma,
            target_kappa=target,
        )
        margins[f"floor_for_kappa_below_{target:g}"] = flip
        margins[f"margin_over_declared_floor_at_{target:g}"] = (
            None if flip is None or primary_floor <= 0.0 else flip / primary_floor
        )
    return {
        "estimand": name,
        "brackets_by_floor": brackets,
        "sub_floor_share_of_g": sub_floor_share_of_g(
            spectrum,
            contrast=contrast,
            prior_precision_diag=prior_precision_diag,
            sigma=sigma,
            floor_ratio=primary_floor,
        ),
        "top_contributions_to_g": contributions,
        "verdict_margin": margins,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.evaluation.jacobian_cache import load_cached_jacobian
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.scripts.run_eic_stage0 import contrast_scale0_contraction

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cached = load_cached_jacobian(args.jacobian_cache, manifest["jacobian_cache_key"])
    if cached is None:
        raise SystemExit(
            f"no cached Jacobian for key {manifest['jacobian_cache_key']}; "
            "run run_matched_jacobian.py first"
        )
    jac, signal_std, theta_raw, n_regions = cached
    sigma = float(signal_std) / float(args.snr)

    stored_is_float32 = bool(np.array_equal(jac, jac.astype(np.float32).astype(np.float64)))
    spectrum = spectrum_from_jacobian(jac)
    prior_raw = local_theta_prior_precision_diag(n_regions)
    floors = _comparison_floors(float(args.floor_ratio))

    print(
        f"J {jac.shape} from cache key {manifest['jacobian_cache_key']}; "
        f"sigma={sigma:.6f} at SNR {args.snr:g}",
        flush=True,
    )
    print(
        f"s_max {spectrum.largest:.6e}  s_min {spectrum.singular_values[-1]:.6e}  "
        f"cond(J) {spectrum.largest / max(float(spectrum.singular_values[-1]), 1e-300):.4e}",
        flush=True,
    )
    print(f"every entry exactly float32-representable: {stored_is_float32}", flush=True)
    print("retained rank by floor:", flush=True)
    for label, ratio in floors.items():
        print(
            f"   {label:<26} ratio {ratio:.4e}  rank "
            f"{spectrum.rank_above(ratio):3d} of {spectrum.n_directions}",
            flush=True,
        )

    # The Gram path is what produced every published number. It must agree with
    # the SVD path on kappa at the published precision (1e-4) -- if it does not,
    # this script is computing a different object. It is *expected* to disagree
    # wildly on 1 - kappa, and that disagreement is the finding, not a failure.
    gram = jac.T @ jac
    gram = 0.5 * (gram + gram.T)
    agreement: list[dict[str, Any]] = []
    for name, func in EI_ESTIMANDS.items():
        contrast = func.raw_gradient(theta_raw)
        production = float(
            contrast_scale0_contraction(gram / (sigma * sigma), prior_raw, contrast, rcond=1e-8)
        )
        exact = kappa_bracket(
            spectrum,
            contrast=contrast,
            prior_precision_diag=prior_raw,
            sigma=sigma,
            floor_ratio=0.0,
        ).lower
        if abs(production - exact) > 1e-4:
            raise SystemExit(
                f"the SVD path and the published Gram path disagree on kappa for "
                f"{name} by {abs(production - exact):.3e} at the published "
                "precision; this script is not computing the certificate"
            )
        agreement.append(
            {
                "estimand": name,
                "kappa_production_gram_path": production,
                "kappa_svd_path": exact,
                "one_minus_kappa_production": 1.0 - production,
                "one_minus_kappa_svd": 1.0 - exact,
                "one_minus_kappa_ratio": (
                    (1.0 - production) / (1.0 - exact) if exact < 1.0 else float("inf")
                ),
            }
        )
    print(
        f"\nagreement check: SVD and Gram paths match on kappa to 1e-4 for all "
        f"{len(agreement)} estimands",
        flush=True,
    )

    per_estimand = [
        audit_estimand(
            spectrum,
            name=name,
            contrast=func.raw_gradient(theta_raw),
            prior_precision_diag=prior_raw,
            sigma=sigma,
            floors=floors,
            primary_floor=float(args.floor_ratio),
            top_directions=int(args.top_directions),
        )
        for name, func in EI_ESTIMANDS.items()
    ]

    control = eigen_direction_control(
        spectrum,
        prior_precision_diag=prior_raw,
        sigma=sigma,
        floor_ratio=float(args.floor_ratio),
        kappa_star=float(args.kappa_star),
    )

    _print_tables(per_estimand, floors, float(args.floor_ratio))
    _print_control(control)

    payload = {
        "meta": {
            "script": "run_kappa_truncation_audit.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "manifest": str(args.manifest),
            "jacobian_cache_key": manifest["jacobian_cache_key"],
            "observable_signal_std": float(signal_std),
            "snr": float(args.snr),
            "sigma": sigma,
            "jacobian_shape": list(jac.shape),
            "jacobian_entries_exactly_float32_representable": stored_is_float32,
            "largest_singular_value": spectrum.largest,
            "smallest_singular_value": float(spectrum.singular_values[-1]),
            "condition_number_J": float(
                spectrum.largest / max(float(spectrum.singular_values[-1]), 1e-300)
            ),
            "declared_floor_ratio": float(args.floor_ratio),
            "declared_floor_origin": (
                "measured forward- versus reverse-mode differentiation disagreement "
                "for this model; an empirical property of this pipeline"
            ),
            "floors": floors,
            "retained_rank_by_floor": {
                label: spectrum.rank_above(ratio) for label, ratio in floors.items()
            },
            "convention_meaning": CONVENTION_MEANING,
            "reportable": (
                "kappa_lower_bound under the 'bounded' convention at the declared "
                "floor. kappa is an interval, not a point, while part of the "
                "spectrum is unresolvable."
            ),
            "not_a_claim": (
                "This script does not assert a correct resolution floor, and does "
                "not assert that unresolved directions carry no information. It "
                "bounds kappa given a declared floor."
            ),
        },
        "svd_versus_gram_agreement": agreement,
        "eigen_direction_positive_control": control,
        "per_estimand": per_estimand,
    }
    out_path = args.out / "kappa_truncation_audit.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


def _print_tables(
    per_estimand: list[dict[str, Any]],
    floors: dict[str, float],
    primary_floor: float,
) -> None:
    labels = list(floors)
    print("\n" + "=" * 108)
    print("kappa LOWER BOUND ('bounded' convention) by resolution floor -- the reportable number")
    print("=" * 108)
    print(f"{'estimand':<38}" + "".join(f"{lab[:14]:>17}" for lab in labels))
    for row in per_estimand:
        cells = "".join(
            f"{float(row['brackets_by_floor'][lab]['kappa_lower_bound']):>17.6f}" for lab in labels
        )
        print(f"{str(row['estimand'])[:37]:<38}{cells}")

    print("\n" + "=" * 108)
    print("kappa under the pinv convention -- NOT reportable; shown so it can be recognised")
    print("=" * 108)
    print(f"{'estimand':<38}" + "".join(f"{lab[:14]:>17}" for lab in labels))
    for row in per_estimand:
        cells = "".join(
            f"{float(row['brackets_by_floor'][lab]['kappa_pinv_trap']):>17.6f}" for lab in labels
        )
        print(f"{str(row['estimand'])[:37]:<38}{cells}")

    print("\n" + "=" * 108)
    print(f"share of g from directions at or below the declared floor ({primary_floor:.3e})")
    print("and how much worse J would have to be to move the verdict")
    print("=" * 108)
    print(
        f"{'estimand':<38}{'sub-floor share':>18}{'floor@k<0.95':>16}"
        f"{'x margin':>12}{'floor@k<0.5':>16}{'x margin':>12}"
    )
    for row in per_estimand:
        margin = row["verdict_margin"]

        def fmt(key: str, width: int, spec: str) -> str:
            value = margin[key]
            return f"{'--':>{width}}" if value is None else f"{float(value):>{width}{spec}}"

        print(
            f"{str(row['estimand'])[:37]:<38}"
            f"{float(row['sub_floor_share_of_g']):>18.6f}"
            f"{fmt('floor_for_kappa_below_0.95', 16, '.4g')}"
            f"{fmt('margin_over_declared_floor_at_0.95', 12, '.3g')}"
            f"{fmt('floor_for_kappa_below_0.5', 16, '.4g')}"
            f"{fmt('margin_over_declared_floor_at_0.5', 12, '.3g')}"
        )
    print(
        "\n'x margin' is the flip floor divided by the declared floor: the factor by "
        "which the\nJacobian's accuracy would have to degrade before that verdict "
        "changed. A sub-floor share\nnear 1 means 1 - kappa is round-off and must "
        "never be quoted, whatever kappa itself does."
    )


def _print_control(control: dict[str, Any]) -> None:
    print("\n" + "=" * 108)
    print("POSITIVE CONTROL: leading right-singular directions of J, same sigma, same floor")
    print("=" * 108)
    print(
        f"{'eigen index':>12}{'s_i':>14}{'s_i/s_max':>13}{'below floor':>13}"
        f"{'kappa lower':>14}{'kappa upper':>14}{'width':>12}{'pinv':>12}"
    )
    for row in control["rows"]:
        print(
            f"{int(row['eigen_index']):>12}"
            f"{float(row['singular_value']):>14.4e}"
            f"{float(row['singular_value_ratio']):>13.3e}"
            f"{str(bool(row['below_floor'])):>13}"
            f"{float(row['kappa_lower_bound']):>14.6f}"
            f"{float(row['kappa_upper_bound']):>14.6f}"
            f"{float(row['bracket_width']):>12.2e}"
            f"{float(row['kappa_pinv_trap']):>12.6f}"
        )
    kappa_star = float(control["kappa_star"])
    verdict = "PASS" if control["control_returns_small_kappa"] else "FAIL"
    print(
        f"\nsmallest kappa lower bound over all {control['retained_rank']} resolved "
        f"directions: {float(control['smallest_kappa_lower_bound']):.3e} "
        f"at eigen index {int(control['argmin_eigen_index'])}"
    )
    print(
        f"directions with kappa lower bound < kappa* = {kappa_star:g}: "
        f"{int(control['n_directions_below_kappa_star'])}"
    )
    print(f"control_returns_small_kappa: {verdict}")
    if verdict == "FAIL":
        print(
            "\nWARNING: kappa never returns a small value, even on the best-determined\n"
            "directions the likelihood has. At this operating point the statistic has no\n"
            "demonstrated dynamic range, and the estimand rows above cannot be\n"
            "distinguished from a quantity pinned at 1 by construction. Do not report them."
        )
    else:
        print(
            "\nA resolved direction has bracket width ~0: it is measured, not bounded.\n"
            "A sub-floor direction has width ~1: honestly unmeasured. The contrast\n"
            "between those two rows is what makes the estimand table interpretable."
        )


if __name__ == "__main__":
    raise SystemExit(main())
