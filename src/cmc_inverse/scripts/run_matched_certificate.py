"""The matched-geometry estimability certificate. Isotropic noise, primary result.

Isotropic is the *primary* noise model here on evidence, not by default. The
subject-split cross-validation in ``run_covariance_validation.py`` rejected every
empirical candidate under its predeclared gates: the best of them
(``freqblock_shrink0.01``) improves the held-out shape likelihood by 0.46
nats/feature on average but does so on only 3 of 5 subject folds, so the sign of
the benefit depends on which subjects are held out. Under §6 of the design note
that means empirical feature-space whitening is not supported by these twenty
recordings, and the certificate is reported isotropic with the structured arms
recorded as failed sensitivity analyses.

What is matched here
--------------------
* electrodes: 16 named GSN-HydroCel-129 sites, verified against the channel
  certificate by hash before anything is computed;
* reference: ``R = S(I - 11'/128)`` applied through the same code path as the
  recordings;
* forward model: fsaverage BEM, fixed surface-normal orientations, eight aparc
  sources;
* operating point: drive 0.5 ms^-1, self-gain 1.6875 -- inside both pre-declared
  admissibility gates.

A confound this script refuses to hide
--------------------------------------
The legacy Jacobian ``35176678edc0343e`` differs from the matched one in **two**
ways at once: a random lead field *and* an inadmissible operating point (drive
0.0, self-gain 33.75). Any comparison between them therefore measures geometry
and operating point together and can attribute neither. It is computed when
``--legacy-jacobian`` is given, and labelled ``confounded_two_factor`` in the
artifact. Isolating the geometry effect needs a random-lead-field Jacobian at the
*same* admissible operating point, which is a separate ~80 minute run.

Example::

    python3 -m cmc_inverse.scripts.run_matched_certificate \\
        --certificate data/derived/channel_certificate_20260804/channel_certificate.json \\
        --leadfield data/derived/matched_leadfield_20260804/ \\
        --manifest data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \\
        --out outputs/matched_certificate_20260804/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.evaluation.jacobian_cache import load_cached_jacobian
from cmc_inverse.evaluation.noise_covariance import (
    StructuredNoise,
    whitened_fisher,
)
from cmc_inverse.scripts.run_whitened_certificate import (
    _tau_plane,
    certificate_report,
    geometry_comparison,
)


def matrix_health(matrix: NDArray[np.float64], *, name: str) -> dict[str, Any]:
    """Dimensions, dtype, finiteness, symmetry and PSD, reported not assumed."""

    m = np.asarray(matrix)
    symmetry = float(np.abs(m - m.T).max())
    scale = float(np.abs(m).max())
    eigenvalues = np.linalg.eigvalsh(0.5 * (m + m.T))
    return {
        "name": name,
        "shape": list(m.shape),
        "dtype": str(m.dtype),
        "all_finite": bool(np.all(np.isfinite(m))),
        "max_abs_asymmetry": symmetry,
        "relative_asymmetry": symmetry / scale if scale > 0 else 0.0,
        "min_eigenvalue": float(eigenvalues.min()),
        "max_eigenvalue": float(eigenvalues.max()),
        "is_psd_to_tolerance": bool(eigenvalues.min() >= -1e-9 * max(scale, 1.0)),
        "trace": float(np.trace(m)),
        "condition_number_nonzero": (
            float(eigenvalues.max() / eigenvalues[eigenvalues > 0].min())
            if np.any(eigenvalues > 0)
            else float("inf")
        ),
    }


def principal_angles(a: NDArray[np.float64], b: NDArray[np.float64]) -> list[float]:
    """Principal angles in degrees between two subspaces given by column bases."""

    if a.shape[1] == 0 or b.shape[1] == 0:
        return []
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    singular = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return [
        float(np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))) for s in np.clip(singular, -1.0, 1.0)
    ]


def top_eigenvectors(matrix: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    _, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    return np.ascontiguousarray(vectors[:, -k:])


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--leadfield", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="matched_jacobian_manifest.json from run_matched_jacobian",
    )
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument(
        "--legacy-jacobian",
        default=None,
        help="optional legacy cache key for the confounded geometry comparison; "
        "differs in BOTH lead field and operating point",
    )
    parser.add_argument(
        "--structured-sensitivity",
        action="store_true",
        help="also report the failed structured candidates as a sensitivity arm",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--sensitivity-ranks", type=int, nargs="+", default=[10, 30])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    # ---- 1. gates ---------------------------------------------------------- #
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

    space = channel_space_from_certificate(args.certificate)
    lead_meta = json.loads(
        (args.leadfield / "matched_leadfield_metadata.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    for label, expected, got in (
        (
            "channel ordering",
            space.ordering_sha256(),
            manifest["geometry"]["channel_ordering_sha256"],
        ),
        (
            "reference operator",
            space.reference_operator_sha256(),
            manifest["geometry"]["reference_operator_sha256"],
        ),
        (
            "lead field ordering",
            lead_meta["channel_space"]["ordering_sha256"],
            manifest["geometry"]["channel_ordering_sha256"],
        ),
    ):
        if expected != got:
            raise SystemExit(
                f"{label} hash mismatch between certificate and Jacobian manifest: "
                f"{expected} != {got}. Refusing to compute."
            )
    print(
        f"gates passed: {space.n_selected} certified channels, "
        f"label set {lead_meta['spec']['label_set_name']}, "
        f"key {manifest['jacobian_cache_key']}"
    )

    # ---- 2. the matched Jacobian ------------------------------------------- #
    cached = load_cached_jacobian(args.jacobian_cache, manifest["jacobian_cache_key"])
    if cached is None:
        raise SystemExit(
            f"no cached Jacobian for key {manifest['jacobian_cache_key']}; "
            "run run_matched_jacobian.py first"
        )
    jac, signal_std, theta_raw, n_regions = cached
    sigma = signal_std / 40.0
    if abs(sigma - manifest["sigma"]) > 1e-9 * max(abs(sigma), 1.0):
        raise SystemExit(
            f"sigma from cache ({sigma}) disagrees with the manifest "
            f"({manifest['sigma']}); the cache and the manifest are inconsistent"
        )
    print(f"matched Jacobian {jac.shape}  signal_std={signal_std:.6f}  sigma={sigma:.6f}")

    fisher = whitened_fisher(jac, StructuredNoise.isotropic(jac.shape[0], sigma))
    health = matrix_health(fisher, name="matched_isotropic")
    print(
        f"Fisher {health['shape']}  PSD={health['is_psd_to_tolerance']}  "
        f"rel asymmetry={health['relative_asymmetry']:.2e}  "
        f"trace={health['trace']:.6e}"
    )

    # ---- 3. the certificate ------------------------------------------------ #
    print("\ncomputing Analysis A (log, primary) and Analysis B (raw) ...", flush=True)
    report = certificate_report(
        fisher,
        theta_raw=theta_raw,
        n_regions=n_regions,
        kappa_star=args.kappa_star,
        rcond=args.rcond,
    )
    basis_raw = report.pop("_basis_b_raw")
    tau = _tau_plane(fisher, theta_raw)

    print(
        f"identified  A(log) {report['n_identified_A_log']}   "
        f"B(raw) {report['n_identified_B_raw']}   of {jac.shape[1]}"
    )
    print(
        f"tau-plane nearest landmark: {tau['nearest_landmark']}  "
        f"(eigenvalue ratio {tau['eigenvalue_ratio']:.1f})"
    )

    print(
        f"\n{'estimand':<40s} {'1-kappa':>13s} {'kappa/(1-kappa)':>17s} "
        f"{'rho_A':>7s} {'nearest axis':>34s}"
    )
    print("-" * 116)
    for row in report["rows"]:
        if not row["is_ei_estimand"]:
            continue
        top = row["A_dstar_identity"][0] if row["A_dstar_identity"] else {}
        print(
            f"{row['estimand']:<40s} {row['one_minus_kappa_target']:13.6e} "
            f"{row['data_over_prior_variance']:17.6e} {row['A_rho_log']:7.3f} "
            f"{top.get('axis', '-'):>26s} {top.get('abs_cosine', float('nan')):7.3f}"
        )

    payload: dict[str, Any] = {
        "meta": {
            "script": "run_matched_certificate.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "certificate": str(args.certificate),
            "leadfield_dir": str(args.leadfield),
            "manifest": str(args.manifest),
            "jacobian_cache_key": manifest["jacobian_cache_key"],
            "jacobian_shape": list(jac.shape),
            "n_params": int(jac.shape[1]),
            "sigma": sigma,
            "observable_signal_std": signal_std,
            "sigma_convention": "sigma = observable_signal_std / 40",
            "kappa_star": args.kappa_star,
            "rcond": args.rcond,
            "operating_point": manifest["operating_point"],
            "geometry": manifest["geometry"],
            "selected_channels": list(space.selected_names),
            "label_set": lead_meta["spec"]["label_set_name"],
            "source_labels": lead_meta["spec"]["label_names"],
            "noise_model": "isotropic",
            "why_isotropic_is_primary": (
                "every empirical covariance candidate failed the predeclared "
                "subject-split gates in run_covariance_validation.py; the best "
                "(freqblock_shrink0.01) beat the diagonal baseline by 0.46 "
                "nats/feature on average but on only 3 of 5 subject folds, so the "
                "sign of the benefit depends on which subjects are held out"
            ),
            "kappa_reporting_convention": (
                "kappa is numerically indistinguishable from one at the reported "
                "precision; 1-kappa is quoted unrounded and kappa/(1-kappa) is the "
                "stable form -- data-alone variance divided by prior variance"
            ),
        },
        "matrix_health": health,
        "certificate": report,
        "tau_plane": tau,
    }

    # ---- 4. optional: the confounded legacy comparison --------------------- #
    if args.legacy_jacobian:
        legacy = load_cached_jacobian(args.jacobian_cache, args.legacy_jacobian)
        if legacy is None:
            print(f"\n(legacy key {args.legacy_jacobian} not in cache; skipped)")
        else:
            legacy_jac, legacy_std, _, _ = legacy
            legacy_sigma = legacy_std / 40.0
            legacy_fisher = whitened_fisher(
                legacy_jac, StructuredNoise.isotropic(legacy_jac.shape[0], legacy_sigma)
            )
            comparison = geometry_comparison(legacy_fisher, fisher, basis_raw)
            comparison["angles_top20_deg"] = principal_angles(
                top_eigenvectors(legacy_fisher, 20), top_eigenvectors(fisher, 20)
            )
            comparison["INTERPRETATION"] = (
                "CONFOUNDED, TWO FACTORS. The legacy Jacobian differs from the "
                "matched one in both the lead field (random vs fsaverage BEM on "
                "certified electrodes) and the operating point (drive 0.0 and "
                "self-gain 33.75, both pre-declared inadmissible, vs drive 0.5 and "
                "self-gain 1.6875). This comparison cannot attribute any difference "
                "to geometry. Isolating geometry requires a random-lead-field "
                "Jacobian at the matched operating point."
            )
            payload["confounded_two_factor_legacy_comparison"] = comparison
            print("\nlegacy comparison (CONFOUNDED -- geometry AND operating point):")
            print(
                f"  trace ratio {comparison['trace_ratio']:.4f}   "
                f"top-10 overlap {comparison.get('top10_subspace_overlap', float('nan')):.4f}"
            )

    # ---- 5. optional: failed structured candidates as sensitivity ---------- #
    if args.structured_sensitivity:
        if args.data_root is None:
            raise SystemExit("--structured-sensitivity requires --data-root")
        from cmc_inverse.eeg.hbn_loader import load_subject_features
        from cmc_inverse.evaluation.noise_covariance import (
            CsdFeatureLayout,
            dead_feature_mask,
            estimate_structured_noise,
            resample_over_frequency,
        )

        band = tuple(manifest["band_hz"])
        per_subject, emp_freqs = load_subject_features(
            args.data_root,
            space,
            win_sec=2.0,
            band=band,
            standardise="demean",
        )
        pooled = np.concatenate(list(per_subject.values()), axis=0)
        emp_layout = CsdFeatureLayout(
            n_channels=space.n_selected, n_freqs=int(emp_freqs.size), order="pair_major"
        )
        n_obs = jac.shape[0]
        model_freqs = np.asarray(
            json.loads(json.dumps(manifest.get("model_frequencies", []))), dtype=np.float64
        )
        if model_freqs.size == 0:
            dt = 1.0
            grid = np.fft.rfftfreq(int(manifest["n_steps"]) + 1, d=dt / 1000.0)
            model_freqs = grid[(grid >= band[0]) & (grid <= band[1])]
        model_layout = CsdFeatureLayout(
            n_channels=space.n_selected, n_freqs=int(model_freqs.size), order="freq_major"
        )
        if model_layout.n_features != n_obs:
            raise SystemExit(
                f"model layout implies {model_layout.n_features} features, Jacobian has {n_obs}"
            )
        arms: dict[str, Any] = {
            "STATUS": (
                "FAILED VALIDATION. Reported for sensitivity only. Every candidate "
                "here failed the predeclared subject-split gates; none may be used "
                "to support a claim."
            )
        }
        for rank in args.sensitivity_ranks:
            noise, diagnostics = estimate_structured_noise(
                pooled,
                rank=rank,
                scale=sigma,
                alive=~dead_feature_mask(emp_layout),
                residual_floor=1e-3,
            )
            bridged = resample_over_frequency(
                noise,
                source_layout=emp_layout,
                source_freqs=emp_freqs,
                target_layout=model_layout,
                target_freqs=model_freqs,
                residual_floor=1e-3,
            )
            structured = whitened_fisher(jac, bridged)
            arm_report = certificate_report(
                structured,
                theta_raw=theta_raw,
                n_regions=n_regions,
                kappa_star=args.kappa_star,
                rcond=args.rcond,
            )
            arm_report.pop("_basis_b_raw")
            arms[f"pooled_rank{rank}"] = {
                "noise_diagnostics": diagnostics,
                "matrix_health": matrix_health(structured, name=f"pooled_rank{rank}"),
                "geometry_vs_isotropic": geometry_comparison(fisher, structured, basis_raw),
                "certificate": arm_report,
                "tau_plane": _tau_plane(structured, theta_raw),
            }
            print(
                f"\nsensitivity arm pooled_rank{rank} (FAILED VALIDATION): "
                f"A(log) {arm_report['n_identified_A_log']}  "
                f"tau {arms[f'pooled_rank{rank}']['tau_plane']['nearest_landmark']}"
            )
        payload["structured_sensitivity_failed_validation"] = arms

    np.save(args.out / "fisher_matched_isotropic.npy", fisher)
    out_path = args.out / "matched_certificate.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
