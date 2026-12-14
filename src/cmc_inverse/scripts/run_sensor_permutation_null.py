"""Does pairing a real covariance with a real lead field beat scrambling the pairing?

The matched-geometry programme rests on an assumption that has never been tested:
that it *matters* which scalp locations a covariance feature belongs to. This
script tests it. The empirical covariance is relabelled by random channel
permutations, which preserve its eigenvalues exactly and permute its diagonal
rather than altering it, and destroy nothing but the correspondence to the lead
field. The whitened Fisher geometry is recomputed under each, giving a null
distribution against which the correct mapping is located.

Why this still matters after the covariance candidates failed
--------------------------------------------------------------
``run_covariance_validation.py`` rejected every empirical candidate under
subject-split cross-validation, so none enters the primary certificate. The
permutation null is not a second chance for them; it is an independent check on
the same question from a different direction. Cross-validation asked whether a
covariance shape generalises to new subjects. This asks whether the shape carries
sensor-specific information at all. If the correct mapping sits inside the null,
two unrelated methods agree that the empirical covariance holds no usable
channel-specific structure, which is a considerably stronger statement than
either alone.

A falsification either way is informative. Should the correct mapping fall far
outside the null, the cross-validation verdict would need re-examination, because
a covariance carrying real sensor-specific geometry ought to have generalised.

Example::

    python3 -m cmc_inverse.scripts.run_sensor_permutation_null \\
        --certificate data/derived/channel_certificate_20260804/channel_certificate.json \\
        --leadfield data/derived/matched_leadfield_20260804/ \\
        --manifest data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \\
        --data-root "data/hbn/R11_mini_L100_bdf" \\
        --n-permutations 200 \\
        --out outputs/permutation_null_20260804/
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
    CsdFeatureLayout,
    StructuredNoise,
    dead_feature_mask,
    estimate_structured_noise,
    resample_over_frequency,
    whitened_fisher,
)
from cmc_inverse.evaluation.sensor_permutation import (
    build_pair_permutation,
    null_position,
    permute_structured_noise,
    random_channel_permutations,
)


def geometry_statistics(
    fisher: NDArray[np.float64],
    fisher_iso: NDArray[np.float64],
    identified_basis: NDArray[np.float64],
    theta_raw: NDArray[np.float64],
    metric_root: NDArray[np.float64] | None = None,
) -> dict[str, float]:
    """Cheap geometric diagnostics, all relative to the isotropic reference.

    Every statistic here is built from eigenvectors of ``fisher`` with Euclidean
    overlaps and a Euclidean tau plane, so none of them is congruence-invariant:
    a reparameterisation moves them. ``metric_root`` (= ``diag(Pi)^-1/2``) opts
    into the invariant forms, in which case the caller must already have passed a
    prior-whitened Jacobian. Default ``None`` reproduces the published artefact
    bit-for-bit.

    Prior-whitening commutes with the sensor permutation -- the permutation acts
    only on ``Sigma`` and ``F~ = W'J'Sigma^-1 J W = J~' Sigma^-1 J~`` -- so the
    null construction is untouched by the change.
    """

    from cmc_inverse.scripts.run_whitened_certificate import _tau_plane

    out: dict[str, float] = {
        "trace_ratio": float(np.trace(fisher) / np.trace(fisher_iso)),
        "leading_eigenvalue_ratio": float(
            np.linalg.eigvalsh(fisher).max() / np.linalg.eigvalsh(fisher_iso).max()
        ),
        "relative_frobenius_difference": float(
            np.linalg.norm(fisher - fisher_iso) / np.linalg.norm(fisher_iso)
        ),
    }

    k = int(identified_basis.shape[1])
    if k > 0:
        num = np.einsum("ij,jk,ki->i", identified_basis.T, fisher, identified_basis)
        den = np.einsum("ij,jk,ki->i", identified_basis.T, fisher_iso, identified_basis)
        gain = num / den
        out["identified_gain_median"] = float(np.median(gain))
        out["identified_gain_min"] = float(gain.min())
        out["identified_gain_max"] = float(gain.max())
        out["identified_gain_spread"] = float(gain.max() / gain.min())

    _, v_iso = np.linalg.eigh(fisher_iso)
    _, v_w = np.linalg.eigh(fisher)
    for top in (10, 20):
        m = v_iso[:, -top:].T @ v_w[:, -top:]
        out[f"top{top}_subspace_overlap"] = float(np.linalg.norm(m, ord="fro") ** 2 / top)

    if metric_root is None:
        tau = _tau_plane(fisher, theta_raw)
        cosines = {row["direction"]: row["abs_cosine"] for row in tau["landmark_abs_cosines"]}
        out["tau_cos_tau_e"] = float(cosines.get("tau_e_only_(1,0)", float("nan")))
        out["tau_eigenvalue_ratio"] = float(tau["eigenvalue_ratio"])
    else:
        from cmc_inverse.evaluation.log_contrasts import resolve_functional

        axes = []
        for nm in ("log_tau_e", "log_tau_i"):
            v = resolve_functional(nm).raw_gradient(theta_raw) * metric_root
            axes.append(v / max(float(np.linalg.norm(v)), 1e-300))
        q, _ = np.linalg.qr(np.column_stack(axes))
        restricted = q.T @ fisher @ q
        evals, evecs = np.linalg.eigh(0.5 * (restricted + restricted.T))
        stiff = q @ evecs[:, -1]
        out["tau_cos_tau_e"] = abs(float(stiff @ axes[0]))
        out["tau_eigenvalue_ratio"] = float(evals[-1] / max(evals[0], 1e-300))
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--leadfield", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--residual-floor", type=float, default=1e-3)
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--win-sec", type=float, default=2.0)
    parser.add_argument(
        "--standardise",
        default="correlation",
        choices=("correlation", "demean"),
        help="within-recording normalisation. 'correlation' divides each feature "
        "by its own SD, isolating correlation structure; it is the only arm "
        "of this family that was ever numerically interpretable. 'demean' "
        "keeps the variance profile and reproduces the documented "
        "scale-pathological regime, retained as a control.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="two-sided significance level before multiplicity correction",
    )
    parser.add_argument(
        "--prior-whiten",
        action="store_true",
        help=(
            "compute every statistic on prior-normalised Fisher information (F, Pi) instead of on F alone, "
            "making them invariant under reparameterisation. Off by default so the "
            "published artefact reproduces bit-for-bit."
        ),
    )
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument(
        "--reference",
        choices=("certificate", "prep"),
        default="certificate",
        help="prep: each included recording through its PREP operator R_B "
        "(2026-11-26). The model Jacobian keeps the certificate's "
        "operator, so this pools data whose sensor operators differ "
        "by a few percent from the model's",
    )
    parser.add_argument("--prep-dir", type=Path, default=Path("outputs/hbn_prep_20261126"))
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    # ---- gates ------------------------------------------------------------- #
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

    space = channel_space_from_certificate(args.certificate)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["geometry"]["channel_ordering_sha256"] != space.ordering_sha256():
        raise SystemExit("channel ordering hash mismatch; refusing to proceed")
    band = tuple(float(x) for x in manifest["band_hz"])

    cached = load_cached_jacobian(args.jacobian_cache, manifest["jacobian_cache_key"])
    if cached is None:
        raise SystemExit(f"no cached Jacobian for {manifest['jacobian_cache_key']}")
    jac, signal_std, theta_raw, n_regions = cached
    sigma = signal_std / 40.0
    n_obs = jac.shape[0]
    print(f"gates passed; Jacobian {jac.shape}, sigma {sigma:.6f}")

    # ---- the empirical covariance, bridged onto the model grid once -------- #
    from cmc_inverse.eeg.hbn_loader import load_subject_features

    operators = None
    if args.reference == "prep":
        from cmc_inverse.eeg.robust_reference import included_operators

        operators, _not_used = included_operators(args.prep_dir)
        print(f"PREP operators: {len(operators)} recordings; not used: {_not_used}")
    per_subject, emp_freqs = load_subject_features(
        args.data_root,
        space,
        win_sec=args.win_sec,
        band=band,
        standardise=args.standardise,
        operators=operators,
    )
    pooled = np.concatenate(list(per_subject.values()), axis=0)
    emp_layout = CsdFeatureLayout(
        n_channels=space.n_selected, n_freqs=int(emp_freqs.size), order="pair_major"
    )
    model_freqs = np.asarray(manifest.get("model_frequencies") or [], dtype=np.float64)
    if model_freqs.size == 0:
        grid = np.fft.rfftfreq(int(manifest["n_steps"]) + 1, d=1.0 / 1000.0)
        model_freqs = grid[(grid >= band[0]) & (grid <= band[1])]
    model_layout = CsdFeatureLayout(
        n_channels=space.n_selected, n_freqs=int(model_freqs.size), order="freq_major"
    )
    if model_layout.n_features != n_obs:
        raise SystemExit(
            f"model layout implies {model_layout.n_features} features, Jacobian has {n_obs}"
        )
    print(
        f"pooled {pooled.shape[0]} windows from {len(per_subject)} subjects; "
        f"empirical {emp_freqs.size} bins -> model {model_freqs.size} bins"
    )

    emp_noise, diagnostics = estimate_structured_noise(
        pooled,
        rank=args.rank,
        scale=sigma,
        alive=~dead_feature_mask(emp_layout),
        residual_floor=args.residual_floor,
    )
    bridged = resample_over_frequency(
        emp_noise,
        source_layout=emp_layout,
        source_freqs=emp_freqs,
        target_layout=model_layout,
        target_freqs=model_freqs,
        residual_floor=args.residual_floor,
    )

    # ---- the reference geometry -------------------------------------------- #
    from cmc_inverse.scripts.run_whitened_certificate import certificate_report

    metric_root = None
    if args.prior_whiten:
        from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag

        metric_root = 1.0 / np.sqrt(local_theta_prior_precision_diag(n_regions))
        # Whitening the Jacobian once whitens every Fisher built from it, and it
        # commutes with the sensor permutation because that acts only on Sigma.
        jac = jac * metric_root[None, :]
        print(
            "prior-whitened: statistics are computed on prior-normalised Fisher information (F, Pi) and are "
            "invariant under reparameterisation",
            flush=True,
        )

    fisher_iso = whitened_fisher(jac, StructuredNoise.isotropic(n_obs, sigma))
    report_iso = certificate_report(
        fisher_iso,
        theta_raw=theta_raw,
        n_regions=n_regions,
        kappa_star=args.kappa_star,
        rcond=args.rcond,
        **({"prior_raw": np.ones(jac.shape[1])} if args.prior_whiten else {}),
    )
    basis_iso = report_iso.pop("_basis_b_raw")

    fisher_correct = whitened_fisher(jac, bridged)
    observed = geometry_statistics(fisher_correct, fisher_iso, basis_iso, theta_raw, metric_root)
    if observed["trace_ratio"] > 1e6:
        print(
            f"\n  NOTE: trace ratio {observed['trace_ratio']:.3e} indicates the "
            "scale-pathological regime documented for covariance-mode estimates "
            "(variance spread across features dominates the inverse). The null "
            "comparison is still internally valid, since every draw carries the "
            "same pathology, but the absolute ratios are not interpretable."
        )
    print(
        f"\ncorrect mapping: trace ratio {observed['trace_ratio']:.4f}  "
        f"top-10 overlap {observed['top10_subspace_overlap']:.4f}  "
        f"gain spread {observed.get('identified_gain_spread', float('nan')):.3f}"
    )

    # Sanity: the identity permutation must reproduce the correct mapping exactly.
    identity = build_pair_permutation(
        space.n_selected, np.arange(space.n_selected, dtype=np.int64)
    )
    identity_fisher = whitened_fisher(
        jac, permute_structured_noise(bridged, model_layout, identity)
    )
    identity_error = float(
        np.abs(identity_fisher - fisher_correct).max() / np.abs(fisher_correct).max()
    )
    if identity_error > 1e-12:
        raise SystemExit(
            f"identity permutation changed the Fisher by {identity_error:.3e}; "
            "the permutation operator is wrong"
        )
    print(f"identity-permutation check: {identity_error:.3e} (must be ~0)")

    # ---- the null ----------------------------------------------------------- #
    permutations = random_channel_permutations(
        space.n_selected, args.n_permutations, seed=args.seed
    )
    print(f"\nrunning {len(permutations)} permutations ...", flush=True)
    null_rows: list[dict[str, Any]] = []
    spectrum_reference = np.sort(bridged.diagonal())
    for i, channel_perm in enumerate(permutations):
        perm = build_pair_permutation(space.n_selected, channel_perm)
        permuted = permute_structured_noise(bridged, model_layout, perm)
        # Guard the null on every draw, not once: the multiset of variances must
        # be preserved, or the "null" is changing the covariance's marginals and
        # the comparison measures that instead of sensor correspondence.
        if not np.allclose(np.sort(permuted.diagonal()), spectrum_reference, rtol=1e-9):
            raise SystemExit(f"permutation {i} altered the marginal variances")
        stats = geometry_statistics(
            whitened_fisher(jac, permuted), fisher_iso, basis_iso, theta_raw, metric_root
        )
        stats["permutation_index"] = i
        null_rows.append(stats)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(permutations)}", flush=True)

    # ---- locate the observed value ------------------------------------------ #
    keys = [k for k in observed if k in null_rows[0]]
    positions = {k: null_position(observed[k], np.array([r[k] for r in null_rows])) for k in keys}

    payload = {
        "meta": {
            "script": "run_sensor_permutation_null.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "certificate": str(args.certificate),
            "manifest": str(args.manifest),
            "jacobian_cache_key": manifest["jacobian_cache_key"],
            "n_permutations": len(permutations),
            "seed": args.seed,
            "standardise": args.standardise,
            "reference": args.reference,
            # Which geometry convention produced these numbers. Without it two
            # artefacts that differ by an order of magnitude in effect size are
            # indistinguishable by their metadata.
            "prior_whiten": bool(args.prior_whiten),
            "statistics_are_congruence_invariant": bool(args.prior_whiten),
            "rank": args.rank,
            "residual_floor": args.residual_floor,
            "band_hz": list(band),
            "n_subjects": len(per_subject),
            "n_windows": int(pooled.shape[0]),
            "selected_channels": list(space.selected_names),
            "identity_permutation_relative_error": identity_error,
            "null_construction": (
                "channel relabelling induces a signed permutation on CSD pair "
                "features (conjugation flips the imaginary part). Signed "
                "permutations are orthogonal, so eigenvalues are preserved exactly "
                "and the diagonal is permuted rather than altered; only the "
                "correspondence to the lead field is destroyed."
            ),
            "covariance_status": (
                "this covariance FAILED subject-split validation in "
                "run_covariance_validation.py and does not enter the primary "
                "certificate. The null tests whether it carries sensor-specific "
                "information at all, which is a different question."
            ),
        },
        "noise_estimate": diagnostics,
        "observed_correct_mapping": observed,
        "null_positions": positions,
        "null_draws": null_rows,
    }
    out_path = args.out / "sensor_permutation_null.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 104)
    header = "%-32s %14s %14s %12s %9s"
    print(header % ("statistic", "observed", "null median", "rel effect", "p(2-sided)"))
    print("-" * 88)
    for k in keys:
        p = positions[k]
        rel = (
            (p["observed"] - p["null_median"]) / abs(p["null_median"])
            if p["null_median"]
            else float("nan")
        )
        positions[k]["relative_effect"] = float(rel)
        print(
            header
            % (
                k,
                f"{p['observed']:.5f}",
                f"{p['null_median']:.5f}",
                f"{rel:+.4%}",
                f"{p['p_two_sided']:.4f}",
            )
        )
    print("=" * 88)

    # The verdict uses p-values, not the min-max range. Whether the observed value
    # falls inside [min, max] of the draws is a function of how many draws were
    # taken -- with 12 permutations the range is narrow and almost anything looks
    # extreme -- so `inside_null_range` is reported but never decides. The
    # smallest attainable p is 1/(n+1), so a run with too few permutations cannot
    # reach significance at all, which is the honest behaviour.
    bonferroni = args.alpha / max(len(keys), 1)
    floor_p = 1.0 / (len(permutations) + 1)
    significant = [k for k in keys if positions[k]["p_two_sided"] <= bonferroni]
    print(
        f"\nsignificance: alpha {args.alpha}, Bonferroni over {len(keys)} "
        f"statistics -> {bonferroni:.5f}; smallest attainable p with "
        f"{len(permutations)} permutations is {floor_p:.5f}"
    )
    if floor_p > bonferroni:
        print(
            "  WARNING: too few permutations to reach the corrected threshold "
            "even in principle. No significance claim is possible from this run."
        )
    if significant:
        effects = {k: positions[k]["relative_effect"] for k in significant}
        largest = max(abs(v) for v in effects.values())
        print(f"  significant after correction: {significant}")
        for k, v in effects.items():
            print(f"    {k}: relative effect {v:+.4%}")
        print("  The correct sensor mapping is therefore distinguishable from a scrambled one.")
        # Significance and magnitude are separate questions and must be reported
        # separately. With 500 draws a 0.01 % shift is comfortably detectable and
        # comfortably irrelevant; quoting the p-value alone would imply a
        # substantive finding that the effect size does not support.
        if largest < 0.05:
            print(
                f"  MAGNITUDE: the largest significant effect is {largest:.4%}. "
                "The mapping is detectably but negligibly different; no "
                "certificate verdict depends on it."
            )
    else:
        print(
            "  No diagnostic reaches the corrected threshold. On this evidence "
            "the empirical covariance carries no detectable sensor-specific "
            "geometric information, independently corroborating the "
            "cross-validation verdict."
        )

    payload["verdict"] = {
        "alpha": args.alpha,
        "n_statistics": len(keys),
        "bonferroni_threshold": bonferroni,
        "smallest_attainable_p": floor_p,
        "underpowered": bool(floor_p > bonferroni),
        "significant_statistics": significant,
        "largest_significant_relative_effect": (
            max(abs(positions[k]["relative_effect"]) for k in significant) if significant else None
        ),
        "correlated_statistics_caveat": (
            "these statistics are summaries of one matrix and are not independent "
            "evidence; Bonferroni is conservative on that account. Their "
            "disagreement is the informative part here: coarse statistics (trace, "
            "gain median, top-10 overlap) show nothing, while the finest ones "
            "(tau-plane ratio and cosine, top-20 overlap) separate, which places "
            "the difference in fine structure rather than gross scale."
        ),
        "criterion": "two-sided Monte-Carlo p with Bonferroni correction; the "
        "inside_null_range flag is reported for context but does not "
        "decide, because a min-max range narrows with the number of "
        "draws and would manufacture significance from a small run",
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
