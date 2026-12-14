"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # torch and log_contrasts stay lazy; this module is
    # numpy-only at import time so the CLI can validate a manifest without torch.
    import torch


# Aliases so the colloquial "tight_dcm" maps to the canonical regime name.
_REGIME_ALIASES = {"tight_dcm": "tight_dcm_realistic"}

# The estimands B3 evaluates. These are the six log-ratio E/I estimands defined
# in ``evaluation/log_contrasts.py``; the three pre-revision *difference*
# contrasts (``global_H_e_minus_H_i`` and friends) are gone because the paper no
# longer reports them. E/I is a ratio, so the scale form has to be a log-ratio,
# and ``tau_e - tau_i`` has no biophysical referent at all -- see the module
# docstring of ``log_contrasts`` for the construct argument. ``log_tau_ratio``
# and ``log_tau_common_mode`` remain available through ``--estimands`` as
# declared diagnostics, but they are not E/I estimands and are flagged as such
# in the ``is_ei_estimand`` column.
_ESTIMAND_SELECTORS = ("ei", "all")
_RAW_THETA_PARAM_NAMES = (
    "tau_e",
    "tau_i",
    "H_e",
    "H_i",
    # Nine between-population intrinsic gains ...
    *(f"g{i}" for i in range(9)),
    # ... and six recurrent self-connections, one per population. These belong to
    # the same SPM intrinsic-connection family as g0..g8, so they inherit the
    # same prior-width source (spm_cmc_priors V.G).
    *(f"s{i}" for i in range(6)),
)
_TIGHT_PRIOR_MANIFEST_REQUIRED_FIELDS = (
    "source_id",
    "citation",
    "prior_family",
    "tight_prior_scale",
    "parameter_space",
    "date_checked",
)
_TIGHT_PRIOR_PLACEHOLDER_FRAGMENTS = (
    "placeholder",
    "replace_me",
    "replace-with",
    "replace_with",
    "requires_source",
    "needs_mapping",
    "exclude_or_sensitivity_only",
    "tbd",
    "todo",
)
_ANCHOR_SCOPE_VALUES = ("dcm_spm_cmc", "sensitivity", "nuisance")
_PARAMS_NOT_DIRECTLY_SPM_CMC_ANCHORED = ("H_e", "H_i")


def _parse_float_list(value: str) -> list[float]:
    out = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not out or any(v <= 0.0 for v in out):
        raise argparse.ArgumentTypeError("expected comma-separated positive floats")
    return out


def _parse_band(value: str) -> tuple[float, float] | None:
    if value == "broadband":
        return None
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 2 or parts[0] < 0.0 or parts[1] <= parts[0]:
        raise argparse.ArgumentTypeError("band must be broadband or low,high")
    return (parts[0], parts[1])


def _parse_str_list(value: str) -> list[str]:
    out = [part.strip() for part in value.split(",") if part.strip()]
    if not out:
        raise argparse.ArgumentTypeError("expected comma-separated non-empty strings")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-samples", type=int, default=3)
    parser.add_argument("--n-steps", type=int, default=160)
    parser.add_argument("--snrs", type=_parse_float_list, required=True)
    parser.add_argument(
        "--observable",
        choices=["time", "magnitude", "complex", "csd"],
        default="csd",
    )
    parser.add_argument("--band", type=_parse_band, default=(1.0, 45.0))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-iters", type=int, default=200)
    parser.add_argument(
        "--gradient-tol",
        type=float,
        default=0.0,
        help=(
            "Absolute bound on the raw-theta gradient norm. Not scale-free and "
            "unreachable in float32 at an objective near 950, which is why every "
            "earlier B3 run recorded converged=False; 0.0 disables it in favour "
            "of --map-step-sd-tol."
        ),
    )
    parser.add_argument(
        "--map-step-sd-tol",
        type=float,
        default=0.05,
        help=(
            "Primary convergence criterion: stop once the full Gauss-Newton step "
            "moves the estimate by fewer than this many posterior standard "
            "deviations, i.e. sqrt(grad' H^-1 grad) <= tol. Reparameterisation-"
            "invariant and comparable across SNRs and prior regimes."
        ),
    )
    parser.add_argument(
        "--objective-rel-tol",
        type=float,
        default=1e-9,
        help=(
            "Relative objective decrease below which an accepted step counts as a "
            "stall. Reported as stalled_objective_plateau, never as convergence."
        ),
    )
    parser.add_argument(
        "--jacobian-mode",
        choices=["forward", "reverse"],
        default="forward",
        help=(
            "Differentiation direction for the Gauss-Newton Jacobian. Forward "
            "mode costs one tangent per parameter instead of one backward pass "
            "per observable element and is ~3 orders of magnitude cheaper here."
        ),
    )
    parser.add_argument(
        "--estimands",
        type=_parse_str_list,
        default=["ei"],
        help=(
            "'ei' for the six log-ratio E/I estimands (default), 'all' to add the "
            "declared tau diagnostics, or an explicit comma-separated list of "
            "names from evaluation/log_contrasts.py::EI_ESTIMANDS."
        ),
    )
    parser.add_argument(
        "--n-starts",
        type=int,
        default=1,
        help=(
            "Number of optimizer starts per job. Start 0 is --initial-theta; "
            "every further start is a draw from the prior, and the lowest final "
            "objective wins. A single prior-mean start lands in the wrong basin "
            "at the anchor -- 132.7 nats worse than the truth while reporting "
            "convergence -- so 1 is not sufficient for a reported result. The "
            "default stays 1 only so existing invocations keep their runtime; "
            "use 8 or more for R1 and read start_objective_spread."
        ),
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=0,
        help="Seed for the prior draws used by starts 1..n-1.",
    )
    parser.add_argument(
        "--initial-theta",
        choices=["prior_mean", "truth"],
        default="prior_mean",
        help=(
            "Where the optimizer starts. 'prior_mean' is the only setting valid "
            "for a reported result: R1's design requires holding out the "
            "operating point rather than handing the optimizer the answer. "
            "'truth' is a DIAGNOSTIC that distinguishes an optimizer that landed "
            "in the wrong basin from a posterior that genuinely does not "
            "concentrate at the truth; runs using it are marked "
            "is_r1_eligible=false."
        ),
    )
    parser.add_argument(
        "--rcond",
        type=float,
        default=1e-8,
        help="Pseudo-inverse cutoff for the target-only certificate contraction.",
    )
    parser.add_argument("--line-search-shrink", type=float, default=0.5)
    parser.add_argument("--noise-floor-min-fraction", type=float, default=0.05)
    parser.add_argument(
        "--target-noise-mode",
        choices=["clean", "noisy"],
        default="noisy",
        help=(
            "Whether to fit a clean truth-observable target or an observable-space "
            "Gaussian-noisy target with std=signal_std/SNR. Use clean only as an "
            "optimizer sanity check; use noisy for the B3 science run."
        ),
    )
    parser.add_argument("--target-noise-seed", type=int, default=0)
    parser.add_argument(
        "--prior-regimes",
        type=_parse_str_list,
        default=["matched_simulator", "tight_dcm_realistic"],
    )
    parser.add_argument("--tight-prior-scale", type=float, default=0.1)
    parser.add_argument(
        "--tight-prior-source",
        default=None,
        help=(
            "Optional debug/back-compat provenance label for tight_dcm_realistic "
            "priors. This is not sufficient for field-facing false-confidence "
            "claims; use --tight-prior-manifest for anchored runs."
        ),
    )
    parser.add_argument(
        "--tight-prior-manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON manifest for field-facing tight_dcm_realistic priors. "
            "Required before strict false-confidence claims; records source_id, "
            "citation, prior_family, and tight_prior_scale."
        ),
    )
    parser.add_argument(
        "--validate-tight-prior-manifest-only",
        action="store_true",
        help=(
            "Validate and copy --tight-prior-manifest, then exit before simulation. "
            "Use this as a cheap preflight before launching production B3."
        ),
    )
    parser.add_argument(
        "--lead-field-provider",
        choices=["sample", "fsaverage-bem", "matched-bem"],
        default="sample",
        help=(
            "'sample' is the simulator's random operator and is NOT the "
            "certificate's geometry. 'fsaverage-bem' is the older default-label "
            "64-channel BEM path, also not the certificate's geometry. "
            "'matched-bem' loads the certified 16-electrode matched operator "
            "written by build_matched_leadfield and refuses to run unless every "
            "geometry hash matches the Jacobian manifest the certificate was "
            "computed from. Only 'matched-bem' can produce an R1 result."
        ),
    )
    parser.add_argument(
        "--channel-certificate",
        type=Path,
        default=None,
        help="channel_certificate.json; required by --lead-field-provider matched-bem.",
    )
    parser.add_argument(
        "--matched-leadfield",
        type=Path,
        default=None,
        help=(
            "Directory written by build_matched_leadfield.py, holding "
            "lead_field_referenced.npy and matched_leadfield_metadata.json. "
            "Required by --lead-field-provider matched-bem."
        ),
    )
    parser.add_argument(
        "--jacobian-manifest",
        type=Path,
        default=None,
        help=(
            "matched_jacobian_manifest.json. Required by --lead-field-provider "
            "matched-bem: it is the record of the geometry and operating point "
            "the certificate was computed at, and B3 verifies itself against it "
            "rather than re-deriving them."
        ),
    )
    parser.add_argument(
        "--background-drive",
        type=float,
        default=None,
        help=(
            "Background drive in ms^-1. The module default is 0.0, which this "
            "project's own gate marks INADMISSIBLE (0.221 Hz pyramidal rate "
            "against a declared [1, 10] Hz band). The anchor is 0.5. Required "
            "with --lead-field-provider matched-bem."
        ),
    )
    parser.add_argument(
        "--self-gain",
        type=float,
        default=None,
        help=(
            "Recurrent self-connection gain. The module default is 33.75, which "
            "fails the aperiodic-exponent gate. The anchor is 1.6875. Required "
            "with --lead-field-provider matched-bem."
        ),
    )
    parser.add_argument(
        "--lead-field-reference",
        choices=["none", "common-average"],
        default="none",
    )
    parser.add_argument(
        "--lead-field-scale",
        choices=["none", "match-random-median-frobenius"],
        default="none",
    )
    parser.add_argument(
        "--bem-metadata-output",
        type=Path,
        default=None,
        help="Optional JSON path for BEM lead-field construction metadata.",
    )
    return parser.parse_args(argv)


def _lead_field_numpy(lead_field: "torch.Tensor") -> "np.ndarray":
    arr = lead_field.detach().cpu().numpy().astype(np.float64, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"lead field must be 2-D, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("lead field contains non-finite values")
    return arr


def _apply_lead_field_reference(
    lead_field: "np.ndarray",
    *,
    reference: str,
) -> "np.ndarray":
    from cmc_inverse.eeg.leadfield_ops import apply_common_average_reference

    if reference == "none":
        return np.asarray(lead_field, dtype=np.float64)
    if reference == "common-average":
        return apply_common_average_reference(lead_field)
    raise ValueError(f"unknown lead-field reference {reference!r}")


def _resolve_matched_bem_lead_field(
    *,
    args: argparse.Namespace,
    samples: list,
    n_regions: int,
) -> tuple[list["torch.Tensor"], dict[str, object] | None]:
    """Load the certified matched operator, or refuse.

    Every check here is a refusal, not a warning. A matched-BEM Jacobian and a
    random-lead-field Jacobian have identical shape, so a wrong operator produces
    a plausible, wrong Fisher matrix silently -- the same failure mode that made
    the Jacobian cache key geometry-aware in §3.5.

    The scale factor is *read from the Jacobian manifest*, not re-derived. The
    `frobenius_matched_to_random_sample` convention normalises the BEM operator
    against the simulator's random draw, and that draw depends on config, seed,
    n_steps and noise_std -- run_matched_jacobian sets `noise_std=0` and B3 does
    not, so re-deriving it here would silently produce a different operator. The
    manifest is the record of the geometry the certificate was computed at; B3
    reproduces it and then proves it did by hash.
    """

    import numpy as np
    import torch

    from cmc_inverse.evaluation.jacobian_cache import lead_field_hash
    from cmc_inverse.scripts.build_matched_leadfield import (
        channel_space_from_certificate,
    )

    missing = [
        name
        for name, value in (
            ("--channel-certificate", args.channel_certificate),
            ("--matched-leadfield", args.matched_leadfield),
            ("--jacobian-manifest", args.jacobian_manifest),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            f"--lead-field-provider matched-bem requires {missing}; without them "
            "the geometry cannot be verified against the certificate"
        )
    if args.lead_field_reference != "none":
        raise ValueError(
            "--lead-field-reference must be 'none' for matched-bem: the certified "
            "reference operator is already applied in lead_field_referenced.npy, "
            "and re-referencing would produce a different operator"
        )
    if args.lead_field_scale != "none":
        raise ValueError(
            "--lead-field-scale must be 'none' for matched-bem: the scale is read "
            "from the Jacobian manifest, not re-derived"
        )
    if args.background_drive is None or args.self_gain is None:
        raise ValueError(
            "--lead-field-provider matched-bem requires --background-drive and "
            "--self-gain; the module defaults (0.0, 33.75) are both pre-declared "
            "inadmissible and are not the operating point the certificate used"
        )

    space = channel_space_from_certificate(args.channel_certificate)
    lead_meta = json.loads(
        (args.matched_leadfield / "matched_leadfield_metadata.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(args.jacobian_manifest.read_text(encoding="utf-8"))
    geometry = manifest["geometry"]

    for label, expected, got in (
        (
            "channel ordering (certificate vs Jacobian manifest)",
            space.ordering_sha256(),
            geometry["channel_ordering_sha256"],
        ),
        (
            "reference operator (certificate vs Jacobian manifest)",
            space.reference_operator_sha256(),
            geometry["reference_operator_sha256"],
        ),
        (
            "channel ordering (lead field vs certificate)",
            lead_meta["channel_space"]["ordering_sha256"],
            space.ordering_sha256(),
        ),
        (
            "reference operator (lead field vs certificate)",
            lead_meta["channel_space"]["reference_operator_sha256"],
            space.reference_operator_sha256(),
        ),
        (
            "label set (lead field vs Jacobian manifest)",
            lead_meta["spec"]["label_set_name"],
            geometry["label_set_name"],
        ),
    ):
        if expected != got:
            raise ValueError(f"{label} mismatch: {expected} != {got}. Refusing to compute.")

    lead_referenced = np.load(args.matched_leadfield / "lead_field_referenced.npy").astype(
        np.float64
    )
    scale_value = float(geometry["lead_field_scale_value"])
    lead_used = lead_referenced * scale_value
    got_hash = lead_field_hash(lead_used)
    if got_hash != geometry["lead_field_sha256"]:
        raise ValueError(
            "matched lead field does not reproduce the Jacobian manifest's "
            f"operator: sha256 {got_hash} != {geometry['lead_field_sha256']}. "
            "B3 would run on a different geometry than the certificate. "
            "Refusing to compute."
        )

    expected_shape = tuple(int(v) for v in geometry["lead_field_shape"])
    if lead_used.shape != expected_shape:
        raise ValueError(
            f"matched lead field shape {lead_used.shape} != manifest {expected_shape}"
        )
    if lead_used.shape[1] != int(n_regions):
        raise ValueError(
            f"matched lead field has {lead_used.shape[1]} sources but this "
            f"simulation has {n_regions} regions"
        )
    sample_channels = int(_lead_field_numpy(samples[0].lead_field).shape[0])
    if lead_used.shape[0] != sample_channels:
        raise ValueError(
            f"matched lead field has {lead_used.shape[0]} channels but the config "
            f"generated {sample_channels}; use a config with "
            f"simulation.n_channels={lead_used.shape[0]}"
        )

    metadata: dict[str, object] = {
        "lead_field_provider": "matched-bem",
        "geometry_verified": True,
        "channel_certificate": str(args.channel_certificate),
        "matched_leadfield_dir": str(args.matched_leadfield),
        "jacobian_manifest": str(args.jacobian_manifest),
        "jacobian_cache_key": manifest["jacobian_cache_key"],
        "channel_ordering_sha256": space.ordering_sha256(),
        "reference_operator_sha256": space.reference_operator_sha256(),
        "lead_field_sha256": got_hash,
        "lead_field_scale_convention": geometry["lead_field_scale_convention"],
        "lead_field_scale_value": scale_value,
        "label_set_name": lead_meta["spec"]["label_set_name"],
        "selected_channels": list(space.selected_names),
        "n_channels": int(lead_used.shape[0]),
        "n_regions": int(lead_used.shape[1]),
        "certificate_sigma": float(manifest["sigma"]),
        "certificate_n_steps": int(manifest["n_steps"]),
        "certificate_band_hz": list(manifest["band_hz"]),
    }
    tensor = torch.as_tensor(lead_used, dtype=samples[0].lead_field.dtype)
    return [tensor.clone() for _ in samples], metadata


def resolve_b3_lead_fields(
    *,
    args: argparse.Namespace,
    samples: list,
    n_regions: int,
) -> tuple[list["torch.Tensor"], dict[str, object] | None]:
    """Resolve the lead-field operator used by B3.

    The output list has one lead field per sample. For `fsaverage-bem` and
    `matched-bem` the same deterministic operator is reused for all samples; for
    `sample`, each sample keeps its own generated operator after optional
    referencing.
    """

    import numpy as np
    import torch

    from cmc_inverse.eeg.leadfield_ops import scale_to_frobenius_value

    if args.lead_field_provider == "matched-bem":
        return _resolve_matched_bem_lead_field(args=args, samples=samples, n_regions=n_regions)
    if args.lead_field_provider == "sample" and args.lead_field_scale != "none":
        raise ValueError("lead-field scaling is only defined for fsaverage-bem")
    if args.lead_field_provider == "sample" and args.bem_metadata_output is not None:
        raise ValueError("--bem-metadata-output requires --lead-field-provider fsaverage-bem")

    sample_lead_fields = [
        _apply_lead_field_reference(
            _lead_field_numpy(sample.lead_field),
            reference=str(args.lead_field_reference),
        )
        for sample in samples
    ]
    sample_norms = [float(np.linalg.norm(lead_field)) for lead_field in sample_lead_fields]
    random_reference_frobenius_norm = float(np.median(sample_norms))

    if args.lead_field_provider == "sample":
        return (
            [
                torch.as_tensor(lead_field, dtype=sample.lead_field.dtype)
                for lead_field, sample in zip(sample_lead_fields, samples, strict=True)
            ],
            {
                "lead_field_provider": "sample",
                "lead_field_reference": str(args.lead_field_reference),
                "lead_field_scale": "none",
                "random_reference_frobenius_norm": random_reference_frobenius_norm,
                "n_samples": int(len(samples)),
                "n_channels": int(sample_lead_fields[0].shape[0]),
                "n_regions": int(sample_lead_fields[0].shape[1]),
            },
        )

    from cmc_inverse.eeg.bem_leadfield import (
        BemLeadFieldSpec,
        build_fsaverage_bem_lead_field,
    )

    default_spec = BemLeadFieldSpec()
    if n_regions > len(default_spec.label_names):
        raise ValueError(
            f"fsaverage-bem default label set has {len(default_spec.label_names)} "
            f"regions, but this simulation has {n_regions}"
        )
    spec = replace(default_spec, label_names=default_spec.label_names[:n_regions])
    bem_lead_field_raw, bem_metadata = build_fsaverage_bem_lead_field(spec)
    bem_metadata["unreferenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field_raw))
    bem_lead_field = _apply_lead_field_reference(
        bem_lead_field_raw,
        reference=str(args.lead_field_reference),
    )
    bem_metadata["lead_field_provider"] = "fsaverage-bem"
    bem_metadata["lead_field_reference"] = str(args.lead_field_reference)
    bem_metadata["common_average_reference"] = args.lead_field_reference == "common-average"
    bem_metadata["referenced_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
    if args.lead_field_scale == "match-random-median-frobenius":
        bem_metadata["scale_target"] = "random_median_frobenius"
        bem_metadata["random_reference_frobenius_norm"] = random_reference_frobenius_norm
        bem_lead_field = scale_to_frobenius_value(
            bem_lead_field,
            target_norm=random_reference_frobenius_norm,
        )
    else:
        bem_metadata["scale_target"] = "none"
    bem_metadata["lead_field_scale"] = str(args.lead_field_scale)
    bem_metadata["final_frobenius_norm"] = float(np.linalg.norm(bem_lead_field))
    bem_metadata["final_column_norms"] = np.linalg.norm(bem_lead_field, axis=0).tolist()
    bem_metadata["n_channels"] = int(bem_lead_field.shape[0])
    bem_metadata["n_regions"] = int(bem_lead_field.shape[1])

    if bem_lead_field.shape[1] != n_regions:
        raise ValueError(
            f"BEM lead field has {bem_lead_field.shape[1]} regions, expected {n_regions}"
        )
    expected_n_channels = int(sample_lead_fields[0].shape[0])
    if bem_lead_field.shape[0] != expected_n_channels:
        raise ValueError(
            "BEM B3 changed the number of EEG channels: "
            f"BEM has {bem_lead_field.shape[0]} channels, but the simulation "
            f"config generated {expected_n_channels}. Use "
            "cmc_inverse/configs/bem_ladder_synthetic.yaml or another config "
            "with simulation.n_channels=64."
        )
    if args.bem_metadata_output is not None:
        args.bem_metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.bem_metadata_output.write_text(json.dumps(bem_metadata, indent=2, allow_nan=False))
    tensor_lead_field = torch.as_tensor(bem_lead_field, dtype=samples[0].lead_field.dtype)
    return [tensor_lead_field.clone() for _ in samples], bem_metadata
