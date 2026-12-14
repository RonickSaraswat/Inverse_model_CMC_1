"""Compute the Jacobian under matched BEM geometry at an admissible operating point.

This replaces the geometry *and* the operating point of the cached Jacobian
``35176678edc0343e``, which was built on a random 16-channel lead field at
``background_drive = 0.0`` with canonical self-gain 33.75 -- a point this
project's own pre-declared gates mark inadmissible twice over:

* ``opdrive_sweep_20260727``: drive 0.0 gives a mean pyramidal rate of 0.221 Hz
  against a declared [1, 10] Hz band, ``physiologically_admissible: false``;
* ``selfconn_admissibility_low_20260727``: ``canonical_value_admissible: false``
  on the aperiodic-exponent gate, with the admissible self-gain set measured as
  ``[0.0, 0.675, 1.6875, 3.375]``.

The re-anchored default (``--background-drive 0.5 --self-gain 1.6875``) sits in
the interior of the jointly admissible region: at that point the same artifact
records a pyramidal rate of 4.212 Hz and an aperiodic exponent of 1.113, both
inside their gates, measured rather than extrapolated.

Lead-field scaling
------------------
A global scalar on the lead field cancels exactly in the certificate, and the
reason is worth stating correctly. ``J`` is **not** linear in ``L``: the
observable is a cross-spectral density, quadratic in the sensor signal and
therefore quadratic in the lead field (measured exponent 2.000000, comparing keys
``f6ea7f2a9a63eb4c`` and ``f62770709b4f2c41``). The exponent nonetheless never
enters. Because ``sigma = observable_signal_std / 40`` is defined from the
*observable* rather than from the lead field, any homogeneous rescaling
``g -> c g`` multiplies both ``J`` and ``sigma`` by ``c`` and cancels in
``F = J' J / sigma^2``.

Demonstrated, not assumed: rescaling the lead field by a factor of 206.77 changed
the Fisher matrix by a relative 8.420e-08, with top-10, top-20 and top-40 subspace
overlaps of 1.000000000. The invariance is pinned by
``tests/test_noise_likelihood.py::test_isotropic_fisher_is_invariant_to_observable_rescaling``.
The matched operator is still rescaled to the Frobenius norm of the random
operator it replaces, purely to keep the simulator's float32 dynamic range where
it was tested; the scalar is recorded and enters the cache key.

Example::

    python3 -m cmc_inverse.scripts.run_matched_jacobian \\
        --certificate data/derived/channel_certificate_20260804/channel_certificate.json \\
        --leadfield data/derived/matched_leadfield_20260804/ \\
        --n-steps 1000 \\
        --out data/derived/matched_jacobian_20260804/
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmc_inverse.evaluation.jacobian_cache import (
    build_cache_key,
    lead_field_hash,
    load_cached_jacobian,
    save_cached_jacobian,
)

CANONICAL_SELF_GAIN: float = 33.75
#: index at which the six self-connection gains start in ``_default_gains()``
N_CROSS_GAINS: int = 9


def install_operating_point(*, background_drive: float, self_gain: float) -> dict[str, Any]:
    """Set drive and self-gain on every binding that captured them at import time.

    Both quantities are module-level globals read at import, so a partial patch
    leaves the simulator's parameter draw and the node's weight matrix at
    different operating points -- a silent inconsistency. The existing sweep
    scripts already solved this; their helpers are reused rather than reimplemented.

    A *third* binding was missed until 2026-08-10: ``node_torch.PARAM_SAMPLING``
    and the raw prior moments derived from it at import. Patching the gain moved
    the parameter draw's self-connections to the anchor value while the prior kept
    asserting the canonical one, putting the truth 167.5 prior standard deviations
    from the prior mean on six of nineteen parameters. The sampling interval is
    now redeclared and the moments re-derived here, and the result is verified
    rather than assumed -- see ``node_torch.refresh_raw_prior_moments``.

    This only affects consumers of the prior *mean*; the prior standard deviation
    for these pinned parameters is the ``std_floor`` either way, so the
    estimability certificate -- which reads the standard deviation alone -- was
    never affected.
    """

    import cmc_inverse.cmc.node as node_mod
    from cmc_inverse.scripts.run_operating_point_drive_sweep import set_background_drive
    from cmc_inverse.scripts.run_selfconn_admissibility import _install_self_gain

    set_background_drive(background_drive)
    _install_self_gain(self_gain, node_mod._default_gains)

    import cmc_inverse.cmc.node_torch as node_torch_mod

    gains = np.asarray(node_mod._default_gains(), dtype=np.float64)
    if not np.allclose(gains[N_CROSS_GAINS:], self_gain):
        raise RuntimeError(
            f"self-gain patch did not take effect: gains[{N_CROSS_GAINS}:] = "
            f"{gains[N_CROSS_GAINS:]}, expected {self_gain}"
        )
    if float(node_torch_mod.DEFAULT_BACKGROUND_DRIVE) != float(background_drive):
        raise RuntimeError("background-drive patch did not take effect")

    # Bring the declared sampling distribution back in line with the draw, then
    # re-derive the raw prior moments from it. ``_sample_params`` fills every
    # gain slot from ``_default_gains()``, so each one is pinned at the value
    # that function now returns.
    for slot, value in enumerate(gains, start=node_torch_mod.N_PARAMS - gains.size):
        node_torch_mod.set_param_sampling_interval(slot, float(value), float(value))
    node_torch_mod.refresh_raw_prior_moments()

    prior_mean = node_torch_mod.THETA_PRIOR_MEAN.detach().cpu().numpy()
    self_slots = slice(node_torch_mod.N_PARAMS - gains.size + N_CROSS_GAINS, None)
    expected_raw = node_torch_mod.raw_value_of_physical(
        node_torch_mod.N_PARAMS - gains.size + N_CROSS_GAINS, float(self_gain)
    )
    if not np.allclose(prior_mean[self_slots], expected_raw, rtol=0.0, atol=1e-5):
        raise RuntimeError(
            "raw prior moments did not follow the self-gain patch: "
            f"THETA_PRIOR_MEAN{self_slots} = {prior_mean[self_slots]}, "
            f"expected {expected_raw}. The prior and the parameter draw would "
            "disagree, and every truth z-score would measure that disagreement."
        )

    # What the raw-theta parameterisation can actually represent. PARAM_BOUNDS
    # for the self-connections is (5.0, 100.0); a requested gain below that floor
    # clamps to logit(1e-4) and decodes back to 5.0095, so every raw-theta
    # computation -- the Jacobian, the Fisher matrix, every MAP fit -- sits at
    # the decoded value, not the requested one. Recorded rather than hidden: the
    # physical-path admissibility sweeps use the requested value, so the two can
    # silently describe different operating points.
    self_slot = int(node_torch_mod.N_PARAMS - gains.size + N_CROSS_GAINS)
    effective_self_gain = float(
        node_torch_mod.constrain_params(
            torch.full((1, node_torch_mod.N_PARAMS), float(expected_raw))
        )[0, self_slot]
    )
    representable = bool(
        abs(effective_self_gain - float(self_gain)) <= 1e-6 * max(abs(float(self_gain)), 1.0)
    )
    if not representable:
        low, high = node_torch_mod.PARAM_BOUNDS[self_slot]
        print(
            f"WARNING: requested self-gain {self_gain:g} is outside "
            f"PARAM_BOUNDS[{self_slot}] = ({low:g}, {high:g}); raw theta clamps "
            f"and every raw-theta computation will run at {effective_self_gain:.4f}. "
            "The physical-path admissibility gates were measured at the requested "
            "value, so they do not describe this point.",
            flush=True,
        )
    return {
        "background_drive": float(node_torch_mod.DEFAULT_BACKGROUND_DRIVE),
        "background_drive_pop": int(node_torch_mod.DEFAULT_BACKGROUND_DRIVE_POP),
        "self_gain": float(self_gain),
        "self_gain_multiplier": float(self_gain / CANONICAL_SELF_GAIN),
        "default_gains": gains.tolist(),
        "raw_prior_mean_self_connections": float(expected_raw),
        "raw_prior_moments_refreshed": True,
        "effective_self_gain_in_raw_theta": effective_self_gain,
        "self_gain_representable_in_raw_theta": representable,
    }


def _parse_band(text: str) -> tuple[float, float]:
    lo_text, _, hi_text = text.partition(",")
    lo, hi = float(lo_text), float(hi_text)
    if not 0.0 <= lo < hi:
        raise ValueError(f"invalid band {text!r}: need 0 <= lo < hi")
    return lo, hi


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument(
        "--leadfield",
        type=Path,
        default=None,
        help="directory written by build_matched_leadfield.py; omit only with --random-lead-field",
    )
    parser.add_argument(
        "--random-lead-field",
        action="store_true",
        help="CONTROL: use the simulator's random lead field instead of the "
        "matched BEM operator, at the same operating point. This isolates "
        "the geometry factor. The resulting Jacobian is NOT on a certified "
        "sensor space and must never be used as a primary result.",
    )
    parser.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--background-drive", type=float, default=0.5)
    parser.add_argument("--self-gain", type=float, default=1.6875)
    parser.add_argument(
        "--lead-field-scale",
        default="frobenius_matched_to_random_sample",
        choices=("frobenius_matched_to_random_sample", "raw_bem_units"),
    )
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
        help=(
            "arithmetic precision for the Jacobian. float32 is the historical "
            "default and reproduces every published artifact bit-for-bit. "
            "float64 enters the cache key, so it CANNOT overwrite a float32 "
            "entry -- the two live side by side under different keys."
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    band = _parse_band(args.band)
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- 1. the gate ------------------------------------------------------- #
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

    space = channel_space_from_certificate(args.certificate)
    if args.random_lead_field:
        if args.leadfield is not None:
            raise SystemExit("--random-lead-field and --leadfield are mutually exclusive")
        lead_meta = None
        lead_ref = None
        print("CONTROL RUN: random lead field at the matched operating point.")
        print(
            "  The sensor space is NOT certified for this Jacobian. Its only "
            "purpose is to isolate the geometry factor by holding the operating "
            "point fixed while the forward operator changes."
        )
    else:
        if args.leadfield is None:
            raise SystemExit("--leadfield is required unless --random-lead-field is set")
        lead_meta = json.loads(
            (args.leadfield / "matched_leadfield_metadata.json").read_text(encoding="utf-8")
        )
        if lead_meta["channel_space"]["ordering_sha256"] != space.ordering_sha256():
            raise SystemExit(
                "lead field was built for a different channel ordering than the "
                "certificate supplied; refusing to proceed"
            )
        lead_reference_sha = lead_meta["channel_space"]["reference_operator_sha256"]
        if lead_reference_sha != space.reference_operator_sha256():
            raise SystemExit(
                "lead field was built under a different reference operator than the "
                "certificate supplied; refusing to proceed"
            )
        lead_ref = np.load(args.leadfield / "lead_field_referenced.npy").astype(np.float64)
        print(
            f"gate passed: {space.n_selected} certified channels, "
            f"lead field {lead_ref.shape}, label set {lead_meta['spec']['label_set_name']}"
        )

    # ---- 2. the operating point -------------------------------------------- #
    installed = install_operating_point(
        background_drive=args.background_drive, self_gain=args.self_gain
    )
    print(
        f"operating point: drive {installed['background_drive']} ms^-1, "
        f"self-gain {installed['self_gain']} "
        f"({installed['self_gain_multiplier']:.4f} x canonical)"
    )

    # ---- 3. the simulator, on the matched operator ------------------------- #
    from cmc_inverse.eeg.leadfield_ops import frobenius_scale_factor
    from cmc_inverse.evaluation.fisher_information import (
        compute_fim,
        theta_observable_at_raw,
    )
    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.scripts.run_eic_stage0 import (  # type: ignore[attr-defined]
        _lead_field_numpy,
        _tensor_lead_field,
        _theta_raw_from_sample,
    )
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    cfg = load_config(Path(args.config))
    sim_cfg = replace(make_simulation_config(cfg), n_steps=args.n_steps, noise_std=0.0)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    sample = simulate_batch(sim_cfg, 1, rng)[0]

    random_lead = _lead_field_numpy(sample.lead_field)
    if args.random_lead_field:
        lead_ref = random_lead
        scale_value = 1.0
    else:
        assert lead_ref is not None
        if lead_ref.shape != random_lead.shape:
            raise SystemExit(
                f"matched lead field {lead_ref.shape} does not match the model's "
                f"expected [C, R] = {random_lead.shape}"
            )
        if args.lead_field_scale == "frobenius_matched_to_random_sample":
            scale_value = frobenius_scale_factor(lead_ref, random_lead)
        else:
            scale_value = 1.0
    lead_used = lead_ref * scale_value
    print(
        f"lead-field scale: {args.lead_field_scale} (x{scale_value:.6e}); "
        f"||L||_F = {np.linalg.norm(lead_used):.6f}"
    )

    # ---- 4. the cache key, now geometry-aware ------------------------------ #
    import cmc_inverse.cmc.node_torch as node_torch_mod

    geometry = {
        "lead_field_sha256": lead_field_hash(lead_used),
        "lead_field_shape": list(lead_used.shape),
        "lead_field_scale_convention": args.lead_field_scale,
        "lead_field_scale_value": float(scale_value),
        "channel_ordering_sha256": (
            "NOT_CERTIFIED_random_lead_field"
            if args.random_lead_field
            else space.ordering_sha256()
        ),
        "reference_operator_sha256": (
            "NOT_CERTIFIED_random_lead_field"
            if args.random_lead_field
            else space.reference_operator_sha256()
        ),
        "reference_mode": "none" if args.random_lead_field else space.reference_mode,
        "label_set_name": (
            "none" if args.random_lead_field else lead_meta["spec"]["label_set_name"]
        ),
        "source_vertices": [] if args.random_lead_field else lead_meta["sources"],
        "geometry_provenance": (
            "random_lead_field_control" if args.random_lead_field else "matched_fsaverage_bem"
        ),
    }
    key, payload = build_cache_key(
        config=Path(args.config),
        seed=args.seed,
        n_steps=args.n_steps,
        band=band,
        observable="csd",
        n_params_per_node=int(node_torch_mod.N_PARAMS),
        param_bounds=node_torch_mod.PARAM_BOUNDS,
        background_drive=installed["background_drive"],
        background_drive_pop=installed["background_drive_pop"],
        default_gains=np.asarray(installed["default_gains"]),
        geometry=geometry,
        compute_dtype=str(args.dtype),
    )
    print(f"jacobian cache key: {key} (dtype {args.dtype})")
    if key == "35176678edc0343e":
        raise SystemExit("matched key collided with the legacy random-lead-field key")

    cached = None if args.no_cache else load_cached_jacobian(args.jacobian_cache, key)

    # ---- 5. the Jacobian ---------------------------------------------------- #
    if cached is not None:
        jac, signal_std, theta_raw, n_regions = cached
        consistency: float | None = None
        print(f"loaded cached Jacobian {jac.shape} (key {key})")
    else:
        model = InverseModel.from_config(
            cfg,
            lead_field=_tensor_lead_field(lead_used, dtype=sample.lead_field.dtype),
            n_sim_steps=args.n_steps,
            dt=sim_cfg.dt,
        )
        model.eval()
        model.set_lead_field(_tensor_lead_field(lead_used, dtype=sample.lead_field.dtype))
        if model.use_delays:
            model.set_distances(sample.distances)
        fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))

        print(f"computing Jacobian at n_steps={args.n_steps} ...", flush=True)
        torch_dtype = torch.float64 if args.dtype == "float64" else torch.float32
        # The model's own modules must move too: their buffers would otherwise
        # stay float32 and cap the precision of the constants while the
        # arithmetic promotes around them, giving false float64.
        model.simulator.to(torch_dtype)
        model.forward_model.to(torch_dtype)
        result = compute_fim(
            model,
            sample,
            wrt="theta",
            observable="csd",
            n_steps=args.n_steps,
            band=band,
            fs=fs,
            return_jacobian=True,
            dtype=torch_dtype,
        )
        assert isinstance(result, tuple)
        fim_unscaled_t, jac_t = result
        jac = jac_t.detach().cpu().numpy().astype(np.float64)
        theta_raw = _theta_raw_from_sample(sample)
        n_regions = int(sample.sc.shape[0])
        print(f"  Jacobian {jac.shape}")

        with torch.no_grad():
            clean = theta_observable_at_raw(
                model=model,
                sample=sample,
                theta_raw=torch.as_tensor(theta_raw.reshape(-1), dtype=torch_dtype),
                observable="csd",
                n_steps=args.n_steps,
                band=band,
                fs=fs,
            )
        clean_np = clean.detach().cpu().numpy().astype(np.float64)
        signal_std = float(np.sqrt(np.mean((clean_np - clean_np.mean()) ** 2)))

        sigma_check = signal_std / 40.0
        baseline = fim_unscaled_t.detach().cpu().numpy().astype(np.float64) / sigma_check**2
        from cmc_inverse.evaluation.noise_covariance import StructuredNoise, whitened_fisher

        iso = whitened_fisher(jac, StructuredNoise.isotropic(jac.shape[0], sigma_check))
        consistency = float(np.abs(iso - baseline).max() / np.abs(baseline).max())
        print(f"  isotropic Woodbury path reproduces J'J/sigma^2 to rel {consistency:.2e}")

        path = save_cached_jacobian(
            args.jacobian_cache,
            key,
            payload,
            jacobian=jac,
            signal_std=signal_std,
            theta_raw=theta_raw,
            n_regions=n_regions,
        )
        print(f"  cached -> {path}")

    sigma = signal_std / 40.0
    print(f"  observable_signal_std = {signal_std:.6f}   sigma = {sigma:.6f}")

    manifest: dict[str, Any] = {
        "script": "run_matched_jacobian.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "certificate": str(args.certificate),
        "leadfield_dir": None if args.leadfield is None else str(args.leadfield),
        "random_lead_field_control": bool(args.random_lead_field),
        "sensor_space_certified": not args.random_lead_field,
        "config": args.config,
        "seed": args.seed,
        "n_steps": args.n_steps,
        "band_hz": list(band),
        "jacobian_cache_key": key,
        "jacobian_from_cache": cached is not None,
        "jacobian_shape": list(jac.shape),
        "observable_signal_std": signal_std,
        "sigma": sigma,
        "sigma_convention": "sigma = observable_signal_std / 40",
        "isotropic_path_relative_error_vs_JtJ": consistency,
        "operating_point": installed,
        "operating_point_admissibility": {
            "source": "outputs/selfconn_admissibility_low_20260727/selfconn_admissibility.json",
            "self_gain_admissible_set": [0.0, 0.675, 1.6875, 3.375],
            "canonical_value_admissible": False,
            "measured_at_this_point": (
                {
                    "pyramidal_rate_hz": 4.212,
                    "aperiodic_exponent": 1.1131,
                }
                if abs(args.self_gain - 1.6875) < 1e-9 and abs(args.background_drive - 0.5) < 1e-9
                else None
            ),
            "note": "the legacy cached Jacobian 35176678edc0343e sits at drive 0.0 "
            "and self-gain 33.75, both marked inadmissible by pre-declared gates",
        },
        "geometry": geometry,
        "lead_field": {
            "scale_convention": args.lead_field_scale,
            "scale_value": float(scale_value),
            "frobenius_norm_used": float(np.linalg.norm(lead_used)),
            "frobenius_norm_raw_bem": float(np.linalg.norm(lead_ref)),
            "referenced_rank": int(np.linalg.matrix_rank(lead_used)),
            "condition_number": float(np.linalg.cond(lead_used)),
        },
    }
    (args.out / "matched_jacobian_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {args.out / 'matched_jacobian_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
