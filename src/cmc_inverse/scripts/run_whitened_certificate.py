"""Recompute the certificate under an empirically structured noise covariance.

Every certificate number so far assumed ``Sigma_y = sigma^2 I``. The HBN resting
recordings reject that: the sample correlation between CSD features has mean
absolute value ~0.48, and the leading eigenvalue of the correlation matrix carries
~47 % of its trace (top ten: ~99 %). Because ``F = J' Sigma_y^-1 J``, a
non-isotropic covariance **rotates** the Fisher eigenbasis rather than merely
rescaling it, so every directional claim -- the tau_e dominance above all -- is
conditional on this.

What this script does
---------------------
1. estimates ``Sigma_y = scale^2 (diag(d) + U U')`` from the HBN windows, in
   correlation space so the >40-orders-of-magnitude variance spread cannot swamp
   the correlation structure the way an isotropic-target shrinkage does;
2. carries that shape onto the model's frequency grid and feature ordering (the
   two layouts are transposes of each other -- see ``evaluation.noise_covariance``);
3. rebuilds the Fisher matrix once as ``J' Sigma_y^-1 J`` via Woodbury and once as
   the isotropic baseline ``J'J / sigma^2``, from the **same** Jacobian, so the
   comparison isolates the noise model and nothing else;
4. reports how the identified subspace and the time-scale plane move between them.

The direction of the change is not predictable in advance. The dominant empirical
mode is a global amplitude fluctuation, which is largely a nuisance scale rather
than a parameter-discriminating direction; whitening downweights it, so the
whitened Fisher may carry *more* usable information, not less. Report what it does.

Scale convention is unchanged: ``sigma = observable_signal_std / snr``, with the
noise *shape* normalised to unit mean diagonal so that setting ``U = 0``, ``d = 1``
reproduces the existing isotropic results exactly.

Example::

    python -m \\
        cmc_inverse.scripts.run_whitened_certificate \\
        --data-root "data/hbn/R11_mini_L100_bdf" \\
        --n-steps 1000 --rank 10 \\
        --out outputs/whitened_certificate_20260727/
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
from numpy.typing import NDArray

from cmc_inverse.evaluation.noise_covariance import (
    CsdFeatureLayout,
    StructuredNoise,
    dead_feature_mask,
    estimate_structured_noise,
    resample_over_frequency,
    whitened_fisher,
)

SNR_LABEL: float = 40.0


def _model_grid(n_steps: int, dt: float, band: tuple[float, float]) -> NDArray[np.float64]:
    freqs = np.fft.rfftfreq(int(n_steps) + 1, d=dt / 1000.0).astype(np.float64)
    selected: NDArray[np.float64] = freqs[(freqs >= band[0]) & (freqs <= band[1])]
    return selected


def _parse_band(text: str) -> tuple[float, float]:
    lo_text, _, hi_text = text.partition(",")
    lo, hi = float(lo_text), float(hi_text)
    if not 0.0 <= lo < hi:
        raise ValueError(f"invalid band {text!r}: need 0 <= lo < hi")
    return lo, hi


def collect_empirical_features(
    data_root: Path,
    *,
    n_channels: int,
    win_sec: float,
    band: tuple[float, float],
    max_subjects: int,
    noise_shape: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Return ``(pooled windows [K_total, n], empirical freqs, n_freqs)``.

    Every recording is **demeaned within itself** before pooling, in both modes,
    so that between-recording mean offsets cannot appear as covariance.

    ``noise_shape`` controls the remaining normalisation:

    * ``"correlation"`` also divides each feature by its within-recording standard
      deviation. This isolates the correlation structure, but it sets every pooled
      feature variance to one and therefore **discards the diagonal anisotropy** --
      which is the better-measured part of the noise (real-feature SNR 2.24 against
      imaginary 1.03, a factor of 2.2). A run in this mode tests correlation
      anisotropy only.
    * ``"covariance"`` skips that division, so the per-feature variance profile
      survives pooling and both kinds of anisotropy are tested. The cost is that
      between-recording amplitude differences enter the estimate, which can inflate
      the apparent common mode.

    Neither is strictly better; they answer different questions and the mode is
    recorded in the artefact.
    """

    from cmc_inverse.scripts.run_hbn_noise_anchor import (
        _feature_vector_per_window,
        _load_windows,
    )

    files = sorted(data_root.glob("sub-*/eeg/*task-RestingState_eeg.bdf"))
    if not files:
        raise SystemExit(f"no resting recordings under {data_root}")
    if max_subjects > 0:
        files = files[:max_subjects]

    iu = np.triu_indices(n_channels, 0)
    blocks: list[NDArray[np.float64]] = []
    freqs_ref: NDArray[np.float64] | None = None

    for path in files:
        segs, fs = _load_windows(str(path), n_channels, int(round(win_sec * 100.0)), band)
        feats, _ = _feature_vector_per_window(segs, fs, iu, band)
        grid = np.fft.rfftfreq(segs.shape[-1], 1.0 / fs)
        grid = grid[(grid >= band[0]) & (grid <= band[1])]
        if freqs_ref is None:
            freqs_ref = grid.astype(np.float64)
        elif grid.shape != freqs_ref.shape:
            print(f"  skipping {path.parts[-3]}: frequency grid {grid.shape} != {freqs_ref.shape}")
            continue
        centred = feats - feats.mean(axis=0)
        if noise_shape == "correlation":
            sd = feats.std(axis=0)
            sd[sd <= 0.0] = 1.0
            centred = centred / sd
        blocks.append(centred)
        print(f"  {path.parts[-3]:22s} K={feats.shape[0]:4d}  n_features={feats.shape[1]}")

    if freqs_ref is None or not blocks:
        raise SystemExit("no usable recordings")
    pooled = np.concatenate(blocks, axis=0)
    return pooled, freqs_ref, int(freqs_ref.size)


def jacobian_cache_key(
    *,
    config: Path,
    seed: int,
    n_steps: int,
    band: tuple[float, float],
    observable: str,
    lead_field_reference: str,
    anatomy_index: int,
) -> tuple[str, dict[str, Any]]:
    """Hash everything that determines the Jacobian.

    The Jacobian at n_steps=1000 costs ~80 minutes and is 14.5 MB, so varying the
    *noise model* against a fixed ``J`` should be free. It is only safe to reuse a
    cached ``J`` if every input that shapes it is in the key.

    The subtle entries are the two module-level globals that sweeps mutate:
    ``DEFAULT_BACKGROUND_DRIVE`` (the Jansen-Rit extrinsic drive) and the
    self-connection block of ``_default_gains()``. Both change the dynamics, and
    both are set at import time by other scripts. Omitting them would let a sweep
    silently reuse a Jacobian computed at a different operating point -- a
    correctness bug that would produce plausible, wrong numbers.
    """

    import hashlib

    import cmc_inverse.cmc.node as node_mod
    import cmc_inverse.cmc.node_torch as node_torch_mod
    from cmc_inverse.utils.config import resolve_config_path

    gains = np.asarray(node_mod._default_gains(), dtype=np.float64)
    payload: dict[str, Any] = {
        "config_sha256": hashlib.sha256(resolve_config_path(config).read_bytes()).hexdigest(),
        "config_path": str(config),
        "seed": int(seed),
        "n_steps": int(n_steps),
        "band": [float(band[0]), float(band[1])],
        "observable": observable,
        "lead_field_reference": lead_field_reference,
        "anatomy_index": int(anatomy_index),
        "n_params_per_node": int(node_torch_mod.N_PARAMS),
        "param_bounds": [list(map(float, b)) for b in node_torch_mod.PARAM_BOUNDS],
        "background_drive": float(node_torch_mod.DEFAULT_BACKGROUND_DRIVE),
        "background_drive_pop": int(node_torch_mod.DEFAULT_BACKGROUND_DRIVE_POP),
        "default_gains": gains.tolist(),
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16], payload


def load_cached_jacobian(
    cache_dir: Path, key: str
) -> tuple[NDArray[np.float64], float, NDArray[np.float64], int] | None:
    """Return ``(J, signal_std, theta_raw, n_regions)`` if a valid cache exists."""

    path = cache_dir / f"jacobian_{key}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return (
            data["jacobian"].astype(np.float64),
            float(data["signal_std"]),
            data["theta_raw"].astype(np.float64),
            int(data["n_regions"]),
        )


def save_cached_jacobian(
    cache_dir: Path,
    key: str,
    payload: dict[str, Any],
    *,
    jacobian: NDArray[np.float64],
    signal_std: float,
    theta_raw: NDArray[np.float64],
    n_regions: int,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"jacobian_{key}.npz"
    np.savez_compressed(
        path,
        jacobian=jacobian,
        signal_std=np.asarray(signal_std),
        theta_raw=theta_raw,
        n_regions=np.asarray(n_regions),
    )
    (cache_dir / f"jacobian_{key}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def _tau_plane(fisher: NDArray[np.float64], theta_raw: NDArray[np.float64]) -> dict[str, Any]:
    """The 2x2 Fisher restricted to the node-averaged (log tau_e, log tau_i) plane."""

    from cmc_inverse.evaluation.log_contrasts import (
        IDENTITY_AXES,
        plane_stiff_direction,
        restricted_fisher,
    )

    tangents = [
        IDENTITY_AXES["log_tau_e"].tangent(theta_raw),
        IDENTITY_AXES["log_tau_i"].tangent(theta_raw),
    ]
    plane = restricted_fisher(fisher, tangents)
    return plane_stiff_direction(np.asarray(plane, dtype=np.float64))


def certificate_report(
    fim_raw: NDArray[np.float64],
    *,
    theta_raw: NDArray[np.float64],
    n_regions: int,
    kappa_star: float,
    rcond: float,
    prior_raw: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Full Analysis A / Analysis B report for one Fisher matrix.

    Reuses ``run_eic_stage0_log``'s own helpers rather than re-deriving the
    construction, so the whitened numbers are directly comparable with every
    isotropic number the project has already reported.

    Analysis A is the log-consistent primary: the subspace comes from the
    eigenvectors of ``F_log = G' F G`` (``G = d theta / d log phi``) filtered by
    their own contraction, and the target enters as its log gradient. Analysis B
    is the published raw-theta continuation. Reporting only B would let
    raw-coordinate stability stand in for log-coordinate stability, which it
    cannot: the metric changes both the target direction and the subspace.

    ``prior_raw`` is the diagonal raw-theta prior *precision*, length
    ``n_regions * N_PARAMS``. It defaults to
    ``prior_collapse.local_theta_prior_precision_diag``, which is what every
    published number uses. It is injectable so that
    ``run_prior_sensitivity_certificate.py`` can vary the prior and reuse this
    exact code path rather than re-deriving the construction beside it -- a
    second implementation would be free to disagree with this one, which is the
    failure mode the comparison exists to rule out.
    """

    from cmc_inverse.evaluation.log_contrasts import (
        EI_ESTIMANDS,
        IDENTITY_AXES,
        log_metric_jacobian_diag,
        resolve_functional,
    )
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.scripts.run_eic_stage0 import (
        _orthonormal_columns,
        _sorted_psd_eig,
        contrast_scale0_contraction,
        eigendirection_scale0_contractions,
    )
    from cmc_inverse.scripts.run_eic_stage0_log import (
        _identity_cosines,
        _project,
        _unit,
    )

    if prior_raw is None:
        prior_raw = local_theta_prior_precision_diag(n_regions)
    else:
        prior_raw = np.asarray(prior_raw, dtype=np.float64)
        expected = local_theta_prior_precision_diag(n_regions).shape
        if prior_raw.shape != expected:
            raise ValueError(f"prior_raw must have shape {expected}, got {prior_raw.shape}")
        if not np.all(np.isfinite(prior_raw)) or np.any(prior_raw <= 0.0):
            raise ValueError("prior_raw must be finite and strictly positive")
    g_log = log_metric_jacobian_diag(theta_raw)
    g_inv = 1.0 / g_log
    fim_log = (g_inv[:, None] * fim_raw) * g_inv[None, :]
    prior_log = prior_raw * g_inv * g_inv

    eigvals_log, eigvecs_log = _sorted_psd_eig(fim_log)
    in_s_log = (
        eigendirection_scale0_contractions(fim_log, prior_log, eigvecs_log, rcond=rcond)
        <= kappa_star
    )
    basis_a = eigvecs_log[:, in_s_log]

    eigvals_raw, eigvecs_raw = _sorted_psd_eig(fim_raw)
    in_s_raw = (
        eigendirection_scale0_contractions(fim_raw, prior_raw, eigvecs_raw, rcond=rcond)
        <= kappa_star
    )
    basis_b_raw = eigvecs_raw[:, in_s_raw]
    basis_b_log = (
        _orthonormal_columns(g_log[:, None] * basis_b_raw, rcond=rcond)
        if basis_b_raw.shape[1] > 0
        else basis_b_raw
    )

    axes_log = {n: _unit(resolve_functional(n).log_gradient(theta_raw)) for n in IDENTITY_AXES}
    axes_raw = {n: _unit(resolve_functional(n).raw_gradient(theta_raw)) for n in IDENTITY_AXES}

    rows: list[dict[str, Any]] = []
    for name, func in EI_ESTIMANDS.items():
        c_raw = func.raw_gradient(theta_raw)
        c_log = func.log_gradient(theta_raw)
        kappa = float(contrast_scale0_contraction(fim_raw, prior_raw, c_raw, rcond=rcond))
        one_minus = 1.0 - kappa
        # kappa/(1-kappa) is the data-alone variance along c divided by its prior
        # variance. It is the stable, interpretable form: at kappa = 1 - 1e-9 the
        # subtraction still retains ~7 significant digits in float64, but this
        # ratio needs no subtraction at all to be read.
        variance_ratio = (kappa / one_minus) if one_minus > 0.0 else float("inf")

        proj_a, rho_a = _project(basis_a, c_log)
        if float(np.linalg.norm(proj_a)) > 0.0:
            d_a = _unit(proj_a)
            kappa_a = float(contrast_scale0_contraction(fim_log, prior_log, d_a, rcond=rcond))
            ident_a = _identity_cosines(d_a, axes_log)
        else:
            kappa_a, ident_a = 1.0, []

        proj_b, rho_b_raw = _project(basis_b_raw, c_raw)
        _, rho_b_log = _project(basis_b_log, c_log)
        if float(np.linalg.norm(proj_b)) > 0.0:
            d_b = _unit(proj_b)
            kappa_b = float(contrast_scale0_contraction(fim_raw, prior_raw, d_b, rcond=rcond))
            ident_b = _identity_cosines(d_b, axes_raw)
        else:
            kappa_b, ident_b = 1.0, []

        rows.append(
            {
                "estimand": name,
                "is_ei_estimand": func.stage0.is_ei_estimand,
                "kappa_target": kappa,
                "one_minus_kappa_target": one_minus,
                "data_over_prior_variance": variance_ratio,
                "A_rho_log": float(rho_a),
                "A_kappa_dstar": kappa_a,
                "A_dstar_identity": ident_a[:3],
                "B_rho_raw": float(rho_b_raw),
                "B_rho_log": float(rho_b_log),
                "B_kappa_dstar": kappa_b,
                "B_dstar_identity": ident_b[:3],
            }
        )

    return {
        "n_identified_A_log": int(basis_a.shape[1]),
        "n_identified_B_raw": int(basis_b_raw.shape[1]),
        "top_eigenvalues_log": eigvals_log[:12].tolist(),
        "top_eigenvalues_raw": eigvals_raw[:12].tolist(),
        "rows": rows,
        "_basis_b_raw": basis_b_raw,
    }


def geometry_comparison(
    fisher_iso: NDArray[np.float64],
    fisher_white: NDArray[np.float64],
    identified_basis: NDArray[np.float64],
) -> dict[str, Any]:
    """Compare the two Fisher matrices, on the identified subspace and globally.

    The interpretable result is the **identified-subspace** gain spectrum. The
    full 152-dimensional generalised spectrum is persisted for audit only:
    ratios involving the numerical null space are unstable, because the
    denominator there is a near-zero eigenvalue of the isotropic Fisher, and
    quoting their spread overstates the anisotropy that the data can actually
    feel.
    """

    import scipy.linalg as sla

    eps = 1e-12 * float(np.trace(fisher_iso)) / fisher_iso.shape[0]
    gev = sla.eigvalsh(fisher_white, fisher_iso + eps * np.eye(fisher_iso.shape[0]))
    gev = np.sort(gev[np.isfinite(gev) & (gev > 0.0)])

    out: dict[str, Any] = {
        "trace_ratio": float(np.trace(fisher_white) / np.trace(fisher_iso)),
        "leading_eigenvalue_ratio": float(
            np.linalg.eigvalsh(fisher_white).max() / np.linalg.eigvalsh(fisher_iso).max()
        ),
        "relative_frobenius_difference": float(
            np.linalg.norm(fisher_white - fisher_iso) / np.linalg.norm(fisher_iso)
        ),
        "audit_only_full_generalised_spectrum": {
            "note": (
                "unstable: includes near-null directions of the isotropic Fisher. "
                "Do not interpret; use identified_subspace_gain instead."
            ),
            "quantiles": {
                str(q): float(np.percentile(gev, q)) for q in (0, 5, 25, 50, 75, 95, 100)
            },
        },
    }

    k = int(identified_basis.shape[1])
    if k > 0:
        num = np.einsum("ij,jk,ki->i", identified_basis.T, fisher_white, identified_basis)
        den = np.einsum("ij,jk,ki->i", identified_basis.T, fisher_iso, identified_basis)
        gain = num / den
        out["identified_subspace_gain"] = {
            "n_directions": k,
            "min": float(gain.min()),
            "q25": float(np.percentile(gain, 25)),
            "median": float(np.median(gain)),
            "q75": float(np.percentile(gain, 75)),
            "max": float(gain.max()),
            "max_over_min": float(gain.max() / gain.min()),
        }

    _, v_iso = np.linalg.eigh(fisher_iso)
    _, v_wht = np.linalg.eigh(fisher_white)
    for top in (10, 20):
        if top <= v_iso.shape[1]:
            m = v_iso[:, -top:].T @ v_wht[:, -top:]
            out[f"top{top}_subspace_overlap"] = float(np.linalg.norm(m, ord="fro") ** 2 / top)
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--n-channels", type=int, default=16)
    parser.add_argument("--win-sec", type=float, default=2.0)
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument(
        "--noise-shape",
        choices=("correlation", "covariance"),
        default="correlation",
        help="both demean within recording; correlation also divides by the "
        "per-feature SD, which discards the diagonal anisotropy",
    )
    parser.add_argument(
        "--residual-floor",
        type=float,
        default=1e-3,
        help="floor on the uniqueness variance; D^-1 amplifies by up to 1/floor",
    )
    parser.add_argument(
        "--jacobian-cache",
        default="outputs/_jacobian_cache",
        help="directory holding cached Jacobians keyed by everything that shapes them",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="recompute the Jacobian even if a cache entry exists",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    band = _parse_band(args.band)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. the Jacobian, computed once ------------------------------------ #
    from cmc_inverse.evaluation.fisher_information import compute_fim
    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.scripts.run_eic_stage0 import (  # type: ignore[attr-defined]
        _apply_lead_field_reference,
        _lead_field_numpy,
        _tensor_lead_field,
        _theta_raw_from_sample,
    )
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    cfg = load_config(Path(args.config))
    sim_cfg = replace(make_simulation_config(cfg), n_steps=args.n_steps, noise_std=0.0)

    cache_key, cache_payload = jacobian_cache_key(
        config=Path(args.config),
        seed=args.seed,
        n_steps=args.n_steps,
        band=band,
        observable="csd",
        lead_field_reference="none",
        anatomy_index=0,
    )
    cache_dir = Path(args.jacobian_cache)
    cached = None if args.no_cache else load_cached_jacobian(cache_dir, cache_key)

    if cached is not None:
        jac, signal_std, theta_raw, n_regions = cached
        n_obs, n_params = jac.shape
        print(
            f"loaded cached Jacobian {jac.shape} (key {cache_key}) "
            f"-- skipping the ~80 min recomputation",
            flush=True,
        )
    else:
        rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        sample = simulate_batch(sim_cfg, 1, rng)[0]

        lead_field_np = _apply_lead_field_reference(
            _lead_field_numpy(sample.lead_field), reference="none"
        )
        model = InverseModel.from_config(
            cfg,
            lead_field=_tensor_lead_field(lead_field_np, dtype=sample.lead_field.dtype),
            n_sim_steps=args.n_steps,
            dt=sim_cfg.dt,
        )
        model.eval()
        model.set_lead_field(_tensor_lead_field(lead_field_np, dtype=sample.lead_field.dtype))
        if model.use_delays:
            model.set_distances(sample.distances)
        fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))

        print(
            f"computing Jacobian at n_steps={args.n_steps} "
            f"(this dominates the runtime; key {cache_key}) ...",
            flush=True,
        )
        result = compute_fim(
            model,
            sample,
            wrt="theta",
            observable="csd",
            n_steps=args.n_steps,
            band=band,
            fs=fs,
            return_jacobian=True,
        )
        assert isinstance(result, tuple)
        fim_unscaled_t, jac_t = result
        jac = jac_t.detach().cpu().numpy().astype(np.float64)
        n_obs, n_params = jac.shape
        print(f"  Jacobian {jac.shape}")

        theta_raw = _theta_raw_from_sample(sample)
        n_regions = int(sample.sc.shape[0])
        from cmc_inverse.evaluation.fisher_information import theta_observable_at_raw

        with torch.no_grad():
            clean = theta_observable_at_raw(
                model=model,
                sample=sample,
                theta_raw=torch.as_tensor(theta_raw.reshape(-1), dtype=sample.params.dtype),
                observable="csd",
                n_steps=args.n_steps,
                band=band,
                fs=fs,
            )
        clean_np = clean.detach().cpu().numpy().astype(np.float64)
        signal_std = float(np.sqrt(np.mean((clean_np - clean_np.mean()) ** 2)))

        cache_path = save_cached_jacobian(
            cache_dir,
            cache_key,
            cache_payload,
            jacobian=jac,
            signal_std=signal_std,
            theta_raw=theta_raw,
            n_regions=n_regions,
        )
        print(f"  cached Jacobian -> {cache_path}")

    model_freqs = _model_grid(args.n_steps, sim_cfg.dt, band)
    n_freqs_model = int(model_freqs.size)
    # C is recoverable from the observable dimension: n_obs = C(C+1) * F. Deriving
    # it (rather than reading the lead field) keeps the cached path independent of
    # the simulation, and doubles as a consistency check on the cache.
    n_channels_model = int(round((-1.0 + np.sqrt(1.0 + 4.0 * n_obs / n_freqs_model)) / 2.0))
    model_layout = CsdFeatureLayout(
        n_channels=n_channels_model, n_freqs=n_freqs_model, order="freq_major"
    )
    if model_layout.n_features != n_obs:
        raise SystemExit(
            f"layout mismatch: model layout implies {model_layout.n_features} features "
            f"but the Jacobian has {n_obs} rows (C={n_channels_model}, "
            f"F={n_freqs_model}). If this follows a cache load, the cache is stale."
        )

    dead = dead_feature_mask(model_layout)
    dead_row_norm = float(np.abs(jac[dead]).max()) if dead.any() else 0.0
    print(
        f"  structurally dead features: {int(dead.sum())} "
        f"({dead.mean():.1%}); max |J| on them = {dead_row_norm:.3e}"
    )

    sigma = signal_std / SNR_LABEL
    print(f"  signal_std={signal_std:.6f}  sigma={sigma:.6f}")

    # ---- 2. the empirical noise shape -------------------------------------- #
    print("estimating the empirical noise shape ...", flush=True)
    pooled, emp_freqs, n_emp_freqs = collect_empirical_features(
        Path(args.data_root),
        n_channels=args.n_channels,
        win_sec=args.win_sec,
        band=band,
        max_subjects=args.max_subjects,
        noise_shape=args.noise_shape,
    )
    emp_layout = CsdFeatureLayout(
        n_channels=args.n_channels, n_freqs=n_emp_freqs, order="pair_major"
    )
    if pooled.shape[1] != emp_layout.n_features:
        raise SystemExit(
            f"empirical layout mismatch: {pooled.shape[1]} features vs "
            f"{emp_layout.n_features} implied by C={args.n_channels}, F={n_emp_freqs}"
        )
    emp_noise, diagnostics = estimate_structured_noise(
        pooled,
        rank=args.rank,
        scale=sigma,
        alive=~dead_feature_mask(emp_layout),
        residual_floor=args.residual_floor,
    )
    print(
        f"  pooled windows={int(diagnostics['n_windows'])}  "
        f"alive features={int(diagnostics['n_features_alive'])}  "
        f"leading mode={diagnostics['leading_eigenvalue_share']:.1%}  "
        f"top-{args.rank}={diagnostics['retained_eigenvalue_share']:.1%}"
    )

    # ---- 3. bridge to the model grid --------------------------------------- #
    if args.n_channels != n_channels_model:
        raise SystemExit(
            f"--n-channels {args.n_channels} must equal the model's channel count "
            f"{n_channels_model}; the pair index is categorical and cannot be mapped"
        )
    noise = resample_over_frequency(
        emp_noise,
        source_layout=emp_layout,
        source_freqs=emp_freqs,
        target_layout=model_layout,
        target_freqs=model_freqs,
        residual_floor=args.residual_floor,
    )

    # ---- 4. two Fisher matrices from one Jacobian -------------------------- #
    fisher_iso = whitened_fisher(jac, StructuredNoise.isotropic(n_obs, sigma))
    fisher_white = whitened_fisher(jac, noise)

    # Cross-check the Woodbury isotropic path against torch's own J'J. This is a
    # genuinely independent accumulation (float32 in torch vs float64 here), so it
    # catches a bug the numpy-only comparison could not. It is unavailable on a
    # cache hit, where no torch tensor exists -- reported as None rather than
    # replaced by a tautological numpy-vs-numpy comparison.
    if cached is None:
        baseline = fim_unscaled_t.detach().cpu().numpy().astype(np.float64) / sigma**2
        consistency: float | None = float(
            np.abs(fisher_iso - baseline).max() / np.abs(baseline).max()
        )
        print(f"  isotropic path reproduces J'J/sigma^2 to rel {consistency:.2e}")
    else:
        consistency = None
        print("  (isotropic-vs-torch cross-check skipped: Jacobian came from cache)")

    print("\ncomputing the full certificate under both noise models ...", flush=True)
    report_iso = certificate_report(
        fisher_iso,
        theta_raw=theta_raw,
        n_regions=n_regions,
        kappa_star=args.kappa_star,
        rcond=args.rcond,
    )
    report_white = certificate_report(
        fisher_white,
        theta_raw=theta_raw,
        n_regions=n_regions,
        kappa_star=args.kappa_star,
        rcond=args.rcond,
    )
    basis_iso = report_iso.pop("_basis_b_raw")
    report_white.pop("_basis_b_raw")
    geometry = geometry_comparison(fisher_iso, fisher_white, basis_iso)

    tau_iso = _tau_plane(fisher_iso, theta_raw)
    tau_white = _tau_plane(fisher_white, theta_raw)

    print(
        f"\nidentified  A(log): iso {report_iso['n_identified_A_log']:3d} -> "
        f"wht {report_white['n_identified_A_log']:3d}   "
        f"B(raw): iso {report_iso['n_identified_B_raw']:3d} -> "
        f"wht {report_white['n_identified_B_raw']:3d}   of {n_params}"
    )
    print(f"tau-plane   iso {tau_iso['nearest_landmark']}   wht {tau_white['nearest_landmark']}")
    g = geometry.get("identified_subspace_gain")
    if g:
        print(
            f"identified-subspace gain over {g['n_directions']} directions: "
            f"min {g['min']:.3f}  median {g['median']:.3f}  max {g['max']:.3f}  "
            f"spread {g['max_over_min']:.2f}x"
        )
    print(
        f"trace ratio {geometry['trace_ratio']:.4f}   "
        f"leading-eig ratio {geometry['leading_eigenvalue_ratio']:.4f}   "
        f"rel Frobenius {geometry['relative_frobenius_difference']:.4f}"
    )
    for k in (10, 20):
        if f"top{k}_subspace_overlap" in geometry:
            print(
                f"top-{k} subspace overlap (1 = unrotated): "
                f"{geometry[f'top{k}_subspace_overlap']:.4f}"
            )
    print()
    hdr = "%-38s %12s %12s %8s %8s"
    print(hdr % ("estimand", "1-k iso", "1-k wht", "rhoA iso", "rhoA wht"))
    print("-" * 84)
    by_name = {r["estimand"]: r for r in report_white["rows"]}
    for r in report_iso["rows"]:
        if not r["is_ei_estimand"]:
            continue
        w = by_name[r["estimand"]]
        print(
            "%-38s %12.4e %12.4e %8.3f %8.3f"
            % (
                r["estimand"],
                r["one_minus_kappa_target"],
                w["one_minus_kappa_target"],
                r["A_rho_log"],
                w["A_rho_log"],
            )
        )

    payload = {
        "meta": {
            "script": "run_whitened_certificate.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": args.config,
            "seed": args.seed,
            "n_steps": args.n_steps,
            "band_hz": list(band),
            "n_observations": n_obs,
            "n_params": n_params,
            "rank": args.rank,
            "noise_shape": args.noise_shape,
            "residual_floor": args.residual_floor,
            "n_subjects_requested": args.max_subjects,
            "n_channels": args.n_channels,
            "win_sec": args.win_sec,
            "kappa_star": args.kappa_star,
            "rcond": args.rcond,
            "sigma": sigma,
            "observable_signal_std": signal_std,
            "sigma_convention": "sigma = observable_signal_std / 40",
            "jacobian_cache_key": cache_key,
            "jacobian_from_cache": cached is not None,
            "model_frequencies": model_freqs.tolist(),
            "empirical_frequencies": emp_freqs.tolist(),
            "dead_features": int(dead.sum()),
            "dead_fraction": float(dead.mean()),
            "max_abs_jacobian_on_dead_features": dead_row_norm,
            "isotropic_path_relative_error_vs_JtJ": consistency,
            "scope_caveat": (
                "empirical channel indices are NOT mapped to the simulated sensor "
                "geometry; this is an anisotropic-noise stress test, not empirical "
                "whitening"
            ),
        },
        "noise_estimate": diagnostics,
        "geometry": geometry,
        "tau_plane": {"isotropic": tau_iso, "whitened": tau_white},
        "certificate_isotropic": report_iso,
        "certificate_whitened": report_white,
    }
    out_path = out_dir / "whitened_certificate.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    np.save(out_dir / "fisher_whitened.npy", fisher_white)
    np.save(out_dir / "fisher_isotropic.npy", fisher_iso)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
