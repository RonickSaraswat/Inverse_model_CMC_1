"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmc_inverse.evaluation.fisher_information import (
    compute_fim,
    theta_observable_at_raw,
)
from cmc_inverse.evaluation.prior_collapse import (
    confounder_scaled_prior_precision,
    laplace_contrast_diagnostic,
)
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.scripts.run_estimable_direction_naming import (
    _apply_lead_field_reference,
    _flat_observable_std,
    _lead_field_numpy,
    _parse_band,
    _tensor_lead_field,
    _theta_raw_from_sample,
)
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

DEFAULT_CONTRASTS: tuple[str, ...] = (
    "global_H_e_minus_H_i",
    "global_tau_e_minus_tau_i",
    "global_E_to_I_minus_I_to_E_gains",
)


def _sorted_psd_eig(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descending symmetric eigendecomposition with negatives clipped to zero."""

    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], a_min=0.0, a_max=None)
    return eigvals, eigvecs[:, order]


def build_anchor_fim(
    *,
    config: Path,
    seed: int,
    n_anatomies: int,
    n_steps: int,
    observable: str,
    band_text: str,
    lead_field_reference: str,
    anatomy_index: int = 0,
) -> dict[str, Any]:
    """Reconstruct the anchored raw-theta FIM exactly as the certificate does.

    This mirrors ``run_estimable_direction_naming.run_analysis``. With the default
    ``anatomy_index=0`` and ``n_anatomies=1`` the FIM is bit-for-bit the object
    behind the accepted certificate-vs-B3 comparison; larger ``n_anatomies`` with a
    non-zero ``anatomy_index`` selects a distinct anatomy from the same seeded batch
    for robustness sweeps (``sample[0]`` is invariant to the batch size).
    """

    cfg = load_config(config)
    sim_cfg = make_simulation_config(cfg)
    sim_cfg = replace(sim_cfg, n_steps=n_steps, noise_std=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    samples = simulate_batch(sim_cfg, n_anatomies, rng)
    if not 0 <= anatomy_index < len(samples):
        raise ValueError(
            f"anatomy_index {anatomy_index} out of range for {len(samples)} anatomies"
        )
    sample = samples[anatomy_index]

    lead_field_np = _apply_lead_field_reference(
        _lead_field_numpy(sample.lead_field),
        reference=lead_field_reference,
    )
    model = InverseModel.from_config(
        cfg,
        lead_field=_tensor_lead_field(lead_field_np, dtype=sample.lead_field.dtype),
        n_sim_steps=n_steps,
        dt=sim_cfg.dt,
    )
    model.eval()
    model.set_lead_field(_tensor_lead_field(lead_field_np, dtype=sample.lead_field.dtype))
    if model.use_delays:
        model.set_distances(sample.distances)

    fs = 1000.0 / float(getattr(model.simulator, "dt", 1.0))
    band = _parse_band(band_text)
    theta_raw = _theta_raw_from_sample(sample)  # [R, 13]

    with torch.no_grad():
        clean_observable = theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=torch.as_tensor(
                theta_raw.reshape(-1),
                dtype=sample.params.dtype,
                device=sample.params.device,
            ),
            observable=observable,  # type: ignore[arg-type]
            n_steps=n_steps,
            band=band,
            fs=fs,
        )
    signal_std = _flat_observable_std(clean_observable)

    fim_unscaled = (
        compute_fim(
            model,
            sample,
            wrt="theta",
            observable=observable,  # type: ignore[arg-type]
            n_steps=n_steps,
            band=band,
            fs=fs,
        )
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64, copy=False)
    )
    n_regions = int(sample.sc.shape[0])
    return {
        "fim_unscaled": fim_unscaled,
        "theta_raw": theta_raw,
        "n_regions": n_regions,
        "signal_std": float(signal_std),
    }


def eigendirection_scale0_contractions(
    fim_scaled: np.ndarray,
    prior_diag: np.ndarray,
    eigvecs: np.ndarray,
    *,
    rcond: float,
) -> np.ndarray:
    """Target-only scale=0 contraction kappa(v_i; sigma) for each eigenvector."""

    contractions = np.empty(eigvecs.shape[1], dtype=np.float64)
    for idx in range(eigvecs.shape[1]):
        v = eigvecs[:, idx].astype(np.float64, copy=False)
        prior_matrix = confounder_scaled_prior_precision(prior_diag, v, scale=0.0)
        diag = laplace_contrast_diagnostic(fim_scaled, prior_matrix, v, rcond=rcond)
        contractions[idx] = float(diag.contraction_ratio)
    return contractions


def contrast_scale0_contraction(
    fim_scaled: np.ndarray,
    prior_diag: np.ndarray,
    contrast: np.ndarray,
    *,
    rcond: float,
) -> float:
    """Target-only scale=0 contraction of an arbitrary raw-theta direction."""

    prior_matrix = confounder_scaled_prior_precision(prior_diag, contrast, scale=0.0)
    diag = laplace_contrast_diagnostic(fim_scaled, prior_matrix, contrast, rcond=rcond)
    return float(diag.contraction_ratio)


def _orthonormal_columns(matrix: np.ndarray, *, rcond: float) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, sv, _ = np.linalg.svd(mat, full_matrices=False)
    max_sv = float(sv[0]) if sv.size else 0.0
    if max_sv <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    return u[:, sv > (float(rcond) * max_sv)]


# Named single-parameter and gain-group physical templates used only to report the
# *physical identity* of d* (Jacobian-invariant sanity read, not a verdict driver).
_IDENTITY_TEMPLATES: tuple[str, ...] = (
    "global_tau_e",
    "global_tau_i",
    "global_H_e",
    "global_H_i",
    "global_E_to_I_gains",
    "global_I_to_E_gains",
    "global_E_to_E_gains",
)
