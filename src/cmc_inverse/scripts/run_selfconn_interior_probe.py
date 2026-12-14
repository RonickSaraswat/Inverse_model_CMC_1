"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

import argparse
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np

# The pre-declared admissible self-gain set, read from
# outputs/selfconn_admissibility_low_20260727. Anything outside it
# fails the aperiodic-exponent gate and is a mechanism probe only.
_ADMISSIBLE_SELF_GAINS = (0.0, 0.675, 1.6875, 3.375)


def _parse_floats(value: str) -> list[float]:
    out = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not out or any(v < 0.0 for v in out):
        raise argparse.ArgumentTypeError("expected comma-separated non-negative floats")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--matched-leadfield", type=Path, required=True)
    parser.add_argument("--jacobian-manifest", type=Path, required=True)
    parser.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--band", type=_parse_floats, default=[1.0, 45.0])
    parser.add_argument("--background-drive", type=float, default=0.5)
    parser.add_argument(
        "--self-gains",
        type=_parse_floats,
        default=[1.6875, 5.0625, 8.4375, 16.875, 33.75],
        help=(
            "Physical self-connection gains to probe. Only values in "
            f"{list(_ADMISSIBLE_SELF_GAINS)} are admissible; the rest are "
            "mechanism probes and are labelled as such in the artifact."
        ),
    )
    parser.add_argument(
        "--prior-whiten",
        action="store_true",
        help=(
            "report rho and kappa on prior-normalised Fisher information (F, Pi) instead of on F alone. "
            "Off by default so the published artefact reproduces."
        ),
    )
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def probe_one_self_gain(
    *,
    args: argparse.Namespace,
    self_gain: float,
) -> dict[str, Any]:
    """Install one operating point and return its certificate report.

    Everything is rebuilt per point: the operating point patches module globals
    that the parameter draw reads, so the sample must be redrawn after the patch,
    not before.
    """

    import torch

    from cmc_inverse.cmc.node_torch import PARAM_BOUNDS
    from cmc_inverse.evaluation.fisher_information import (
        compute_theta_fim_at_raw,
        theta_observable_at_raw,
    )
    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.scripts.run_b3_laplace_map_contrasts import resolve_b3_lead_fields
    from cmc_inverse.scripts.run_eic_stage0 import _theta_raw_from_sample
    from cmc_inverse.scripts.run_matched_jacobian import install_operating_point
    from cmc_inverse.scripts.run_whitened_certificate import certificate_report
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    installed = install_operating_point(
        background_drive=float(args.background_drive), self_gain=float(self_gain)
    )

    cfg = load_config(str(args.config))
    sim_cfg = replace(make_simulation_config(cfg), n_steps=int(args.n_steps), noise_std=0.0)
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))
    samples = simulate_batch(sim_cfg, 1, rng)
    n_regions = int(samples[0].sc.shape[0])

    geometry_args = Namespace(
        lead_field_provider="matched-bem",
        lead_field_reference="none",
        lead_field_scale="none",
        bem_metadata_output=None,
        channel_certificate=args.certificate,
        matched_leadfield=args.matched_leadfield,
        jacobian_manifest=args.jacobian_manifest,
        background_drive=float(args.background_drive),
        self_gain=float(self_gain),
    )
    lead_fields, _ = resolve_b3_lead_fields(
        args=geometry_args, samples=samples, n_regions=n_regions
    )
    sample = replace(samples[0], lead_field=lead_fields[0])
    model = InverseModel.from_config(
        cfg,
        lead_field=sample.lead_field,
        n_sim_steps=int(args.n_steps),
        dt=sim_cfg.dt,
    )
    model.eval()
    fs = 1000.0 / float(model.simulator.dt)
    band = (float(args.band[0]), float(args.band[1]))

    theta_raw = _theta_raw_from_sample(sample)
    theta_flat = torch.as_tensor(theta_raw.reshape(-1), dtype=torch.float32)
    with torch.no_grad():
        clean = theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=theta_flat,
            observable="csd",
            n_steps=int(args.n_steps),
            band=band,
            fs=fs,
        )
    clean_np = clean.detach().cpu().numpy().astype(np.float64)
    signal_std = float(np.sqrt(np.mean((clean_np - clean_np.mean()) ** 2)))
    sigma = signal_std / 40.0

    # J'J in forward mode. For isotropic noise F = J'J / sigma^2, which run_matched
    # _jacobian verified against the Woodbury path to relative 1.75e-05.
    jtj_t, jac_t = compute_theta_fim_at_raw(
        model=model,
        sample=sample,
        theta_raw=theta_flat,
        observable="csd",
        n_steps=int(args.n_steps),
        band=band,
        fs=fs,
        jacobian_mode="forward",
        return_jacobian=True,
    )
    jtj = jtj_t.detach().cpu().numpy().astype(np.float64)
    fisher = jtj / sigma**2

    if getattr(args, "prior_whiten", False):
        from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
        from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
        from cmc_inverse.evaluation.spectral_kappa import invariant_rows

        inv = invariant_rows(
            jac_t.detach().cpu().numpy().astype(np.float64),
            prior_precision_diag=local_theta_prior_precision_diag(n_regions),
            sigma=sigma,
            contrasts={n: f.raw_gradient(theta_raw) for n, f in EI_ESTIMANDS.items()},
            kappa_star=float(args.kappa_star),
        )
        report = {
            "n_identified_A_log": inv["identified_dimension"],
            "n_identified_B_raw": inv["identified_dimension"],
            "rows": [
                {
                    "estimand": k,
                    "is_ei_estimand": True,
                    "A_rho_log": v["rho_invariant"],
                    "kappa_target": v["kappa_lower_bound"],
                    "A_kappa_dstar": float("nan"),
                    "A_dstar_identity": [],
                }
                for k, v in cast(dict[str, dict[str, float]], inv["estimands"]).items()
            ],
            "invariant": True,
        }
    else:
        report = certificate_report(
            fisher,
            theta_raw=theta_raw,
            n_regions=n_regions,
            kappa_star=float(args.kappa_star),
            rcond=float(args.rcond),
        )
        report.pop("_basis_b_raw", None)

    slot = 13
    low, high = PARAM_BOUNDS[slot]
    effective = float(installed["effective_self_gain_in_raw_theta"])
    admissible = any(abs(float(self_gain) - v) < 1e-9 for v in _ADMISSIBLE_SELF_GAINS)
    return {
        "requested_self_gain": float(self_gain),
        "effective_self_gain": effective,
        "clamped": not bool(installed["self_gain_representable_in_raw_theta"]),
        "param_bounds_self": [float(low), float(high)],
        "raw_theta_self": float(
            np.asarray(theta_raw, dtype=np.float64).reshape(n_regions, -1)[0, slot]
        ),
        "log_metric_jacobian_self": float(
            _log_metric_self(theta_raw=theta_raw, n_regions=n_regions, slot=slot)
        ),
        "admissible_by_predeclared_gate": admissible,
        "observable_signal_std": signal_std,
        "sigma": sigma,
        "n_identified_A_log": report["n_identified_A_log"],
        "rows": report["rows"],
    }


def _log_metric_self(*, theta_raw: np.ndarray, n_regions: int, slot: int) -> float:
    """``d log(phi) / d theta`` at the first region's s0 slot.

    Reported per point because it is the quantity the clamp collapses: ~1.9e-3 on
    the wall of the box against ~0.59 mid-box, a factor of about 310.
    """

    from cmc_inverse.evaluation.log_contrasts import log_metric_jacobian_diag

    g_log = log_metric_jacobian_diag(theta_raw)
    return float(g_log[slot])


def _print_table(points: list[dict[str, Any]]) -> None:
    names = [str(r["estimand"]) for r in points[0]["rows"] if r["is_ei_estimand"]]
    print("\n" + "=" * 104)
    print("rho_A vs physical self-connection gain (matched geometry, drive 0.5)")
    print("=" * 104)
    header = f"{'estimand':<38}" + "".join(f"{p['effective_self_gain']:>13.4f}" for p in points)
    print(header)
    print(
        f"{'  (admissible by gate?)':<38}"
        + "".join(
            f"{('yes' if p['admissible_by_predeclared_gate'] else 'NO'):>13}" for p in points
        )
    )
    print(
        f"{'  (clamped?)':<38}"
        + "".join(f"{('CLAMP' if p['clamped'] else '-'):>13}" for p in points)
    )
    print("-" * 104)
    for name in names:
        cells = ""
        for p in points:
            row = next(r for r in p["rows"] if r["estimand"] == name)
            cells += f"{float(row['A_rho_log']):>13.4f}"
        print(f"{name[:37]:<38}{cells}")
    print("-" * 104)
    print(
        f"{'n_identified_A_log':<38}" + "".join(f"{p['n_identified_A_log']:>13d}" for p in points)
    )
    print(
        f"{'d log(phi)/d theta at s0':<38}"
        + "".join(f"{p['log_metric_jacobian_self']:>13.4e}" for p in points)
    )
    print(
        f"{'observable_signal_std':<38}"
        + "".join(f"{p['observable_signal_std']:>13.1f}" for p in points)
    )
