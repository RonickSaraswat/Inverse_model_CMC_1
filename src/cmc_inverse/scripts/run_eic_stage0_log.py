"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

from typing import Any

import numpy as np

from cmc_inverse.evaluation.log_contrasts import (
    IDENTITY_AXES,
)

DEFAULT_ESTIMANDS: tuple[str, ...] = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    # The DCM-literature estimand, in scope only since the self-connections were
    # added: log(g_ii/g_ee) in the sense of Hauke et al. (2025).
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
    "log_tau_ratio",
)

DEFAULT_IDENTITY_AXES: tuple[str, ...] = tuple(IDENTITY_AXES)

# The anchor sigma reconciled between this certificate and the companion
# full-prior analysis. Kept explicit so a change here can never silently
# desynchronise the two.
#
# The anchor is defined by the run-level convention ``sigma = signal_std / 40``,
# where ``signal_std`` is the standard deviation of the clean CSD feature vector
# at the operating point. "SNR = 40" is therefore a *label for that ratio*, not a
# field measurement — see the empirical anchor, where the realistic resting-CSD
# ratio is ~1.7.
#
# Re-anchored 2026-07-26 for the 19-parameter model (self-connections added):
#   13-param model: signal_std = 30.350307  ->  sigma = 0.7587576866149902
#   19-param model: signal_std =  6.853679  ->  sigma = 0.1713419795036316
# The six self-inhibition terms damp the circuit, shrinking the observable ~4.4x.
# Because sigma is defined *relative* to signal_std, the noise regime is
# unchanged; holding the old sigma would silently have run the new model at an
# effective ratio of ~9 instead of 40.
ANCHOR_SIGMA: float = 0.1713419795036316
LEGACY_13_PARAM_ANCHOR_SIGMA: float = 0.7587576866149902


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError("cannot normalise a zero vector")
    return vec / norm


def _identity_cosines(
    direction: np.ndarray,
    axes: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows = [
        {"axis": name, "abs_cosine": abs(float(direction @ axis))} for name, axis in axes.items()
    ]
    rows.sort(key=lambda item: float(item["abs_cosine"]), reverse=True)  # type: ignore[arg-type]
    return rows


def _project(basis: np.ndarray, vec: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the projection of ``vec`` onto ``basis`` and its retained fraction."""

    norm = float(np.linalg.norm(vec))
    if basis.shape[1] == 0 or norm <= 0.0:
        return np.zeros_like(vec), 0.0
    proj = basis @ (basis.T @ vec)
    return proj, float(np.linalg.norm(proj) / norm)


# --------------------------------------------------------------------------- #
# Noise-scale crossing: turning the negative into a design specification
# --------------------------------------------------------------------------- #

DEFAULT_SWEEP_RATIOS: tuple[float, ...] = (
    10.0,
    4.0,
    2.0,
    1.0,
    0.5,
    0.25,
    0.1,
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6,
)


def _print_report(result: dict[str, Any]) -> None:
    meta = result["meta"]
    sub = result["subspace"]
    print("=" * 96)
    print("EIC Stage-0 (LOG COORDINATES) — corrected E/I estimands")
    print("=" * 96)
    print(
        f"anchor: seed={meta['seed']} n_steps={meta['n_steps']} sigma={meta['sigma']:.6f} "
        f"p={meta['n_params']} R={meta['n_regions']} band={meta['band']}"
    )
    print(
        f"identified subspace: A(log-Fisher) |S|={sub['A_n_identified_log']}/{meta['n_params']}   "
        f"B(raw-Fisher) |S|={sub['B_n_identified_raw']}/{meta['n_params']}  "
        f"(kappa*={meta['kappa_star']}, rho_min={meta['rho_min']})"
    )
    print("-" * 96)
    print(
        f"{'estimand':<36}{'k(c)':>7}{'A_rho':>8}{'A_k(d*)':>9}  "
        f"{'A d* identity':<26}{'A verdict':<32}"
    )
    for row in result["rows"]:
        ident = row["A_dstar_identity"]
        ident_str = f"{ident[0]['axis']:<18}{ident[0]['abs_cosine']:.3f}" if ident else "-"
        flag = " " if row["is_ei_estimand"] else "*"
        print(
            f"{flag}{row['estimand']:<35}{row['kappa_target']:>7.3f}{row['A_rho']:>8.3f}"
            f"{row['A_kappa_dstar']:>9.4f}  {ident_str:<26}{row['A_verdict']:<32}"
        )
    print("  (* = not an E/I estimand; retained as a diagnostic)")
    print("-" * 96)
    print("Analysis B (published continuation, raw-Fisher subspace):")
    print(
        f"{'estimand':<36}{'rho_raw':>9}{'rho_log':>9}{'k(d*)':>9}  "
        f"{'B d* identity':<26}{'corrected verdict':<32}"
    )
    for row in result["rows"]:
        ident = row["B_dstar_identity"]
        ident_str = f"{ident[0]['axis']:<18}{ident[0]['abs_cosine']:.3f}" if ident else "-"
        print(
            f" {row['estimand']:<35}{row['B_rho_raw']:>9.3f}{row['B_rho_log']:>9.3f}"
            f"{row['B_kappa_dstar']:>9.4f}  {ident_str:<26}{row['B_verdict_corrected']:<32}"
        )
    print("-" * 96)

    inv = max(float(r["kappa_invariance"]["abs_difference"]) for r in result["rows"])
    print(f"kappa raw-vs-log coordinate invariance: max |difference| = {inv:.3e}")
    lsm = max(
        float(r["log_sum_vs_mean_log"]["max_rel_gradient_difference"]) for r in result["rows"]
    )
    print(f"log(sum) vs mean(log) gradient: max relative difference = {lsm:.3e}")

    print("-" * 96)
    b4 = result["tau_plane_test_B4"]
    diag = b4["diagnosis"]
    print("B4 — 2x2 Fisher in the node-averaged (log tau_e, log tau_i) plane:")
    print(
        f"  eigenvalues (desc): {diag['eigenvalues_descending'][0]:.4e}, "
        f"{diag['eigenvalues_descending'][1]:.4e}   ratio={diag['eigenvalue_ratio']:.3e}"
    )
    print(
        f"  stiff eigenvector : ({diag['stiff_eigenvector'][0]:+.4f}, "
        f"{diag['stiff_eigenvector'][1]:+.4f})   angle={diag['stiff_angle_deg']:.2f} deg"
    )
    print(f"  nearest landmark  : {diag['nearest_landmark']}")
    for item in diag["landmark_abs_cosines"]:
        print(f"      |cos| to {item['direction']:<20}= {item['abs_cosine']:.4f}")
    print(f"  => {b4['interpretation_key'][diag['nearest_landmark']]}")
    print("  plane-restricted information (all other parameters held fixed):")
    for item in b4["landmark_directions"]:
        print(
            f"      {item['direction']:<20} F={item['fisher_information']:.4e}  "
            f"plane-kappa={item['plane_restricted_contraction']:.4f}"
        )
    sweep = result.get("sigma_sweep")
    if sweep:
        print("-" * 96)
        print("NOISE-SCALE SWEEP — kappa(c) vs sigma/sigma_anchor  (|S| = raw-Fisher subspace)")
        names = list(sweep["grid"][0]["kappa_target"])
        header = f"{'sigma/sig0':>11}{'|S|':>6}" + "".join(f"{n[:16]:>18}" for n in names)
        print(header)
        for row in sweep["grid"]:
            line = f"{row['sigma_ratio']:>11.1e}{row['n_identified_raw']:>6d}"
            line += "".join(f"{row['kappa_target'][n]:>18.6f}" for n in names)
            print(line)
        print()
        print(
            "CROSSING — noise reduction required to certify each estimand at kappa* "
            f"= {sweep['kappa_star']}"
        )
        print(f"{'estimand':<36}{'sigma*/sig0':>13}{'SNR gain':>12}{'info gain':>14}")
        for name, cross in sweep["crossings"].items():
            if cross.get("already_certified_at_anchor"):
                print(f"{name:<36}{'-':>13}{'already certified at anchor':>26}")
            elif cross["crossed"]:
                print(
                    f"{name:<36}{cross['sigma_ratio_star']:>13.3e}"
                    f"{cross['snr_gain_required']:>12.3g}x"
                    f"{cross['information_gain_required']:>13.3g}x"
                )
            else:
                print(
                    f"{name:<36}{'< ' + format(cross['searched_down_to_sigma_ratio'], '.0e'):>13}"
                    f"{'NOT REACHED (bound only)':>26}"
                )

    print("-" * 96)
    print(f"PRIMARY VERDICT (Analysis A, E/I estimands only): {result['verdict_primary']}")
    if result["surviving_ei_estimands"]:
        print(f"  SURVIVORS: {result['surviving_ei_estimands']}")
        print("  >>> A survivor changes the paper's claim. Report it; do not reshape it.")
