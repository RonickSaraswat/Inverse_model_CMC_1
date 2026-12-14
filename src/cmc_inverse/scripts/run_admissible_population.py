"""The certificate over a population of admissible operating points.

Why this exists
---------------
Every headline number so far comes from one operating point (seed 11) whose
self-connection gain is clamped by an encoder-convenience box floor of 5.0 to a
value that fails the pre-declared aperiodic-exponent gate (PROJECT_STATUS 6.3d).
That is two caveats at once: n = 1, and inadmissible.

This script removes both. It lowers the self-connection box floor so the
requested gain (1.6875) is representable -- run_box_floor_probe.py showed the
floor changes the kappa lower bound by at most 0.0014 at fixed physics -- and then,
for each simulator draw (seed), it

1. evaluates the pre-declared admissibility gate on that draw, exactly as
   run_selfconn_gate_boundary.py does (rate in ADMISSIBLE_RATE_HZ, exponent in
   ADMISSIBLE_EXPONENT, unclamped physical path), and
2. computes the invariant certificate at that draw with the matched BEM geometry,
   at the conservative Weyl floor (2.26e-6 ||J W||_F / s_max), via the same
   probe used by the box-floor experiment.

Each seed redraws the anatomy (SC, tract lengths, inter-regional gains) and the
per-node tau_e, tau_i, H_e, H_i. Results are checkpointed per seed, so the run can
be stopped and resumed; rerunning skips seeds already written.

Nothing about admissibility is decided here: the gate and its thresholds are the
ones fixed in advance. Inadmissible draws are kept in the artefact and
reported, not dropped.
"""

from __future__ import annotations

import argparse
import json
import time
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SELF_GAIN = 1.6875


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--matched-leadfield", type=Path, required=True)
    p.add_argument("--jacobian-manifest", type=Path, required=True)
    p.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    p.add_argument("--first-seed", type=int, default=11)
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--n-steps", type=int, default=1000)
    p.add_argument("--band", default="1,45")
    p.add_argument("--slope-band", default="2,40")
    p.add_argument("--burn-in-frac", type=float, default=0.25)
    p.add_argument("--background-drive", type=float, default=0.5)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument("--max-new-seeds", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def _band(text: str) -> tuple[float, float]:
    lo, hi = (float(v) for v in text.split(","))
    return lo, hi


def gate_at_seed(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """The pre-declared gate on one draw, via the same functions the gate study used."""

    import cmc_inverse.cmc.node as node_mod
    from cmc_inverse.scripts.run_operating_point_drive_sweep import set_background_drive
    from cmc_inverse.scripts.run_selfconn_admissibility import (
        ADMISSIBLE_EXPONENT,
        ADMISSIBLE_RATE_HZ,
        _install_self_gain,
        _measure_operating_point,
    )

    original = node_mod._default_gains
    try:
        set_background_drive(float(args.background_drive))
        _install_self_gain(SELF_GAIN, original)
        m = _measure_operating_point(
            Path(args.config),
            int(seed),
            int(args.n_steps),
            _band(args.slope_band),
            float(args.burn_in_frac),
        )
    finally:
        node_mod._default_gains = original
        set_background_drive(0.0)
    rate_ok = ADMISSIBLE_RATE_HZ[0] <= m["pyramidal_rate_hz"] <= ADMISSIBLE_RATE_HZ[1]
    exp = m["aperiodic_exponent"]
    exp_ok = bool(np.isfinite(exp)) and ADMISSIBLE_EXPONENT[0] <= exp <= ADMISSIBLE_EXPONENT[1]
    return {
        "pyramidal_rate_hz": float(m["pyramidal_rate_hz"]),
        "aperiodic_exponent": float(exp),
        "rate_ok": bool(rate_ok),
        "exponent_ok": bool(exp_ok),
        "state_clamped": bool(m["state_clamped"]),
        "any_nan": bool(m["any_nan"]),
        "admissible": bool(rate_ok and exp_ok and not m["state_clamped"] and not m["any_nan"]),
    }


def jacobians_at_seed(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Matched-BEM Jacobian at one draw, in float32 and in float64.

    Same construction as run_selfconn_interior_probe.probe_one_self_gain (which
    the box-floor experiment used), extended to the second precision so the
    Jacobian error can be measured at this draw rather than carried over from
    seed 11.
    """

    from dataclasses import replace

    import torch

    from cmc_inverse.evaluation.fisher_information import (
        compute_theta_fim_at_raw,
        theta_observable_at_raw,
    )
    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.scripts.run_b3_laplace_map_contrasts import resolve_b3_lead_fields
    from cmc_inverse.scripts.run_eic_stage0 import _theta_raw_from_sample
    from cmc_inverse.scripts.run_matched_jacobian import install_operating_point
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    installed = install_operating_point(
        background_drive=float(args.background_drive), self_gain=SELF_GAIN
    )
    cfg = load_config(str(args.config))
    sim_cfg = replace(make_simulation_config(cfg), n_steps=int(args.n_steps), noise_std=0.0)
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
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
        self_gain=SELF_GAIN,
    )
    lead_fields, _ = resolve_b3_lead_fields(
        args=geometry_args, samples=samples, n_regions=n_regions
    )
    sample = replace(samples[0], lead_field=lead_fields[0])
    band = _band(args.band)
    theta_raw = _theta_raw_from_sample(sample)

    out: dict[str, Any] = {
        "theta_raw": theta_raw,
        "n_regions": n_regions,
        "effective_self_gain": float(installed["effective_self_gain_in_raw_theta"]),
        "clamped": not bool(installed["self_gain_representable_in_raw_theta"]),
    }
    for name, dt in (("j32", torch.float32), ("j64", torch.float64)):
        model = InverseModel.from_config(
            cfg, lead_field=sample.lead_field, n_sim_steps=int(args.n_steps), dt=sim_cfg.dt
        )
        model.eval()
        model.simulator.to(dt)
        model.forward_model.to(dt)
        fs = 1000.0 / float(model.simulator.dt)
        theta_t = torch.as_tensor(theta_raw.reshape(-1), dtype=dt)
        if name == "j64":
            with torch.no_grad():
                clean = theta_observable_at_raw(
                    model=model,
                    sample=sample,
                    theta_raw=theta_t,
                    observable="csd",
                    n_steps=int(args.n_steps),
                    band=band,
                    fs=fs,
                )
            c = clean.detach().cpu().numpy().astype(np.float64)
            out["signal_std"] = float(np.sqrt(np.mean((c - c.mean()) ** 2)))
        _, jac = compute_theta_fim_at_raw(
            model=model,
            sample=sample,
            theta_raw=theta_t,
            observable="csd",
            n_steps=int(args.n_steps),
            band=band,
            fs=fs,
            jacobian_mode="forward",
            dtype=dt,
            return_jacobian=True,
        )
        out[name] = jac.detach().cpu().numpy().astype(np.float64)
    return out


FWD_REV_REL = 2.26e-6

# A draw is decidable only if its Jacobian error eps is below this fraction of the
# resolution scale sigma*sqrt(1/kappa* - 1), the singular value at which a direction
# counts as resolved. Fixed on 2026-10-26 after inspecting the first 33 draws and
# before the remaining 167 were summarised: seed 30 had eps at 0.65 of that scale,
# where shifting every singular value by eps leaves the bound uninformative. Seed 11,
# the manuscript's anchor, sits at 0.005. The value is a declared convention, not a
# measurement; the summary also reports counts at other cut-offs so it can be checked.
DECIDABLE_FRACTION = 0.10


def is_decidable(cert: dict[str, Any], fraction: float = DECIDABLE_FRACTION) -> bool:
    """Recomputed from the stored ratio, so saved draws need no rerun."""
    return bool(cert["eps_over_resolution_scale"] < fraction)


def _target_only(w: np.ndarray, s: np.ndarray, sigma: float, nu: float) -> float:
    """g / (1 + g), g = sigma^2/nu sum w^2/s^2; a zero s carrying weight gives 1."""
    if np.any((s <= 0.0) & (w != 0.0)):
        return 1.0
    keep = s > 0.0
    g = sigma**2 / nu * float(np.sum(w[keep] ** 2 / s[keep] ** 2))
    return g / (1.0 + g)


def certificate_from_jacobians(
    jd: dict[str, Any],
    kappa_star: float,
    snr: float = 40.0,
    *,
    root: np.ndarray | None = None,
    gradients: dict[str, np.ndarray] | None = None,
    with_upper: bool = False,
    eta_form: bool = False,
    eps_relative: float | None = None,
) -> dict[str, Any]:
    """Invariant certificate at one draw, with a lower bound valid under Weyl.

    eps is this draw's Jacobian error, the larger of the measured single- versus
    double-precision difference ||(J32 - J64) W||_2 and the seed-11
    extrapolation 2.26e-6 ||J W||_F. By Weyl, every exact singular value lies
    within eps of the computed one, so replacing each s_i by s_i + eps gives the
    smallest admissible g and the smallest admissible full-prior contraction.
    kappa_lower is the larger of the two resulting bounds: the first by Eq. (4),
    the second by Appendix B(iv). Both treat the computed singular vectors as
    exact, the limitation already stated in the manuscript.

    A draw whose eps exceeds the resolution scale sigma*sqrt(1/kappa* - 1) has no
    numerically trustworthy resolved direction; it is reported as undecided,
    never as identified.

    The keyword arguments exist for parameter vectors longer than the 152 local
    CMC parameters (run_two_condition_evoked adds condition-specific changes).
    ``root`` is the prior SD per column (default: the local CMC prior),
    ``gradients`` maps estimand names to raw gradients over those columns
    (default: EI_ESTIMANDS at theta_raw), and ``with_upper`` adds the as-computed
    target-only kappa and the eps-lowered upper bounds (every s_i ->
    max(s_i - eps, 0)). Defaults reproduce the original output exactly.

    ``eta_form`` adds the RIGOROUS two-sided bounds under the same error budget,
    keyed ``*_eta``. The s_i + eps and max(s_i - eps, 0) forms above are not
    bounds: raising or lowering the computed singular values while keeping the
    computed singular VECTORS is not justified by Weyl's inequality, which
    controls values and not vectors. On these draws the raise form exceeded the
    rigorous lower bound in 846 of 846 cases (141 draws x 6 estimands), and the
    external reviewer's adversarial search violates it in 48 of 60 mid-range
    problems, worst true/bound 0.709. The eta forms follow from Young's
    inequality and the monotonicity of App. C (iii); see
    :func:`cmc_inverse.scripts.analyse_eta_bounds.eta_bounds`. They are kept
    behind a flag so stored artifacts reproduce bit for bit.

    ``eps_relative`` replaces the float32-derived error budget with
    ``eps_relative * ||J W||_F``. The default budget,
    ``max(||(J32 - J64) W||_2, 2.26e-6 ||J W||_F)``, measures float32 round-off
    while every bound uses J64. Measured in float64 by forward-versus-reverse
    differentiation over all 169 admissible draws, the relative error is 1.64e-15
    (median) and 7.70e-15 (max), about 1e9 times smaller; see
    ``run_jacobian_precision_audit``. At that budget every draw is decidable and
    the two-sided interval is 4e-10 to 6e-9 wide.
    """

    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag

    j64, j32, theta = jd["j64"], jd["j32"], jd["theta_raw"]
    sigma = jd["signal_std"] / snr
    if root is None:
        root = 1.0 / np.sqrt(local_theta_prior_precision_diag(jd["n_regions"]))
    if gradients is None:
        gradients = {name: func.raw_gradient(theta) for name, func in EI_ESTIMANDS.items()}
    jw = j64 * root[None, :]
    _, sv, vt = np.linalg.svd(jw, full_matrices=False)
    smax = float(sv[0])
    fro = float(np.linalg.norm(jw, "fro"))
    eps_measured = float(np.linalg.norm((j32 - j64) * root[None, :], 2))
    eps_extrapolated = FWD_REV_REL * fro
    eps = (
        max(eps_measured, eps_extrapolated) if eps_relative is None else float(eps_relative) * fro
    )
    s_up = sv + eps
    kdir = 1.0 / (1.0 + (sv / sigma) ** 2)
    resolution_scale = sigma * np.sqrt(1.0 / kappa_star - 1.0)
    s_down = np.maximum(sv - eps, 0.0)
    rows: dict[str, Any] = {}
    for name, grad in gradients.items():
        cw = grad * root
        w = vt @ cw
        nu = float(cw @ cw)
        e = w**2 / nu
        g = sigma**2 / nu * float(np.sum(w**2 / s_up**2))
        k_target = g / (1.0 + g)
        k_full = float(np.sum(e / (1.0 + (s_up / sigma) ** 2)))
        rows[name] = {
            "rho": float(np.sqrt(np.sum(e[kdir <= kappa_star]))),
            "kappa_target_only_bound": k_target,
            "kappa_full_prior_bound": k_full,
            "kappa_full_prior_as_computed": float(np.sum(e / (1.0 + (sv / sigma) ** 2))),
            "kappa_lower": max(k_target, k_full),
            "energy_below_eps": float(np.sum(e[sv <= eps])),
        }
        if with_upper:
            rows[name].update(
                {
                    "kappa_target_only_as_computed": _target_only(w, sv, sigma, nu),
                    "kappa_target_only_upper": _target_only(w, s_down, sigma, nu),
                    "kappa_full_prior_upper": float(np.sum(e / (1.0 + (s_down / sigma) ** 2))),
                }
            )
        if eta_form:
            from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds

            rows[name].update(
                {f"{k}_eta": v for k, v in eta_bounds(w, sv, sigma, eps, nu).items()}
            )
    return {
        "sigma": sigma,
        "signal_std": jd["signal_std"],
        "s_max": smax,
        "eps_measured": eps_measured,
        "eps_extrapolated": eps_extrapolated,
        "eps": eps,
        "eps_relative_override": eps_relative,
        "eta_form": bool(eta_form),
        "eps_over_resolution_scale": eps / resolution_scale,
        "numerically_decidable": bool(eps < DECIDABLE_FRACTION * resolution_scale),
        "n_above_eps": int(np.sum(sv > eps)),
        "n_identified": int(np.sum(kdir <= kappa_star)),
        "n_identified_above_eps": int(np.sum((kdir <= kappa_star) & (sv > eps))),
        "rel_frobenius_j32_vs_j64": float(np.linalg.norm(j32 - j64) / np.linalg.norm(j64)),
        "effective_self_gain": jd["effective_self_gain"],
        "clamped": jd["clamped"],
        "rows": rows,
    }


def certificate_at_seed(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    return certificate_from_jacobians(jacobians_at_seed(args, seed), float(args.kappa_star))


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    seeds_dir = args.out / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    print(
        f"self-connection box floor lowered to {args.box_floor:g}; "
        f"requested self-gain {SELF_GAIN} is representable",
        flush=True,
    )

    n_new = 0
    for k in range(int(args.n_seeds)):
        seed = int(args.first_seed) + k
        path = seeds_dir / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        if args.max_new_seeds is not None and n_new >= int(args.max_new_seeds):
            done = len(list(seeds_dir.glob("seed_*.json")))
            print(f"paused: {done}/{args.n_seeds} seeds done. Rerun to continue.", flush=True)
            return 0
        n_new += 1
        t0 = time.time()
        rec: dict[str, Any] = {"seed": seed, "gate": gate_at_seed(args, seed)}
        try:
            rec["certificate"] = certificate_at_seed(args, seed)
        except Exception as exc:  # recorded, never silently dropped
            rec["certificate_error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = time.time() - t0
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        cert = rec.get("certificate")
        kmin = (
            min(r["kappa_lower"] for n, r in cert["rows"].items() if not n.startswith("log_tau"))
            if cert
            else float("nan")
        )
        g = rec["gate"]
        print(
            f"seed {seed:>5}  rate {g['pyramidal_rate_hz']:6.2f} Hz  "
            f"exp {g['aperiodic_exponent']:6.3f}  admissible {str(g['admissible']):5}  "
            f"|S| {cert['n_identified'] if cert else '-':>3}  "
            f"eps/res {cert['eps_over_resolution_scale'] if cert else float('nan'):.2e}  "
            f"min E/I kappa>= {kmin:.4f}  "
            f"{rec['seconds']:.1f} s",
            flush=True,
        )

    summarise(args)
    return 0


def summarise(args: argparse.Namespace) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((args.out / "seeds").glob("seed_*.json"))]
    ok = [r for r in recs if "certificate" in r]
    adm = [r for r in ok if r["gate"]["admissible"] and is_decidable(r["certificate"])]
    names = list(ok[0]["certificate"]["rows"]) if ok else []

    def stats(group: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for n in names:
            k = np.array([r["certificate"]["rows"][n]["kappa_lower"] for r in group])
            rho = np.array([r["certificate"]["rows"][n]["rho"] for r in group])
            out[n] = {
                "kappa_min": float(k.min()),
                "kappa_q05": float(np.quantile(k, 0.05)),
                "kappa_median": float(np.median(k)),
                "n_below_0.95": int((k < 0.95).sum()),
                "n_below_kstar": int((k <= args.kappa_star).sum()),
                "rho_min": float(rho.min()),
                "rho_median": float(np.median(rho)),
                "rho_max": float(rho.max()),
            }
        return out

    payload = {
        "meta": {
            "script": "run_admissible_population.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "self_gain": SELF_GAIN,
            "box_floor": float(args.box_floor),
            "background_drive": float(args.background_drive),
            "floor": (
                "per-draw Weyl: eps = max(||(J32-J64)W||_2, 2.26e-6 ||JW||_F); "
                "every s_i -> s_i + eps"
            ),
            "gate": (
                "fixed in advance: rate in ADMISSIBLE_RATE_HZ, exponent in ADMISSIBLE_EXPONENT"
            ),
            "decidable_cutoff": (
                f"eps < {DECIDABLE_FRACTION} x resolution scale; fixed after inspecting "
                "the first 33 draws (seed 30 at 0.65), before the rest were summarised"
            ),
            "seeds": [r["seed"] for r in recs],
        },
        "counts": {
            "n_draws": len(recs),
            "n_with_certificate": len(ok),
            "n_admissible": sum(r["gate"]["admissible"] for r in ok),
            "n_admissible_and_decidable": len(adm),
            "decidable_fraction": DECIDABLE_FRACTION,
            "n_undecidable": sum(not is_decidable(r["certificate"]) for r in ok),
            "n_admissible_undecidable": sum(
                r["gate"]["admissible"] and not is_decidable(r["certificate"]) for r in ok
            ),
            "n_admissible_and_decidable_at": {
                str(f): sum(
                    r["gate"]["admissible"] and is_decidable(r["certificate"], f) for r in ok
                )
                for f in (0.01, 0.05, 0.10, 0.25, 1.0)
            },
            "undecidable_seeds": [r["seed"] for r in ok if not is_decidable(r["certificate"])],
            "n_rate_ok": sum(r["gate"]["rate_ok"] for r in recs),
            "n_exponent_ok": sum(r["gate"]["exponent_ok"] for r in recs),
            "errors": [r["seed"] for r in recs if "certificate_error" in r],
        },
        "admissible": stats(adm) if adm else {},
        "all_draws": stats(ok) if ok else {},
        "n_identified_admissible": [r["certificate"]["n_identified"] for r in adm],
    }
    (args.out / "admissible_population.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload["counts"], indent=1))
    for n, s in payload["admissible"].items():
        print(
            f"{n:40s} kappa>= min {s['kappa_min']:.4f}  q05 {s['kappa_q05']:.4f}  "
            f"median {s['kappa_median']:.4f}  rho {s['rho_min']:.3f}-{s['rho_max']:.3f}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
