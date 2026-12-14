"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SUPERIOR_TEMPORAL = (1, 5)  # region indices (matched lead-field source order)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--matched-leadfield", type=Path, required=True)
    p.add_argument("--jacobian-manifest", type=Path, required=True)
    p.add_argument(
        "--population", type=Path, default=Path("data/derived/admissible_population_20261026")
    )
    p.add_argument(
        "--seeds",
        default="",
        help="comma-separated seeds (default: all "
        "admissible, decidable draws of the population run)",
    )
    p.add_argument("--onset-ms", type=int, default=500)
    p.add_argument("--window-ms", type=int, default=400)
    p.add_argument("--downsample", type=int, default=4)
    # 0.03 ms^-1 keeps the response in the linear regime: at seed 11 the response
    # peak scales almost linearly up to 0.05 (0.168 at 0.01, 0.49 at 0.03, 0.794 at
    # 0.05), is sublinear by 0.2 (2.37) and saturates by 1.0 (3.78). Below about
    # 0.03 the stimulus-on minus stimulus-off difference loses precision to
    # cancellation in float32 (measured Jacobian error 0.072 at 0.01 against 0.018 at
    # 0.03), which loosens the Weyl bound without adding information.
    p.add_argument("--amplitude", type=float, default=0.03, help="peak input, ms^-1")
    p.add_argument("--tau-ms", type=float, default=10.0)
    p.add_argument("--snr-rest", type=float, default=40.0)
    p.add_argument("--snr-erp", type=float, default=40.0)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument(
        "--eta-form",
        action="store_true",
        help="use the RIGOROUS two-sided eta-form bounds instead of the "
        "s + eps construction. The eta form substitutes "
        "s^2 -> (1+eta) s^2 + (1+1/eta) eps^2 and optimises over "
        "eta > 0, which is a matrix inequality and therefore valid; "
        "s + eps keeps the computed singular vectors, which Weyl "
        "does not license, and is anti-conservative as a lower bound",
    )
    p.add_argument(
        "--eps-relative",
        type=float,
        default=None,
        help="override the per-draw Jacobian error with this relative "
        "value, e.g. 7.70e-15 for the measured double-precision "
        "budget. Without it the single-precision extrapolation is "
        "used, which is about nine orders of magnitude larger",
    )
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def stimulus(n_steps: int, n_regions: int, args: argparse.Namespace, dtype: Any) -> Any:
    import torch

    t = np.arange(n_steps, dtype=np.float64)
    s = t - float(args.onset_ms)
    u = np.where(s >= 0, args.amplitude * (s / args.tau_ms) * np.exp(1 - s / args.tau_ms), 0.0)
    stim = np.zeros((n_steps, n_regions))
    for r in SUPERIOR_TEMPORAL:
        stim[:, r] = u
    return torch.as_tensor(stim, dtype=dtype)


N_STEPS = 1000


def operating_point(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """The draw at one seed: config, sample with matched lead field, raw theta."""

    import torch

    from cmc_inverse.scripts import run_admissible_population as pop
    from cmc_inverse.scripts.run_b3_laplace_map_contrasts import resolve_b3_lead_fields
    from cmc_inverse.scripts.run_eic_stage0 import _theta_raw_from_sample
    from cmc_inverse.scripts.run_matched_jacobian import install_operating_point
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    install_operating_point(background_drive=0.5, self_gain=pop.SELF_GAIN)
    cfg = load_config("cmc_inverse/configs/small_synthetic.yaml")
    sim_cfg = replace(make_simulation_config(cfg), n_steps=N_STEPS, noise_std=0.0)
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    samples = simulate_batch(sim_cfg, 1, rng)
    n_regions = int(samples[0].sc.shape[0])
    geom = argparse.Namespace(
        lead_field_provider="matched-bem",
        lead_field_reference="none",
        lead_field_scale="none",
        bem_metadata_output=None,
        channel_certificate=args.certificate,
        matched_leadfield=args.matched_leadfield,
        jacobian_manifest=args.jacobian_manifest,
        background_drive=0.5,
        self_gain=pop.SELF_GAIN,
    )
    lead_fields, _ = resolve_b3_lead_fields(args=geom, samples=samples, n_regions=n_regions)
    sample = replace(samples[0], lead_field=lead_fields[0])
    return {
        "cfg": cfg,
        "sim_cfg": sim_cfg,
        "sample": sample,
        "n_regions": n_regions,
        "theta_raw": _theta_raw_from_sample(sample),
    }


def model_at(op: dict[str, Any], dt: Any) -> Any:
    """A fresh InverseModel for the draw, moved to precision ``dt``."""
    from cmc_inverse.inverse.model import InverseModel

    model = InverseModel.from_config(
        op["cfg"], lead_field=op["sample"].lead_field, n_sim_steps=N_STEPS, dt=op["sim_cfg"].dt
    )
    model.eval()
    model.simulator.to(dt)
    model.forward_model.to(dt)
    return model


def erp_function(args: argparse.Namespace, model: Any, sample: Any, stim: Any) -> Any:
    """theta_raw -> stimulus-on minus stimulus-off EEG over the window, flattened."""
    from cmc_inverse.evaluation.fisher_information import theta_observable_at_raw

    fs = 1000.0 / float(model.simulator.dt)
    lo = int(args.onset_ms)
    hi = lo + int(args.window_ms)
    ds = int(args.downsample)

    def erp(theta: Any) -> Any:
        model.simulator.stimulus = stim
        on = theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=theta,
            observable="time",
            n_steps=N_STEPS,
            band=None,
            fs=fs,
        )
        model.simulator.stimulus = None
        off = theta_observable_at_raw(
            model=model,
            sample=sample,
            theta_raw=theta,
            observable="time",
            n_steps=N_STEPS,
            band=None,
            fs=fs,
        )
        c = off.numel() // (N_STEPS + 1)
        diff = (on - off).reshape(N_STEPS + 1, c)[lo:hi:ds]
        return diff.reshape(-1)

    return erp


def observables_and_jacobians(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Rest and evoked observables, and their Jacobians in float32 and float64."""

    import torch

    from cmc_inverse.evaluation.fisher_information import (
        compute_theta_fim_at_raw,
        theta_observable_at_raw,
    )

    n_steps = N_STEPS
    op = operating_point(args, seed)
    sample, n_regions, theta_raw = op["sample"], op["n_regions"], op["theta_raw"]

    out: dict[str, Any] = {"theta_raw": theta_raw, "n_regions": n_regions}
    for name, dt in (("32", torch.float32), ("64", torch.float64)):
        model = model_at(op, dt)
        fs = 1000.0 / float(model.simulator.dt)
        th = torch.as_tensor(theta_raw.reshape(-1), dtype=dt)
        stim = stimulus(n_steps, n_regions, args, dt)

        # resting cross-spectrum (as in the paper)
        _, j_rest = compute_theta_fim_at_raw(
            model=model,
            sample=sample,
            theta_raw=th,
            observable="csd",
            n_steps=n_steps,
            band=(1.0, 45.0),
            fs=fs,
            jacobian_mode="forward",
            dtype=dt,
            return_jacobian=True,
        )

        erp = erp_function(args, model, sample, stim)
        j_erp = torch.func.jacfwd(erp)(th)  # type: ignore[attr-defined]
        with torch.no_grad():
            if name == "64":
                y_erp = erp(th).double().numpy()
                y_rest = (
                    theta_observable_at_raw(
                        model=model,
                        sample=sample,
                        theta_raw=th,
                        observable="csd",
                        n_steps=n_steps,
                        band=(1.0, 45.0),
                        fs=fs,
                    )
                    .double()
                    .numpy()
                )
                out["sd_rest"] = float(np.std(y_rest))
                out["sd_erp"] = float(np.std(y_erp))
                out["erp_peak"] = float(np.max(np.abs(y_erp)))
        model.simulator.stimulus = None
        out[f"rest{name}"] = j_rest.detach().cpu().numpy().astype(np.float64)
        out[f"erp{name}"] = j_erp.detach().cpu().numpy().astype(np.float64)
    return out


def certify(
    blocks: list[tuple[np.ndarray, np.ndarray, float]],
    theta: np.ndarray,
    n_regions: int,
    kappa_star: float,
    **extended: Any,
) -> dict[str, Any]:
    """Weyl lower bound on kappa for stacked, noise-weighted Jacobian blocks.

    ``extended`` passes through to ``certificate_from_jacobians`` (``root``,
    ``gradients``, ``with_upper``) for parameter vectors longer than theta.
    """
    from cmc_inverse.scripts import run_admissible_population as pop

    j32 = np.vstack([a / s for a, _, s in blocks])
    j64 = np.vstack([b / s for _, b, s in blocks])
    jd = {
        "j32": j32,
        "j64": j64,
        "theta_raw": theta,
        "n_regions": n_regions,
        "signal_std": 40.0,  # with rows already divided by sigma, this makes sigma = 1
        "effective_self_gain": float("nan"),
        "clamped": False,
    }
    return pop.certificate_from_jacobians(jd, kappa_star, snr=40.0, **extended)


def summarise(args: argparse.Namespace) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((args.out / "seeds").glob("seed_*.json"))]
    if not recs:
        return
    names = list(recs[0]["rest"]["rows"])
    out: dict[str, Any] = {}
    for obs in ("rest", "erp", "joint"):
        keep = [r for r in recs if r[obs]["eps_over_resolution_scale"] < 0.10]
        rows = {}
        for n in names:
            k = np.array([r[obs]["rows"][n]["kappa_lower"] for r in keep])
            # with --eta-form the rows also carry the full-prior bounds, which is
            # what the declared criterion needs; without it they are absent and the
            # summary stays as it was
            fp = np.array([r[obs]["rows"][n].get("kappa_full_prior_bound", np.nan) for r in keep])
            up = np.array([r[obs]["rows"][n].get("kappa_full_prior_upper", np.nan) for r in keep])
            ks = args.kappa_star
            extra: dict[str, Any] = {}
            if k.size and not np.isnan(fp).any():
                extra = {
                    "kappa_full_prior_bound_median": float(np.median(fp)),
                    "kappa_full_prior_bound_min": float(fp.min()),
                    "kappa_full_prior_upper_median": float(np.median(up)),
                    "n_lower_and_full_prior_le_kstar": int(np.sum((k <= ks) & (fp <= ks))),
                    "n_full_prior_upper_le_kstar": int(np.sum(up <= ks)),
                    "seeds_lower_and_full_prior_le_kstar": sorted(
                        int(r["seed"])
                        for r, a, b in zip(keep, k, fp, strict=True)
                        if a <= ks and b <= ks
                    ),
                }
            rows[n] = (
                {
                    "n": int(k.size),
                    "kappa_min": float(k.min()),
                    "kappa_q05": float(np.quantile(k, 0.05)),
                    "kappa_median": float(np.median(k)),
                    "n_identified_lower_bound_le_kstar": int(np.sum(k <= ks)),
                    **extra,
                }
                if k.size
                else {}
            )
        out[obs] = {
            "n_decidable": len(keep),
            "estimands": rows,
            "n_identified_directions_median": float(
                np.median([r[obs]["n_identified"] for r in keep])
            )
            if keep
            else None,
        }
    payload = {
        "meta": {
            "script": "run_evoked_design.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_draws": len(recs),
            "stimulus": {
                "regions": list(SUPERIOR_TEMPORAL),
                "population": "E_g",
                "amplitude_ms-1": args.amplitude,
                "tau_ms": args.tau_ms,
                "onset_ms": args.onset_ms,
            },
            "erp_window_ms": args.window_ms,
            "downsample": args.downsample,
            "snr_rest": args.snr_rest,
            "snr_erp": args.snr_erp,
            "kappa_star": args.kappa_star,
            "bound_form": "eta" if args.eta_form else "raise",
            "eps_relative": args.eps_relative,
            "note": (
                "a lower bound at or below kappa* means identification is not "
                "excluded; it is not a proof of identification. "
                "n_lower_and_full_prior_le_kstar is the rule declared before "
                "the two-condition run and is the one to quote; "
                "n_full_prior_upper_le_kstar certifies under the full prior"
            ),
        },
        "by_observation": out,
    }
    (args.out / "evoked_design.json").write_text(json.dumps(payload, indent=1))
    print(f"\nsummary over {len(recs)} draw(s):")
    for obs, v in out.items():
        print(f"  {obs:5s} decidable {v['n_decidable']}")
        for n, s in v["estimands"].items():
            if s and not n.startswith("log_tau"):
                dec = s.get("n_lower_and_full_prior_le_kstar")
                print(
                    f"     {n:38s} median {s['kappa_median']:.4f}  "
                    f"q05 {s['kappa_q05']:.4f}  min {s['kappa_min']:.4f}  "
                    f"n<=k* {s['n_identified_lower_bound_le_kstar']}"
                    + (f"  declared {dec}" if dec is not None else "")
                )
