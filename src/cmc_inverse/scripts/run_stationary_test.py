"""The paper's test, recomputed on the stationary cross-spectrum.

Why this exists
---------------
Every variance ratio in the paper was computed on the transient observable, the
Fourier transform of one noise-free trajectory, whose coherence is exactly one and
which cannot fit real EEG. ``evaluation.stationary_csd`` predicts the stationary
cross-spectrum of the linearised model instead, as spectral DCM does. This script
reruns the test on that observable at every plausible operating point, with the
same targets, the same CMC prior, the same criterion and the same two-sided bound,
so the two sets of results can be compared directly.

What changes, and the choices made (see ``STATIONARY_CSD_DESIGN_20261120.md``)
-----------------------------------------------------------------------------
* The parameter vector is the 152 CMC parameters plus 36 noise parameters (neural
  noise amplitude and exponent per source, common and specific channel noise, and
  a gain on the neural part). The noise parameters are nuisance parameters with
  SPM's priors (N(0, 1/128) on the log scale) and a broad prior on the gain. With
  the data alone, every one of them is free to compensate, like the other CMC
  parameters.
* Noise parameters sit at their prior means; the gain is set so that the neural
  part's mean auto-power is ``--neural-to-noise`` times that of the channel noise.
  This ratio is our choice and is swept, because the literature does not fix it.
* sigma = SD of the predicted observation / 40, the paper's nominal convention.
* Band 1-44 Hz in 1-Hz bins, as in the paper.
* The error budget is the spectral norm of the difference between forward-mode and
  reverse-mode Jacobians, rescaled by the prior, as in the paper.

Output: one JSON per seed with, for each target, the two-sided interval for the
data-only and full-prior variance ratios, the lower bound with every other
parameter fixed, and the prior tolerance gamma*.

    caffeinate -i python -m cmc_inverse.scripts.run_stationary_test \
      --neural-to-noise 10 --out results_estimability/stationary_test_r10_20261120
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR = 0.05
SELF_COLS = [13, 14, 15, 16, 17, 18]  # the six self-connections among each source's 19
GAMMA_GRID = np.logspace(-12.0, 12.0, 241)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--population",
        type=Path,
        default=Path("results_estimability/admissible_population_20261026"),
    )
    p.add_argument("--seeds", default="",
                   help="comma-separated seeds or ranges (211-240); default: the population's "
                        "admissible seeds")
    p.add_argument("--background-drive", type=float, default=0.5,
                   help="tonic drive to the granular population, ms^-1 (saturation experiment "
                        "2026-11-27; 0.5 is the paper's value). Plausibility at other drives "
                        "must be judged from the recorded rates and exponent, not the population")
    p.add_argument("--neural-to-noise", type=float, default=10.0)
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument(
        "--eps-relative",
        type=float,
        default=None,
        help="error budget as a fraction of ||J W||_F, skipping the reverse-mode "
        "Jacobian; set from the largest value measured in full at a subset "
        "of seeds, with a margin (the paper's practice)",
    )
    p.add_argument("--self-gain", type=float, default=1.6875,
                   help="self-connection strength (1.6875 = paper; 33.75 = canonical). Changes "
                        "the operating point only: the prior precision does not depend on it")
    p.add_argument("--selfconn-relative-sd", type=float, default=None,
                   help="prior SD of the six self-connections in log-physical units (the "
                        "paper's prior gives 0.0463 at self-gain 1.6875); default: the "
                        "paper's theta-space prior")
    p.add_argument("--sigma-from", type=Path, default=None,
                   help="take each seed's absolute sigma from this earlier run (paired "
                        "baseline) instead of SD(prediction)/--snr")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def gamma_lower(w_u: np.ndarray, s: np.ndarray, sigma: float, eps: float, gamma: float) -> float:
    """Valid lower bound on kappa(gamma): largest value over eta of the raised form."""
    from cmc_inverse.scripts.analyse_eta_bounds import ETA_GRID

    s2 = (1.0 + ETA_GRID)[:, None] * s[None, :] ** 2 + ((1.0 + 1.0 / ETA_GRID) * eps**2)[:, None]
    x = gamma * s2 / sigma**2
    e = w_u[None, :] ** 2
    a = gamma * np.sum(e / (1.0 + x), axis=1)
    b = np.sum(e * x / (1.0 + x), axis=1)
    return float(np.max(a / (a + b)))


def others_fixed_lower(w_u: np.ndarray, s: np.ndarray, sigma: float, eps: float) -> float:
    """gamma -> 0 limit: 1 / (1 + u' F u), with the Fisher matrix raised (lower bound)."""
    from cmc_inverse.scripts.analyse_eta_bounds import ETA_GRID

    s2 = (1.0 + ETA_GRID)[:, None] * s[None, :] ** 2 + ((1.0 + 1.0 / ETA_GRID) * eps**2)[:, None]
    info = np.sum(w_u[None, :] ** 2 * s2 / sigma**2, axis=1)
    return float(np.max(1.0 / (1.0 + info)))


def gamma_star(w_u: np.ndarray, s: np.ndarray, sigma: float, eps: float) -> float:
    if others_fixed_lower(w_u, s, sigma, eps) > KAPPA_STAR:
        return 0.0
    ok = [g for g in GAMMA_GRID if gamma_lower(w_u, s, sigma, eps, g) <= KAPPA_STAR]
    return float(max(ok)) if ok else float(GAMMA_GRID[0])


def run_seed(seed: int, args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.prior_tolerance import gamma_star_interval
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_stationary_csd_probe as probe
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds

    pargs = probe.parse_args(
        [
            "--certificate",
            "results_estimability/channel_certificate_20260804/channel_certificate.json",
            "--matched-leadfield",
            "results_estimability/matched_leadfield_20260804",
            "--jacobian-manifest",
            "results_estimability/matched_jacobian_20260804/matched_jacobian_manifest.json",
            "--background-drive",
            str(args.background_drive),
            "--out",
            str(args.out),
        ]
    )
    from cmc_inverse.scripts import run_admissible_population as pop

    pop.SELF_GAIN = float(args.self_gain)  # imported at call time inside _operating_point
    op = probe._operating_point(pargs, seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta_rc = np.asarray(op["theta_raw"], dtype=np.float64)
    theta = theta_rc.reshape(-1)
    try:
        x = m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    except RuntimeError as exc:
        return {"seed": seed, "status": f"no fixed point: {exc}"}
    if m.last_abscissa >= 0.0:
        return {"seed": seed, "status": "unstable fixed point", "abscissa": m.last_abscissa}

    # noise at SPM prior means; gain set by the neural-to-noise power ratio
    z = np.zeros(m.noise.size)
    diag = m.iu[0] == m.iu[1]
    auto = np.zeros(2 * len(m.freqs) * len(m.iu[0]), dtype=bool)
    auto[: len(m.freqs) * len(m.iu[0])] = np.tile(diag, len(m.freqs))  # real auto-spectra
    y0 = m.predict(theta, z)
    z2 = z.copy()
    z2[-1] = np.log(2.0)
    neural = m.predict(theta, z2) - y0
    noise = y0 - neural
    z[-1] = np.log(float(args.neural_to_noise) * noise[auto].mean() / neural[auto].mean())

    xt = torch.as_tensor(x)
    th0 = torch.as_tensor(theta, dtype=torch.float64)
    u0 = torch.zeros(m.r, dtype=torch.float64)
    a0_inv = torch.linalg.inv(torch.func.jacrev(m.f, argnums=0)(xt, u0, th0)).detach()
    p_theta = th0.numel()

    def fn(params: "torch.Tensor") -> "torch.Tensor":
        return m.vector(m._csd(xt, a0_inv, params[:p_theta], params[p_theta:]))

    params = torch.cat([th0, torch.as_tensor(z, dtype=torch.float64)])
    with torch.no_grad():
        regime_exponent = float(m.spectral_stats(
            m._csd(xt, a0_inv, th0, torch.as_tensor(z, dtype=torch.float64)).numpy()
        )["exponent_median"])
    y = fn(params).detach().numpy()
    j_fwd = torch.func.jacfwd(fn)(params).detach().numpy()

    sd_theta = 1.0 / np.sqrt(local_theta_prior_precision_diag(m.r))
    if args.selfconn_relative_sd is not None:
        # Saturation experiment amendment (2026-11-27): give the six self-connection
        # parameters a fixed prior SD in log-physical units, so changing the self-gain does
        # not also narrow their prior (the same theta-SD is 29% narrower at 33.75).
        from cmc_inverse.evaluation.log_contrasts import log_metric_jacobian_diag

        jac_log = np.abs(log_metric_jacobian_diag(theta_rc)).reshape(m.r, -1)
        sd_theta = sd_theta.reshape(m.r, -1).copy()
        sd_theta[:, SELF_COLS] = float(args.selfconn_relative_sd) / jac_log[:, SELF_COLS]
        sd_theta = sd_theta.reshape(-1)
    _, sd_noise = m.noise.prior()
    sd = np.concatenate([sd_theta, sd_noise])
    jw = j_fwd * sd[None, :]
    if args.eps_relative is None:
        j_rev = torch.func.jacrev(fn)(params).detach().numpy()
        eps = float(np.linalg.norm((j_fwd - j_rev) * sd[None, :], 2))
        eps_source = "measured: forward- vs reverse-mode"
    else:
        eps = float(args.eps_relative) * float(np.linalg.norm(jw, "fro"))
        eps_source = f"assumed: {args.eps_relative:g} x ||J W||_F"
    sigma = float(np.sqrt(np.mean((y - y.mean()) ** 2))) / float(args.snr)
    sigma_snr40 = sigma
    if args.sigma_from is not None:
        # sensitivity row (2026-11-27): keep the paired baseline point's absolute noise,
        # instead of renormalising to the nominal SNR at the new operating point
        base = json.loads((args.sigma_from / "seeds" / f"seed_{seed:05d}.json").read_text())
        if base.get("status") != "ok":
            return {"seed": seed, "status": f"no baseline sigma: {base.get('status')}"}
        sigma = float(base["sigma"])
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    kdir = 1.0 / (1.0 + (s / sigma) ** 2)
    resolution = sigma * np.sqrt(1.0 / KAPPA_STAR - 1.0)

    rows: dict[str, Any] = {}
    for name, func in EI_ESTIMANDS.items():
        grad = np.asarray(func.raw_gradient(theta_rc), dtype=np.float64).reshape(-1)
        c = np.concatenate([grad, np.zeros(m.noise.size)])
        cw = c * sd
        w = vt @ cw
        nu = float(cw @ cw)
        w_u = w / np.sqrt(nu)
        b = eta_bounds(w, s, sigma, eps, nu)
        rows[name] = {
            "data_only_lower": b["target_only_lower"],
            "data_only_upper": b["target_only_upper"],
            "full_prior_lower": b["full_prior_lower"],
            "full_prior_upper": b["full_prior_upper"],
            "others_fixed_lower": others_fixed_lower(w_u, s, sigma, eps),
            # legacy: grid value read off the LOWER bound on kappa (the optimistic end)
            "gamma_star": gamma_star(w_u, s, sigma, eps),
            # A2: bisection on both bounds; gamma_star_lower is the certified value
            **gamma_star_interval(w_u, s, sigma, eps, KAPPA_STAR),
            "rho": float(np.sqrt(np.sum(w_u[kdir <= KAPPA_STAR] ** 2))),
            "posterior_sd_full": float(np.sqrt(b["full_prior_upper"] * nu)),
            "prior_sd": float(np.sqrt(nu)),
        }

    def interval(cw: np.ndarray, s_: np.ndarray, vt_: np.ndarray, eps_: float) -> dict[str, float]:
        nu_ = float(cw @ cw)
        b_ = eta_bounds(vt_ @ cw, s_, sigma, eps_, nu_)
        return {
            "data_only_lower": b_["target_only_lower"],
            "data_only_upper": b_["target_only_upper"],
            "full_prior_lower": b_["full_prior_lower"],
            "full_prior_upper": b_["full_prior_upper"],
            "prior_sd": float(np.sqrt(nu_)),
            "posterior_sd_full": float(np.sqrt(b_["full_prior_upper"] * nu_)),
            **gamma_star_interval(vt_ @ cw / np.sqrt(nu_), s_, sigma, eps_, KAPPA_STAR),
        }

    # Positive controls at the same sigma: the best-measured direction and the last
    # direction that still counts as well measured, defined in prior-rescaled space.
    n_well = int(np.sum(kdir <= KAPPA_STAR))
    controls = {"leading_direction": interval(vt[0], s, vt, eps)}
    if n_well > 0:
        controls["last_well_measured_direction"] = interval(vt[n_well - 1], s, vt, eps)

    # SPM-width prior on the CMC parameters: log-scale variance 1/32 on every parameter.
    from cmc_inverse.evaluation.log_contrasts import log_metric_jacobian_diag

    sd_spm = np.concatenate(
        [
            np.sqrt(1.0 / 32.0)
            / np.abs(np.asarray(log_metric_jacobian_diag(theta_rc)).reshape(-1)),
            sd_noise,
        ]
    )
    jw_spm = j_fwd * sd_spm[None, :]
    eps_spm = eps / float(np.linalg.norm(jw, "fro")) * float(np.linalg.norm(jw_spm, "fro"))
    _, s_spm, vt_spm = np.linalg.svd(jw_spm, full_matrices=False)
    spm_rows = {}
    for name, func in EI_ESTIMANDS.items():
        grad = np.asarray(func.raw_gradient(theta_rc), dtype=np.float64).reshape(-1)
        spm_rows[name] = interval(
            np.concatenate([grad, np.zeros(m.noise.size)]) * sd_spm, s_spm, vt_spm, eps_spm
        )

    # Single-source targets, with the superficial pair's responsiveness at the fixed point
    # (relative sigmoid gain >= 0.1 for both superficial populations, as in the paper's
    # per-node analysis; judged here at x*, where the linearisation is made).
    from cmc_inverse.cmc.node_torch import _IDX_ES as E_S
    from cmc_inverse.cmc.node_torch import _IDX_IS as I_S
    from cmc_inverse.cmc.node_torch import _R_MAX, _RHO, sigmoid_cmc
    from cmc_inverse.scripts.run_per_node_saturation import node_gradients

    with torch.no_grad():
        rate = (sigmoid_cmc(xt.reshape(m.r, -1)[:, :6]) * 1000.0).numpy()
    gain_rel = (_RHO * (rate / 1000.0) * (1.0 - (rate / 1000.0) / _R_MAX)) / (_RHO * _R_MAX / 4.0)
    responsive = [bool(gain_rel[i, E_S] >= 0.1 and gain_rel[i, I_S] >= 0.1) for i in range(m.r)]
    per_source = {}
    for key, grad in node_gradients(theta_rc).items():
        node = int(key.split("@r")[1])
        cw = np.concatenate([np.asarray(grad).reshape(-1), np.zeros(m.noise.size)]) * sd
        per_source[key] = {**interval(cw, s, vt, eps), "responsive": responsive[node]}

    return {
        "seed": seed,
        "status": "ok",
        "neural_to_noise": float(args.neural_to_noise),
        "abscissa": m.last_abscissa,
        "sigma": sigma,
        "sigma_snr40": sigma_snr40,
        "sigma_from": None if args.sigma_from is None else str(args.sigma_from),
        "eps": eps,
        "eps_source": eps_source,
        "eps_relative": eps / float(np.linalg.norm(jw, "fro")),
        "eps_over_resolution": eps / resolution,
        "n_params": int(sd.size),
        "n_well_measured": int(np.sum(kdir <= KAPPA_STAR)),
        "rows": rows,
        "controls": controls,
        "spm_width_rows": spm_rows,
        "per_source": per_source,
        "n_responsive_sources": int(sum(responsive)),
        # operating regime, for the saturation experiment (2026-11-27)
        "background_drive": float(args.background_drive),
        "self_gain": float(args.self_gain),
        "selfconn_relative_sd": args.selfconn_relative_sd,
        "rate_hz": rate.tolist(),
        "gain_rel": gain_rel.tolist(),
        "rate_pyramidal_hz": float(rate[:, [0, 4]].mean()),
        "frac_interneuron_at_ceiling": float(np.mean(rate[:, [1, 3, 5]] >= 4.9)),
        "exponent_median": regime_exponent,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.out / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    if args.seeds:
        seeds = []
        for part in args.seeds.split(","):
            a, _, b = part.partition("-")
            seeds.extend(range(int(a), int(b) + 1) if b else [int(a)])
    else:
        seeds = sorted(
            int(f.stem.split("_")[1])
            for f in (args.population / "seeds").glob("seed_*.json")
            if json.loads(f.read_text())["gate"]["admissible"]
        )
    for seed in seeds:
        path = out / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        t0 = time.time()
        rec = run_seed(seed, args)
        rec["seconds"] = time.time() - t0
        path.write_text(json.dumps(rec, indent=1))
        if rec["status"] != "ok":
            print(f"seed {seed}: {rec['status']}", flush=True)
            continue
        g = rec["rows"]["log_gain_ratio"]
        print(
            f"seed {seed}: eps/res {rec['eps_over_resolution']:.1e}  well-measured "
            f"{rec['n_well_measured']}  gain: data-only >= {g['data_only_lower']:.6f}  "
            f"full prior [{g['full_prior_lower']:.3f}, {g['full_prior_upper']:.3f}]  "
            f"gamma* [{g['gamma_star_lower']:.4g}, {g['gamma_star_upper']:.4g}] "
            f"(grid {g['gamma_star']:.3g})  {rec['seconds']:.0f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
