"""A10: the paper's test at operating points fitted to real HBN resting EEG.

Why this exists
---------------
Every result in the paper is computed at operating points drawn from the simulator's
prior, at a nominal SNR of 40. This script runs the same test at the points that
``fit_hbn_stationary.py`` fitted to real recordings, with each recording's own measured
noise. Plan and the decision rules (set before any result):
``paper/PLAN_REAL_DATA_A10_20261126.md``.

At each fit
-----------
1. Rebuild the stationary model exactly as the fitter did: anchor seed 11 (connectome and
   between-source gains), 1-Hz bins 1-39 Hz, box floor 0.1. Re-solve the fixed point from
   the saved ``x_star`` and check it is stable.
2. Forward- and reverse-mode Jacobians at the fitted (theta, noise) point, in prior-SD
   units (the same 188-parameter prior as the population test; checked against the
   fitter's prior at run time).
3. Three noise models, each applied as a row weighting 1/sigma_i, so every interval is
   computed with sigma = 1 on the weighted matrix:
     diag      each number's standard error over the eyes-closed windows (primary);
               entries with no data (imaginary auto-spectra) are dropped;
     scalar    the RMS of those standard errors (the paper's one-sigma convention);
     snr40     SD of the fitted prediction / 40 (the population's nominal convention).
4. For each noise model, the A3 error budget on the WEIGHTED matrix: AD (forward vs
   reverse), fixed-point (one Newton polish), and SVD backward error. Intervals use ten
   times the measured total, as in the paper.
5. For every target: the two-sided intervals for the data-only and full-prior variance
   ratios, the verdicts at kappa* = 0.05, the gamma* bracket (lower end is certified), and
   eps_crit for each verdict. Positive controls: the leading direction and the last
   well-measured direction. Secondary: the same intervals under SPM-width CMC priors.

Cost: about 30 to 90 s per fit (two 188-column Jacobians and three SVDs of a
10,608 x 188 matrix). Resumable: finished files are skipped.

    caffeinate -i python -m cmc_inverse.scripts.run_hbn_test \\
      --fits outputs/hbn_a10_fits_20261126 \\
      --out outputs/hbn_a10_test_20261126

``--best-only`` tests only each subject's lowest-objective converged fit (the primary
outcome); the default tests every converged fit (decision rule 4 needs them all).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR = 0.05
DECREMENT_TOL = 1e-6
BUDGET_FACTOR = 10.0
NOISE_MODELS = ("diag", "scalar", "snr40", "freqblock", "diag_inflated")
# Secondary noise model (d), added 2026-11-26 before any A10 result (plan §3/§4): the
# frequency-block shrinkage covariance that passed subject-split validation on PREP data
# (outputs/covariance_validation_prep{,_noEV}_20261126), re-estimated per
# subject from its own windows in the test's layout. Same estimator as
# evaluation.noise_covariance.estimate_frequency_blocked_noise: B = (1-a) S + a diag(S),
# a = 0.1 (best held-out score in both validation runs), jitter 1e-10 x mean diagonal.
FREQBLOCK_SHRINKAGE = 0.1
# (e) diag_inflated, added 2026-11-26 before any A10 result: diag noise scaled by
# sqrt(chi^2/n) of the fit itself. The model misses the cleaned recordings by chi^2/n of
# 8.5-13 (pilot), and the Fisher information assumes the noise model is right, so this row
# makes "not identified" verdicts conservative and asks whether any positive survives.
FREQBLOCK_JITTER = 1e-10
# the six ratios of the paper's primary outcome (decision rule 2)
RATIOS = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--fits", type=Path, required=True, help="the fitter's --out directory (contains fits/)"
    )
    p.add_argument("--data-root", type=Path, default=Path("data/hbn/R11_mini_L100_bdf"))
    p.add_argument(
        "--certificate",
        type=Path,
        default=Path("data/derived/channel_certificate_20260804/channel_certificate.json"),
    )
    p.add_argument(
        "--matched-leadfield", type=Path, default=Path("data/derived/matched_leadfield_20260804")
    )
    p.add_argument(
        "--jacobian-manifest",
        type=Path,
        default=Path("data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json"),
    )
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--transition-sec", type=float, default=2.0)
    p.add_argument("--best-only", action="store_true")
    p.add_argument(
        "--include-unconverged",
        action="store_true",
        help="also test fits whose Newton decrement is >= 1e-6 (flagged)",
    )
    p.add_argument("--shard", default="", help="i/n over the fits to test")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def select_fits(fit_dir: Path, best_only: bool, include_unconverged: bool) -> list[Path]:
    """Converged fits (Newton decrement < 1e-6), optionally only each subject's best."""
    by_subj: dict[str, list[tuple[float, Path]]] = {}
    for f in sorted(fit_dir.glob("sub-*_start*.json")):
        rec = json.loads(f.read_text())
        if "params" not in rec:
            continue  # bad start: nothing was fitted
        # A10 amendment 2026-11-26: a fit stopped by the stall rule or by the iteration
        # cap is an end point (records carry "end_point"); older records fall back on
        # the original Newton-decrement rule.
        ok = rec.get("end_point", rec.get("converged_by_decrement", False))
        if not ok and not include_unconverged:
            continue
        by_subj.setdefault(rec["subject"], []).append((float(rec["objective"]), f))
    out: list[Path] = []
    for subj in sorted(by_subj):
        items = sorted(by_subj[subj])
        out.extend([items[0][1]] if best_only else [p for _, p in items])
    return out


def target_block(
    a: np.ndarray, eps_terms: dict[str, float], cw_list: dict[str, np.ndarray], n_ctrl: bool = True
) -> dict[str, Any]:
    """Intervals, verdicts, gamma* and eps_crit for each target on the weighted matrix a."""
    from cmc_inverse.evaluation.prior_tolerance import gamma_star_interval
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds
    from cmc_inverse.scripts.run_error_budget_audit import eps_crit, svd_backward_error, verdict

    eps_svd, s, vt, svd_parts = svd_backward_error(a)
    total = eps_terms["eps_ad"] + eps_terms["eps_fp"] + eps_svd
    eps = BUDGET_FACTOR * total
    kdir = 1.0 / (1.0 + s**2)
    n_well = int(np.sum(kdir <= KAPPA_STAR))

    def one(cw: np.ndarray) -> dict[str, Any]:
        nu = float(cw @ cw)
        w = vt @ cw
        b = eta_bounds(w, s, 1.0, eps, nu)
        row: dict[str, Any] = {
            "data_only_lower": b["target_only_lower"],
            "data_only_upper": b["target_only_upper"],
            "full_prior_lower": b["full_prior_lower"],
            "full_prior_upper": b["full_prior_upper"],
            "verdict_data_only": verdict(b, "target_only"),
            "verdict_full_prior": verdict(b, "full_prior"),
            "eps_crit_data_only": eps_crit(w, s, 1.0, nu, "target_only", eps),
            "eps_crit_full_prior": eps_crit(w, s, 1.0, nu, "full_prior", eps),
            "prior_sd": float(np.sqrt(nu)),
            "posterior_sd_full_upper": float(np.sqrt(b["full_prior_upper"] * nu)),
            **gamma_star_interval(w / np.sqrt(nu), s, 1.0, eps, KAPPA_STAR),
        }
        return row

    rows = {name: one(cw) for name, cw in cw_list.items()}
    out: dict[str, Any] = {
        **eps_terms,
        "eps_svd": eps_svd,
        "svd_resid_orthU_orthV": svd_parts.tolist(),
        "eps_total": total,
        "eps_used": eps,
        "s_max": float(s[0]),
        "eps_total_rel_smax": total / float(s[0]),
        "n_params": int(a.shape[1]),
        "n_rows": int(a.shape[0]),
        "n_well_measured": n_well,
        "rows": rows,
    }
    if n_ctrl:
        ctrl = {"leading_direction": one(vt[0])}
        if n_well > 0:
            ctrl["last_well_measured_direction"] = one(vt[n_well - 1])
        out["controls"] = ctrl
    return out


def freqblock_whitener(data: dict[str, Any], n_freq: int) -> tuple[Any, dict[str, Any]]:
    """W(M): rows of M whitened by the shrunk covariance of the MEAN, block by frequency.

    Layout (model and data): real block then imaginary block, each frequency-major over
    the upper-triangle pairs. Block f = its pairs' real and imaginary parts; the
    imaginary auto-spectra (no data) are dropped. Returns W and a summary."""
    from scipy.linalg import solve_triangular

    feats = np.asarray(data["feats"], dtype=np.float64)  # [K, n], scaled
    live = np.asarray(data["live"], dtype=bool)
    k, n = feats.shape
    n_pairs = n // (2 * n_freq)
    centred = feats - feats.mean(axis=0, keepdims=True)
    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    conds = []
    for f in range(n_freq):
        idx = np.concatenate(
            [f * n_pairs + np.arange(n_pairs), (n_freq + f) * n_pairs + np.arange(n_pairs)]
        )
        idx = idx[live[idx]]
        z = centred[:, idx]
        cov = (z.T @ z) / (k - 1) / k  # covariance of the mean
        cov = 0.5 * (cov + cov.T)
        cov = (1.0 - FREQBLOCK_SHRINKAGE) * cov + FREQBLOCK_SHRINKAGE * np.diag(np.diag(cov))
        cov[np.diag_indices_from(cov)] += FREQBLOCK_JITTER * float(np.mean(np.diag(cov)))
        conds.append(float(np.linalg.cond(cov)))
        blocks.append((idx, np.linalg.cholesky(cov)))
    rows = np.concatenate([b[0] for b in blocks])

    def whiten(m: np.ndarray) -> np.ndarray:
        m2 = m if m.ndim == 2 else m[:, None]
        out = np.concatenate([solve_triangular(c, m2[idx], lower=True) for idx, c in blocks])
        return out if m.ndim == 2 else out[:, 0]

    info = {
        "shrinkage": FREQBLOCK_SHRINKAGE,
        "n_windows": int(k),
        "n_rows": int(rows.size),
        "block_size": int(blocks[0][0].size),
        "cond_median": float(np.median(conds)),
        "cond_max": float(np.max(conds)),
    }
    return whiten, info


def test_fit(fit_path: Path, ctx: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS, log_metric_jacobian_diag
    from cmc_inverse.scripts.fit_hbn_stationary import (
        load_subject,
        noise_vector,
        set_subject_sensors,
    )
    from cmc_inverse.scripts.run_error_budget_audit import jacobians, polish

    fit = json.loads(fit_path.read_text())
    m = ctx["model"]
    p = np.asarray(fit["params"], dtype=np.float64)
    theta, z = p[:152], p[152:]
    theta_rc = theta.reshape(ctx["theta_shape"])
    try:
        x_hat = m.fixed_point(theta, np.asarray(fit["x_star"], dtype=np.float64))
    except RuntimeError as exc:
        return {"status": f"no fixed point at the fitted point: {exc}"}
    if m.last_abscissa >= 0.0:
        return {"status": "unstable fixed point at the fitted point", "abscissa": m.last_abscissa}
    shift = float(np.linalg.norm(x_hat - np.asarray(fit["x_star"])) / np.linalg.norm(x_hat))

    subj = fit["subject"]
    # The sensor operator is the one the FIT used (read from the fit record), so the
    # test cannot pair a PREP-cleaned fit with the certificate's operator or vice versa.
    prep_dir = Path(fit["prep"]["prep_dir"]) if fit.get("reference") == "prep" else None
    key = (subj, str(prep_dir))
    if ctx.get("data_key") != key:
        path = next(ctx["data_root"].glob(f"{subj}/eeg/*task-RestingState_eeg.bdf"))
        ctx["data"] = load_subject(path, ctx["space"], float(args.transition_sec), prep_dir)
        ctx["sensor_change_rel"] = set_subject_sensors(
            m, ctx["data"]["operator"], ctx["lead_pool"], ctx["space"].reference_operator()
        )
        ctx["data_key"] = key
    data = ctx["data"]
    if fit.get("sensor_change_rel") is not None and not np.isclose(
        fit["sensor_change_rel"], ctx["sensor_change_rel"], rtol=1e-12, atol=1e-15
    ):
        return {"status": "the test's sensor operator differs from the fit's"}

    y, jf, jr = jacobians(m, x_hat, theta, z, reverse=True)
    assert jr is not None
    x_pol, fp_res = polish(m, x_hat, theta, 3)
    _, jf_pol, _ = jacobians(m, x_pol, theta, z, reverse=False)
    sd = ctx["sd"]
    jw, d_ad, d_fp = jf * sd[None, :], (jf - jr) * sd[None, :], (jf_pol - jf) * sd[None, :]
    resid_fit = float(np.max(np.abs(y - np.asarray(fit_pred(m, theta, z)))))

    sig_diag = noise_vector(data, "diag")
    sigmas: dict[str, Any] = {
        "diag": sig_diag,
        "scalar": float(data["sigma"]),
        "snr40": float(np.sqrt(np.mean((y - y.mean()) ** 2))) / 40.0,
        "diag_inflated": sig_diag * np.sqrt(max(float(fit["chi2_per_live_diag"]), 1.0)),
    }
    targets: dict[str, np.ndarray] = {}
    grads: dict[str, np.ndarray] = {}
    for name, func in EI_ESTIMANDS.items():
        grad = np.asarray(func.raw_gradient(theta_rc), dtype=np.float64).reshape(-1)
        grads[name] = np.concatenate([grad, np.zeros(z.size)])
        targets[name] = grads[name] * sd

    blocks: dict[str, Any] = {}
    for kind in NOISE_MODELS:
        if kind == "freqblock":
            whiten, fb_info = freqblock_whitener(data, int(m.freqs.size))
            terms = {
                "eps_ad": float(np.linalg.norm(whiten(d_ad), 2)),
                "eps_fp": float(np.linalg.norm(whiten(d_fp), 2)),
            }
            blocks[kind] = target_block(whiten(jw), terms, targets)
            blocks[kind]["sigma_summary"] = fb_info
            continue
        s_k = sigmas[kind]
        if np.ndim(s_k):
            keep = np.isfinite(s_k)
            wgt = 1.0 / s_k[keep]
            a = jw[keep] * wgt[:, None]
            terms = {
                "eps_ad": float(np.linalg.norm(d_ad[keep] * wgt[:, None], 2)),
                "eps_fp": float(np.linalg.norm(d_fp[keep] * wgt[:, None], 2)),
            }
        else:
            a = jw / s_k
            terms = {
                "eps_ad": float(np.linalg.norm(d_ad, 2)) / s_k,
                "eps_fp": float(np.linalg.norm(d_fp, 2)) / s_k,
            }
        blocks[kind] = target_block(a, terms, targets)
        blocks[kind]["sigma_summary"] = (
            {
                "median": float(np.median(s_k[np.isfinite(s_k)])),
                "min": float(np.min(s_k[np.isfinite(s_k)])),
                "max": float(np.max(s_k[np.isfinite(s_k)])),
            }
            if np.ndim(s_k)
            else float(s_k)
        )

    # Secondary: SPM-width CMC priors (log-scale variance 1/32), noise priors unchanged.
    sd_spm = np.concatenate(
        [
            np.sqrt(1.0 / 32.0)
            / np.abs(np.asarray(log_metric_jacobian_diag(theta_rc)).reshape(-1)),
            sd[152:],
        ]
    )
    keep = np.isfinite(sig_diag)
    wgt = 1.0 / sig_diag[keep]
    a_spm = (jf * sd_spm[None, :])[keep] * wgt[:, None]
    terms_spm = {
        "eps_ad": float(np.linalg.norm(((jf - jr) * sd_spm[None, :])[keep] * wgt[:, None], 2)),
        "eps_fp": float(np.linalg.norm(((jf_pol - jf) * sd_spm[None, :])[keep] * wgt[:, None], 2)),
    }
    spm = target_block(a_spm, terms_spm, {k: g * sd_spm for k, g in grads.items()}, n_ctrl=False)

    keys = (
        "status",
        "n_iter",
        "objective",
        "newton_decrement_sq",
        "converged_by_decrement",
        "noise",
        "r2_vs_mean",
        "r2_auto",
        "r2_cross",
        "chi2_per_live",
        "chi2_per_live_diag",
        "abscissa",
        "rate_superficial_pyramidal_hz",
        "rate_deep_pyramidal_hz",
        "rate_pyramidal_hz",
        "aperiodic_exponent",
        "coherence_median",
        "n_windows",
        "snr_rms",
        "draws",
        "reference",
        "prep",
        "sensor_change_rel",
        "converged_by_stall",
        "end_point",
        "stall_rule",
    )
    return {
        "status": "ok",
        "subject": subj,
        "start": fit["start"],
        "fit_file": fit_path.name,
        "fit": {k: fit.get(k) for k in keys},
        "abscissa_retest": m.last_abscissa,
        "x_star_shift_rel": shift,
        "prediction_check_max_abs": resid_fit,  # jacobians() path vs predict(); ~0
        "fixed_point_residuals": fp_res,
        "noise_models": blocks,
        "spm_width_diag": spm,
        "kappa_star": KAPPA_STAR,
        "budget_factor": BUDGET_FACTOR,
        "band_hz": [float(m.freqs[0]), float(m.freqs[-1])],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def fit_pred(m: Any, theta: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Prediction through the model's own path (checks jacobians() reproduces it)."""
    out: np.ndarray = m.predict(theta, z)
    return out


def build_context(args: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.evaluation.laplace_map import PriorRegime, build_local_theta_prior
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_stationary_csd_probe as probe
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate
    from cmc_inverse.scripts.fit_hbn_stationary import BAND
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    pargs = probe.parse_args(
        [
            "--certificate",
            str(args.certificate),
            "--matched-leadfield",
            str(args.matched_leadfield),
            "--jacobian-manifest",
            str(args.jacobian_manifest),
            "--out",
            str(args.out),
        ]
    )
    fits = sorted((args.fits / "fits").glob("sub-*_start*.json"))
    anchors = {json.loads(f.read_text()).get("anchor_seed", 11) for f in fits}
    if len(anchors) != 1:
        raise SystemExit(f"fits use more than one anchor seed: {sorted(anchors)}")
    op = probe._operating_point(pargs, int(anchors.pop()))
    m = StationaryCSD(op, np.arange(BAND[0], BAND[1]))
    sd_theta = 1.0 / np.sqrt(local_theta_prior_precision_diag(m.r))
    prior = build_local_theta_prior(
        n_regions=int(op["n_regions"]), regime=PriorRegime.MATCHED_SIMULATOR, tight_scale=1.0
    )
    if not np.allclose(sd_theta, np.asarray(prior.std, dtype=np.float64), rtol=1e-12):
        raise SystemExit("the test's prior SDs differ from the fitter's; stop and reconcile")
    _, sd_noise = m.noise.prior()
    return {
        "model": m,
        "sd": np.concatenate([sd_theta, sd_noise]),
        "theta_shape": np.asarray(op["theta_raw"]).shape,
        "space": channel_space_from_certificate(args.certificate),
        "data_root": args.data_root,
        "lead_pool": np.load(args.matched_leadfield / "lead_field_pool.npy").astype(np.float64),
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    fit_dir = args.fits / "fits"
    if not fit_dir.is_dir():
        raise SystemExit(
            f"no fits at {fit_dir.resolve()}; run from the cmc_inverse project "
            "directory (the one containing outputs/)"
        )
    if not args.data_root.is_dir():
        raise SystemExit(f"data root not found: {args.data_root.resolve()}")
    out = args.out / "tests"
    out.mkdir(parents=True, exist_ok=True)
    todo = select_fits(fit_dir, args.best_only, args.include_unconverged)
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        todo = todo[i::n]
    tag = ("_" + args.shard.replace("/", "of")) if args.shard else ""
    (args.out / f"manifest{tag}.json").write_text(
        json.dumps(
            {
                "script": "run_hbn_test.py",
                "args": {k: str(v) for k, v in vars(args).items()},
                "kappa_star": KAPPA_STAR,
                "budget_factor": BUDGET_FACTOR,
                "decrement_tol": DECREMENT_TOL,
                "noise_models": NOISE_MODELS,
                "fits_selected": [p.name for p in todo],
            },
            indent=1,
        )
    )
    print(f"{len(todo)} fits to test", flush=True)
    ctx = build_context(args)
    for f in todo:
        path = out / f.name
        if path.exists():
            print(f"{f.stem}: exists, skipped ({path})", flush=True)
            continue
        t0 = time.time()
        rec = test_fit(f, ctx, args)
        rec["seconds"] = time.time() - t0
        path.write_text(json.dumps(rec, indent=1))
        if rec["status"] != "ok":
            print(f"{f.stem}: {rec['status']}", flush=True)
            continue
        d = rec["noise_models"]["diag"]
        lo = min(d["rows"][k]["data_only_lower"] for k in RATIOS)
        n_id = sum(d["rows"][k]["verdict_full_prior"] == "identified" for k in RATIOS)
        print(
            f"{f.stem}: diag min data-only lower {lo:.6f}  full-prior identified {n_id}  "
            f"eps/s_max {d['eps_total_rel_smax']:.1e}  {rec['seconds']:.0f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
