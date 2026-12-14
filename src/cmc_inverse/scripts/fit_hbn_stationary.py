"""Fit the stationary (spectral-DCM-style) cross-spectrum to HBN eyes-closed resting EEG.

Why this exists
---------------
``run_hbn_fits.py`` fitted the paper's original observable, the Fourier transform of
one noise-free trajectory, and failed: its coherence is exactly one, so the cross-
spectra R^2 was negative at every start on two subjects. This script fits the
stationary cross-spectrum of the linearised model instead
(``evaluation.stationary_csd``; design and sources in
``STATIONARY_CSD_DESIGN_20261120.md``).

Per subject
-----------
1. Eyes-closed 1-s windows (``run_hbn_fits.subject_cross_spectrum``), 1-Hz bins 1-39 Hz,
   averaged cross-spectrum and its standard error in the model's layout.
2. Data and sigma are divided by the mean auto-spectral power, so the noise
   amplitudes, whose SPM priors are N(0, 1/128) on a log scale, are on a sensible
   scale. A free log-gain on the neural part absorbs the remaining units.
3. Levenberg-Marquardt MAP over 152 CMC parameters (simulator prior, box edge 0.1)
   and 36 noise parameters (SPM priors; broad prior on the gain). A step is
   rejected if the fixed point is lost or becomes unstable, because the
   linearisation holds only near a stable fixed point.
4. Fit quality is reported for the whole cross-spectrum, the auto-spectra and the
   cross-spectra separately, beside the old observable's numbers for comparison.

Checkpointed: one JSON per (subject, start); finished files are skipped, so a killed
run restarts where it stopped.

A10 options (2026-11-26; plan in ``paper/PLAN_REAL_DATA_A10_20261126.md``):
* ``--noise diag`` weights each number by its own standard error over the windows
  (inf, i.e. no weight, where an entry carries no data). ``scalar`` is the old RMS sigma.
* ``--feasible-starts`` redraws each prior-draw start (up to 200 times) until it has a
  stable fixed point. Start 0 is always the anchor point.
* ``--step-tol`` stops when no parameter moves more than this many prior SDs.
* ``--shard i/n`` runs every n-th (subject, start) job, for parallel terminals.
Each record also carries the Newton decrement g'H^-1 g at the end point (a fit counts
as converged only when it is below 1e-6, whatever ``status`` says), the fixed point
``x_star``, chi^2 per live number under both noise models, the abscissa, the mean
pyramidal firing rate and the aperiodic exponent of the fitted spectrum.

    caffeinate -i python -m cmc_inverse.scripts.fit_hbn_stationary \
      --noise diag --feasible-starts --step-tol 1e-4 --n-starts 5 --max-iter 200 \
      --out outputs/hbn_a10_fits_20261126
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BAND = (1.0, 40.0)
DEGENERATE_SE_REL = 1e-8  # SE below this fraction of the median live SE is round-off


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
    p.add_argument("--data-root", type=Path, default=Path("data/hbn/R11_mini_L100_bdf"))
    p.add_argument("--subjects", default="")
    p.add_argument(
        "--anchor-seed",
        type=int,
        default=11,
        help="draw that sets the connectome and between-source gains",
    )
    p.add_argument("--n-starts", type=int, default=3)
    p.add_argument("--max-iter", type=int, default=80)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--transition-sec", type=float, default=2.0)
    p.add_argument(
        "--noise",
        choices=("scalar", "diag"),
        default="scalar",
        help="scalar: one sigma, the RMS of the per-number standard errors (the "
        "original fits); diag: each number's own standard error (A10 primary)",
    )
    p.add_argument(
        "--step-tol",
        type=float,
        default=None,
        help="stop when no parameter moves by more than this many prior SDs; "
        "default: the objective test (relative 1e-7)",
    )
    p.add_argument(
        "--feasible-starts",
        action="store_true",
        help="redraw each random start until it has a stable fixed point (A5 rule)",
    )
    p.add_argument(
        "--reference",
        choices=("prep", "certificate"),
        default="prep",
        help="prep: each recording's PREP operator (bad channels interpolated, "
        "then average reference; A10 amendment 2026-11-26); certificate: "
        "the old full-pool average reference, for comparison only",
    )
    p.add_argument("--prep-dir", type=Path, default=Path("outputs/hbn_prep_20261126"))
    p.add_argument(
        "--stall-nats",
        type=float,
        default=None,
        help="A10 amendment 2026-11-26: stop once the log posterior rose by less "
        "than this over the last --stall-window iterations (use 3)",
    )
    p.add_argument("--stall-window", type=int, default=300)
    p.add_argument(
        "--snapshot-iters",
        default="",
        help="comma-separated iterations at which to save the point as well, under "
        "<out>/snapshots/itNNNN/fits/ (stop-point sensitivity; use 300,1000)",
    )
    p.add_argument("--shard", default="", help="i/n over the (subject, start) jobs")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def _r2(y: np.ndarray, g: np.ndarray, mask: np.ndarray) -> float:
    r = y[mask] - g[mask]
    return float(1.0 - np.sum(r**2) / np.sum((y[mask] - y[mask].mean()) ** 2))


def load_subject(
    path: Path, space: Any, transition_sec: float, prep_dir: Path | None = None
) -> dict[str, Any]:
    """Eyes-closed cross-spectrum, scaled to mean auto-power 1.

    ``prep_dir``: use that recording's PREP operator R_B (``eeg.robust_reference``) in
    place of the certificate's full-pool average reference. The model must then use the
    same operator (``set_subject_sensors``)."""
    from cmc_inverse.scripts import run_hbn_fits as old

    n_f = int(BAND[1] - BAND[0])  # 1..39 Hz with 1-s windows
    old.BAND = BAND
    old.N_IMAG_DIAG_ZERO = 16 * n_f
    operator, prep = None, None
    if prep_dir is not None:
        from cmc_inverse.eeg.robust_reference import excluded, load_operator

        prep = load_operator(prep_dir, path.parts[-3])
        operator = prep["R"]
        prep = {
            "bads": prep["bads"],
            "selected_bads": prep["selected_bads"],
            "excluded": excluded(prep),
            "prep_dir": str(prep_dir),
            "coherence_median_after": prep.get("coherence_median_after"),
        }
    data = old.subject_cross_spectrum(
        path, space, "eyes_closed", transition_sec, operator=operator
    )
    auto = data["y"][data["auto_mask"]]
    scale = float(np.mean(auto))
    data["y"] = data["y"] / scale
    data["sigma"] = data["sigma"] / scale
    data["feats"] = data["feats"] / scale
    data["scale"] = scale
    data["operator"] = operator
    data["prep"] = prep
    return data


def set_subject_sensors(
    model: Any, operator: np.ndarray | None, lead_pool: np.ndarray, cert_operator: np.ndarray
) -> float:
    """Give the model the recording's sensor operator: C_B = R_B L_pool D.

    The certified model's sensor matrix is C = L_ref D with L_ref = R_cert L_pool. The
    model's own float32 buffer is a scalar multiple of R_cert L_pool (k = 0.0048363,
    set inside the B3 lead-field resolver; found 2026-11-26 when using the buffer gave
    ||C_B - C|| / ||C|| = 206), so D is recovered against R_cert L_pool itself, which
    carries k into D. With ``operator`` None the certified C is restored exactly.
    Returns ||C_B - C|| / ||C||."""
    import torch

    if not hasattr(model, "_C0"):
        c0 = model.C.real.numpy().astype(np.float64)
        l_ref = np.asarray(cert_operator, dtype=np.float64) @ lead_pool
        d = np.linalg.pinv(l_ref) @ c0
        # float32 rounding of the model's buffer limits this to ~1e-8
        err = float(np.abs(l_ref @ d - c0).max() / np.abs(c0).max())
        if err > 1e-6:
            raise RuntimeError(f"C does not factor as R_cert L_pool D ({err:.1e})")
        model._C0, model._D, model._factor_err = model.C.clone(), d, err
    if operator is None:
        model.C = model._C0.clone()
        return 0.0
    c_b = np.asarray(operator, dtype=np.float64) @ lead_pool @ model._D
    model.C = torch.as_tensor(c_b, dtype=torch.float64).to(torch.complex128)
    c0 = model._C0.real.numpy()
    return float(np.linalg.norm(c_b - c0) / np.linalg.norm(c0))


def objective(
    y: np.ndarray, g: np.ndarray, sigma: Any, p: np.ndarray, mu: np.ndarray, sd: np.ndarray
) -> float:
    """sigma is a scalar or a per-number vector (np.inf where an entry carries no data)."""
    return float(np.sum((y - g) ** 2 / np.asarray(sigma) ** 2) + np.sum(((p - mu) / sd) ** 2))


def fit_lm(
    model: Any,
    y: np.ndarray,
    sigma: Any,
    p0: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    max_iter: int,
    tol: float = 1e-7,
    step_tol: float | None = None,
    stall_nats: float | None = None,
    stall_window: int = 300,
    snapshot_iters: tuple[int, ...] = (),
    on_snapshot: Any = None,
) -> dict[str, Any]:
    """Levenberg-Marquardt MAP with a stable-fixed-point constraint on every step.

    ``stall_nats``: stop ("stalled") once the log posterior (objective / 2) has risen by
    less than this over the last ``stall_window`` iterations (A10 amendment 2026-11-26).
    ``on_snapshot(p, it, abscissa)`` is called at each iteration in ``snapshot_iters``.

    ``tol``: stop when an accepted step lowers the objective by less than this fraction.
    ``step_tol``: if given, stop instead when an accepted step moves no parameter by more
    than this many prior SDs (the objective test alone stops early in flat directions).
    """
    n_theta = 152
    p = p0.copy()
    g, jac = model.predict_and_jacobian(p[:n_theta], p[n_theta:])
    obj = objective(y, g, sigma, p, mu, sd)
    # A rejected trial leaves model.last_abscissa at the trial's value, so keep the
    # accepted point's own (found 2026-11-26: the smoke fit saved a rejected trial's +0.0105).
    abscissa = float(model.last_abscissa)
    history = [obj]  # objective after each iteration
    lam, status, it = 1e-2, "max_iter", 0
    for it in range(1, max_iter + 1):
        s_arr = np.asarray(sigma, dtype=np.float64)
        jw = jac / (s_arr[:, None] if s_arr.ndim else s_arr)
        rw = (y - g) / s_arr
        h = jw.T @ jw + np.diag(1.0 / sd**2)
        grad = jw.T @ rw - (p - mu) / sd**2
        accepted = False
        while lam < 1e8:
            step = np.linalg.solve(h + lam * np.diag(np.diag(h)), grad)
            trial = p + step
            # A trial overwrites the root-finder's warm start even when it is then rejected;
            # restore it, or every later (smaller) trial starts from the rejected point's fixed
            # point and can fail (found 2026-11-25: one rejected 40-SD trial made every later
            # step, down to 6e-5 SD, lose the fixed point).
            warm = None if model._x_warm is None else model._x_warm.copy()
            try:
                g_t = model.predict(trial[:n_theta], trial[n_theta:])
                if model.last_abscissa >= 0.0:
                    raise RuntimeError("unstable fixed point")
            except RuntimeError:
                model._x_warm = warm
                lam *= 10.0
                continue
            obj_t = objective(y, g_t, sigma, trial, mu, sd)
            # A NaN objective fails both `>=` and `<`, so the old test neither restored the
            # warm start nor rejected cleanly; every later trial then started from the
            # NaN trial's fixed point (found 2026-11-26: the saved x_star was 812 units from
            # the fixed point of the saved parameters, and the test could not re-find it).
            if not np.isfinite(obj_t) or obj_t >= obj:
                model._x_warm = warm
                lam *= 10.0
                continue
            rel = (obj - obj_t) / max(obj, 1e-300)
            p, obj = trial, obj_t
            abscissa = float(model.last_abscissa)
            lam = max(lam / 3.0, 1e-7)
            accepted = True
            break
        if not accepted:
            status = "no_descent_step"
            break
        g, jac = model.predict_and_jacobian(p[:n_theta], p[n_theta:])
        abscissa = float(model.last_abscissa)
        history.append(obj)
        if on_snapshot is not None and it in snapshot_iters:
            on_snapshot(p.copy(), it, abscissa)
        if (
            stall_nats is not None
            and it >= stall_window
            and (history[it - stall_window] - obj) / 2.0 < stall_nats
        ):
            status = "stalled"
            break
        small_step = step_tol is not None and float(np.max(np.abs(step) / sd)) < step_tol
        if (step_tol is None and rel < tol) or small_step:
            status = "converged"
            break
    return {
        "p": p,
        "g": g,
        "objective": obj,
        "n_iter": it,
        "status": status,
        "abscissa": abscissa,
        "history": history,
    }


def noise_vector(data: dict[str, Any], kind: str) -> Any:
    """sigma for the fit: the scalar, or each number's standard error (inf where no data)."""
    if kind == "scalar":
        return float(data["sigma"])
    se = np.asarray(data["se"], dtype=np.float64) / data["scale"]
    live = np.asarray(data["live"])
    out = np.full(se.shape, np.inf)
    # An entry whose standard error is at round-off carries no usable weight: it is a
    # degenerate channel pair, not a precise measurement (sub-NDARAB678VYW, pair 3-13,
    # imaginary part: SE 1e-18 against a median 1e-2, weight 1e36, objective 3e27).
    ok = live & (se > DEGENERATE_SE_REL * float(np.median(se[live])))
    out[ok] = se[ok]
    return out


def n_degenerate(data: dict[str, Any]) -> int:
    """Live entries that ``noise_vector(..., 'diag')`` drops as round-off."""
    se = np.asarray(data["se"], dtype=np.float64)
    live = np.asarray(data["live"])
    return int(np.sum(live & ~(se > DEGENERATE_SE_REL * float(np.median(se[live])))))


def newton_decrement(
    model: Any, y: np.ndarray, sigma: Any, p: np.ndarray, mu: np.ndarray, sd: np.ndarray
) -> float:
    """g'H^-1 g in prior-SD units (twice the predicted remaining objective decrease)."""
    g, jac = model.predict_and_jacobian(p[:152], p[152:])
    s = np.asarray(sigma, dtype=np.float64)
    jw = (jac / (s[:, None] if s.ndim else s)) * sd[None, :]
    grad = jw.T @ ((y - g) / s) - (p - mu) / sd
    return float(grad @ np.linalg.solve(jw.T @ jw + np.eye(p.size), grad))


def fitted_point_stats(model: Any, p: np.ndarray) -> dict[str, Any]:
    """Firing rates at the fixed point and the aperiodic exponent of the fitted spectrum."""
    import torch

    from cmc_inverse.cmc.node_torch import _IDX_ED, _IDX_ES, sigmoid_cmc

    xt = torch.as_tensor(model._x_warm)
    th = torch.as_tensor(p[:152], dtype=torch.float64)
    u0 = torch.zeros(model.r, dtype=torch.float64)
    with torch.no_grad():
        rate = (sigmoid_cmc(xt.reshape(model.r, -1)[:, :6]) * 1000.0).numpy()
        a0 = torch.func.jacrev(model.f, argnums=0)(xt, u0, th)
        s = model._csd(xt, torch.linalg.inv(a0), th, torch.as_tensor(p[152:])).numpy()
    st = model.spectral_stats(s)
    return {
        "rate_superficial_pyramidal_hz": float(rate[:, _IDX_ES].mean()),
        "rate_deep_pyramidal_hz": float(rate[:, _IDX_ED].mean()),
        "rate_pyramidal_hz": float(rate[:, [_IDX_ES, _IDX_ED]].mean()),
        "aperiodic_exponent": float(st["exponent_median"]),
        "coherence_median": float(st["coherence_median"]),
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    out_dir = args.out / "fits"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.data_root.is_dir():
        raise SystemExit(f"data root not found: {args.data_root.resolve()}")

    from cmc_inverse.evaluation.laplace_map import PriorRegime, build_local_theta_prior
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_stationary_csd_probe as probe
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate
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
    op = probe._operating_point(pargs, int(args.anchor_seed))
    model = StationaryCSD(op, np.arange(BAND[0], BAND[1]))
    x_guess = probe._resting_mean_state(op, pargs)
    theta_ref = np.asarray(op["theta_raw"], dtype=np.float64).reshape(-1)
    x_ref = model.fixed_point(theta_ref, x_guess).copy()  # warm start for every start

    prior = build_local_theta_prior(
        n_regions=int(op["n_regions"]), regime=PriorRegime.MATCHED_SIMULATOR, tight_scale=1.0
    )
    nz_mu, nz_sd = model.noise.prior()
    mu = np.concatenate([np.asarray(prior.mean, dtype=np.float64), nz_mu])
    sd = np.concatenate([np.asarray(prior.std, dtype=np.float64), nz_sd])
    space = channel_space_from_certificate(args.certificate)
    lead_pool = np.load(args.matched_leadfield / "lead_field_pool.npy").astype(np.float64)
    prep_dir = args.prep_dir if args.reference == "prep" else None
    if prep_dir is not None and not prep_dir.is_dir():
        raise SystemExit(
            f"no PREP records at {prep_dir.resolve()}; run "
            "python -m cmc_inverse.scripts.run_hbn_prep first"
        )

    files = sorted(args.data_root.glob("sub-*/eeg/*task-RestingState_eeg.bdf"))
    wanted = {s.strip() for s in args.subjects.split(",") if s.strip()}
    jobs = [
        (s_idx, path, k)
        for s_idx, path in enumerate(files)
        if not wanted or path.parts[-3] in wanted
        for k in range(int(args.n_starts))
    ]
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        jobs = jobs[i::n]
    data_cache: dict[str, Any] = {}
    for s_idx, path, k in jobs:
        subj = path.parts[-3]
        fpath = out_dir / f"{subj}_start{k:02d}.json"
        if fpath.exists():
            print(f"{subj} start {k:02d}  exists, skipped ({fpath})", flush=True)
            continue
        if subj not in data_cache:
            data_cache = {subj: load_subject(path, space, float(args.transition_sec), prep_dir)}
            data_cache[subj]["sensor_change_rel"] = set_subject_sensors(
                model, data_cache[subj]["operator"], lead_pool, space.reference_operator()
            )
        data = data_cache[subj]
        prep = data["prep"]
        if prep is not None and prep["excluded"]:
            fpath.write_text(
                json.dumps(
                    {
                        "subject": subj,
                        "start": k,
                        "reference": "prep",
                        "prep": prep,
                        "status": f"excluded: {prep['excluded']}",
                    }
                )
            )
            print(f"{subj} start {k:02d}  excluded: {prep['excluded']}", flush=True)
            continue
        sig = noise_vector(data, args.noise)
        t0 = time.time()
        # start k: 0 = the anchor point; k >= 1 = a prior draw (seeded by subject and k)
        rng = np.random.default_rng(20_000 + 100 * s_idx + k)
        draws = 0
        while True:
            draws += 1
            p0 = (
                np.concatenate([theta_ref, nz_mu])
                if k == 0
                else np.concatenate([rng.normal(mu[:152], sd[:152]), nz_mu])
            )
            model._x_warm = x_ref.copy()
            try:
                model.predict(p0[:152], p0[152:])
                stable = model.last_abscissa < 0.0
            except RuntimeError:
                stable = False
            if stable or k == 0 or not args.feasible_starts or draws >= 200:
                break
        if not stable:
            fpath.write_text(
                json.dumps(
                    {
                        "subject": subj,
                        "start": k,
                        "draws": draws,
                        "status": "bad_start: no stable fixed point",
                    }
                )
            )
            print(f"{subj} start {k:02d}  no stable fixed point at start", flush=True)
            continue
        # Start the neural gain where the predicted mean auto-power matches the data's.
        # The neural part is linear in exp(log_gain), so two predictions isolate it.
        # This sets only the starting point; the gain's prior stays broad.
        am = data["auto_mask"]
        g_a = model.predict(p0[:152], p0[152:])
        p1 = p0.copy()
        p1[-1] += np.log(2.0)
        neural = model.predict(p1[:152], p1[152:]) - g_a
        noise_part = g_a - neural
        target = max(float(np.mean(data["y"][am] - noise_part[am])), 1e-6)
        p0 = p0.copy()
        p0[-1] += np.log(target / float(np.mean(neural[am])))
        model.predict(p0[:152], p0[152:])

        def point_record(
            pv: np.ndarray, n_iter: int, status: str, abscissa: float, history: list[float] | None
        ) -> dict[str, Any]:
            """The saved record for parameters pv (final fit or a snapshot)."""
            y = data["y"]
            g = model.predict(pv[:152], pv[152:])
            x_pt = model._x_warm.copy()
            live = data["auto_mask"] | data["cross_mask"]
            diag_sig = noise_vector(data, "diag")
            try:
                dec = newton_decrement(model, y, sig, pv, mu, sd)
            except RuntimeError as exc:
                dec = float("inf")
                print(f"  decrement failed: {exc}", flush=True)
            model._x_warm = x_pt.copy()
            stats = fitted_point_stats(model, pv)
            model._x_warm = x_pt.copy()
            obj = objective(y, g, sig, pv, mu, sd)
            return {
                "subject": subj,
                "start": k,
                "draws": draws,
                "noise": args.noise,
                "status": status,
                "n_iter": n_iter,
                "seconds": time.time() - t0,
                "objective": obj,
                "newton_decrement_sq": dec,
                "converged_by_decrement": bool(dec < 1e-6),
                "stall_rule": (
                    None
                    if args.stall_nats is None
                    else {
                        "nats": float(args.stall_nats),
                        "window": int(args.stall_window),
                        "max_iter": int(args.max_iter),
                    }
                ),
                "converged_by_stall": status == "stalled",
                "end_point": status in ("stalled", "max_iter", "converged"),
                "objective_history_every10": (
                    None if history is None else [float(v) for v in history[::10]]
                ),
                "sigma": data["sigma"],
                "data_scale": data["scale"],
                "n_windows": data["n_windows"],
                "snr_rms": data["snr_rms"],
                "chi2_per_live": float(
                    np.sum((y - g)[live] ** 2) / data["sigma"] ** 2 / int(live.sum())
                ),
                "chi2_per_live_diag": float(
                    np.sum(((y - g)[live] / diag_sig[live]) ** 2) / int(live.sum())
                ),
                "r2_vs_mean": _r2(y, g, live),
                "r2_auto": _r2(y, g, data["auto_mask"]),
                "r2_cross": _r2(y, g, data["cross_mask"]),
                "abscissa": abscissa,
                "n_degenerate_se": n_degenerate(data),
                **stats,
                "params": pv.tolist(),
                "x_star": x_pt.tolist(),
                "anchor_seed": int(args.anchor_seed),
                "band_hz": list(BAND),
                "reference": args.reference,
                "prep": prep,
                "sensor_change_rel": data["sensor_change_rel"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }

        def save_snapshot(pv: np.ndarray, it: int, abscissa: float) -> None:
            d = args.out / "snapshots" / f"it{it:04d}" / "fits"
            d.mkdir(parents=True, exist_ok=True)
            srec = point_record(pv, it, "snapshot", abscissa, None)
            srec["end_point"] = True  # tested as a stop point in its own right
            (d / fpath.name).write_text(json.dumps(srec))

        snaps = tuple(int(v) for v in args.snapshot_iters.split(",") if v.strip())
        res = fit_lm(
            model,
            data["y"],
            sig,
            p0,
            mu,
            sd,
            int(args.max_iter),
            step_tol=args.step_tol,
            stall_nats=args.stall_nats,
            stall_window=int(args.stall_window),
            snapshot_iters=snaps,
            on_snapshot=save_snapshot,
        )
        rec = point_record(res["p"], res["n_iter"], res["status"], res["abscissa"], res["history"])
        dec = rec["newton_decrement_sq"]
        fpath.write_text(json.dumps(rec))
        print(
            f"{subj} start {k:02d}  {res['status']:16s} it {res['n_iter']:3d}  "
            f"dec {dec:.1e}  R2 all {rec['r2_vs_mean']:.3f} auto {rec['r2_auto']:.3f} "
            f"cross {rec['r2_cross']:.3f}  {rec['seconds']:.0f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
