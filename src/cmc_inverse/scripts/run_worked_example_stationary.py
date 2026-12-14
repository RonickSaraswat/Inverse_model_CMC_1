"""A5: the worked example, redone at a plausible operating point on the stationary
cross-spectrum, at the measured double-precision budget.

The v12 worked example (SI S2, S3) is seed 11 on the original observation. It fails the
exponent criterion, its bounds use the single-precision floor (3.0e-6 s_max), and its
compensation and prior-shift checks ran with the box edge lowered. This script recomputes
every quantity those sections report, at a seed that passes both plausibility criteria, on
the observation the paper now defends, with eps = 10 x the measured total error at that seed
(``run_error_budget_audit``), and with no box change.

Parts (``--parts``):

local   (seconds) spectrum; per-target table (alignment rho, data-only and full-prior
        intervals, others-fixed bound, share outside the well-measured directions, and
        the variance ratio of the part inside them); the SNR multiple at which each
        bound first reaches kappa*; the compensation direction (F + Pi)^-1 c, its chi2
        per prior SD against moving only the target's own parameters, a nonlinear check
        along it, and the parameters that carry it under the model prior and under the
        SPM-width prior.
shift   (about 15 to 40 min) one synthetic dataset (SNR 40, isotropic Gaussian noise,
        fixed seed) fitted by Levenberg-Marquardt MAP 13 times, with the prior mean of
        one block (tau_i, the nine connection strengths, the six self-connections)
        shifted by -2, -1, +1, +2 prior SD, plus the baseline. Fitted changes are
        compared with the linear prediction c'(F + Pi)^-1 Pi dmu.
modes   (about 2 to 5 h; run locally) 64 fits to the same dataset from independent prior
        draws; distinct modes, their objectives, and the intervals at each mode.

    python -m cmc_inverse.scripts.run_worked_example_stationary --seed 203 --parts local \
      --out outputs/worked_example_a5_seed203_20261124
    caffeinate -i python -m cmc_inverse.scripts.run_worked_example_stationary --seed 203 \
      --parts shift,modes --out outputs/worked_example_a5_seed203_20261124

Each fit writes one JSON, so the shift and modes parts resume after an interruption.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

KS = 0.05
N_PER = 19
BLOCKS: dict[str, tuple[int, ...]] = {
    "tau_i": (1,),
    "couplings": tuple(range(4, 13)),
    "self": tuple(range(13, 19)),
}
SHIFTS = (-2.0, -1.0, 1.0, 2.0)
NOISE_BLOCK = "noise"  # the SPM noise parameters a, b, c (all but the broad neural gain)


def block_index(block: str, r_count: int, n_noise: int) -> np.ndarray:
    """Indices in the full (theta, z) vector of one shifted block."""
    if block == "none":
        return np.zeros(0, dtype=int)
    if block == NOISE_BLOCK:
        return np.arange(r_count * N_PER, r_count * N_PER + n_noise - 1)
    mask = np.zeros((r_count, N_PER), dtype=bool)
    mask[:, list(BLOCKS[block])] = True
    return np.flatnonzero(mask.reshape(-1))


DIAGNOSTICS = ("log_tau_ratio", "log_tau_common_mode")
SPM_LOG_VAR = 1.0 / 32.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seed", type=int, default=203)
    p.add_argument("--parts", default="local")
    p.add_argument("--neural-to-noise", type=float, default=10.0)
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--audit", type=Path, default=Path("outputs/error_budget_a3_r10_20261123"))
    p.add_argument("--noise-seed", type=int, default=20261124)
    p.add_argument("--n-starts", type=int, default=64)
    p.add_argument(
        "--max-iter-modes",
        type=int,
        default=800,
        help="iteration cap for the mode scan, whose starts are far from any mode",
    )
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument(
        "--tol",
        type=float,
        default=1e-10,
        help="a fit stops when no parameter moves by more than this many prior SDs in an "
        "accepted step; the HBN fitter's objective test (relative 1e-7) stops early along "
        "the flat target directions",
    )
    p.add_argument("--shard", default="", help="i/n for the modes part")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- setup
def setup(args: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.evaluation.laplace_map import PriorRegime, build_local_theta_prior
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_stationary_csd_probe as probe

    pargs = probe.parse_args(
        [
            "--certificate",
            "data/derived/channel_certificate_20260804/channel_certificate.json",
            "--matched-leadfield",
            "data/derived/matched_leadfield_20260804",
            "--jacobian-manifest",
            "data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json",
            "--out",
            str(args.out),
        ]
    )
    op = probe._operating_point(pargs, args.seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta_rc = np.asarray(op["theta_raw"], dtype=np.float64)
    theta = theta_rc.reshape(-1)
    m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    x_warm = m._x_warm.copy()
    z = np.zeros(m.noise.size)
    diag = m.iu[0] == m.iu[1]
    auto = np.zeros(2 * len(m.freqs) * len(m.iu[0]), dtype=bool)
    auto[: len(m.freqs) * len(m.iu[0])] = np.tile(diag, len(m.freqs))
    y0 = m.predict(theta, z)
    z2 = z.copy()
    z2[-1] = np.log(2.0)
    neural = m.predict(theta, z2) - y0
    noise = y0 - neural
    z[-1] = np.log(float(args.neural_to_noise) * noise[auto].mean() / neural[auto].mean())
    m._x_warm = x_warm.copy()
    y, jac = m.predict_and_jacobian(theta, z)
    sigma = float(np.sqrt(np.mean((y - y.mean()) ** 2))) / float(args.snr)
    prior = build_local_theta_prior(
        n_regions=int(op["n_regions"]), regime=PriorRegime.MATCHED_SIMULATOR, tight_scale=1.0
    )
    nz_mu, nz_sd = m.noise.prior()
    mu = np.concatenate([np.asarray(prior.mean, dtype=np.float64), nz_mu])
    mu[-1] = z[-1]
    sd = np.concatenate([np.asarray(prior.std, dtype=np.float64), nz_sd])
    rec = json.loads((args.audit / "seeds" / f"seed_{args.seed:05d}.json").read_text())
    eps = 10.0 * float(rec["eps_total"])
    return {
        "m": m,
        "op": op,
        "theta_rc": theta_rc,
        "p0": np.concatenate([theta, z]),
        "y": y,
        "jac": jac,
        "sigma": sigma,
        "mu": mu,
        "sd": sd,
        "eps": eps,
        "x_warm": x_warm,
        "eps_source": f"10 x measured total at seed {args.seed} ({args.audit})",
    }


def targets(theta_rc: np.ndarray, n_noise: int) -> dict[str, np.ndarray]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    out = {}
    for name, fn in EI_ESTIMANDS.items():
        g = np.asarray(fn.raw_gradient(theta_rc), dtype=np.float64).reshape(-1)
        out[name] = np.concatenate([g, np.zeros(n_noise)])
    return out


# ----------------------------------------------------------------------------- local
def part_local(st: dict[str, Any]) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import log_metric_jacobian_diag
    from cmc_inverse.evaluation.prior_tolerance import gamma_star_interval
    from cmc_inverse.scripts.run_error_budget_audit import fast_interval

    sigma, sd, eps = st["sigma"], st["sd"], st["eps"]
    jw = st["jac"] * sd[None, :]
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    kdir = 1.0 / (1.0 + (s / sigma) ** 2)
    well = kdir <= KS
    n_noise = st["m"].noise.size
    res = {
        "seed_sigma": sigma,
        "eps": eps,
        "eps_source": st["eps_source"],
        "eps_over_resolution": eps / (sigma * np.sqrt(1 / KS - 1)),
        "n_params": int(sd.size),
        "n_well_measured": int(well.sum()),
        "singular_values": s.tolist(),
        "kappa_per_direction": kdir.tolist(),
        "rows": {},
    }

    def snr_multiple(w: np.ndarray, nu: float, kind: str) -> float | None:
        """First m on a 0.02-decade grid up to 1e12 with the bound <= kappa* at sigma/m.

        full: certified identification (full-prior UPPER end). Not monotone in m: once
        sigma/m falls below eps the upper bound reverts to 1, so a scan, not bisection.
        data_only: the data-only LOWER end, the level below which identification by the data
        alone is impossible. None: not reached by 1e12."""
        for lg in np.arange(0.0, 12.0001, 0.02):
            b = fast_interval(w, s, sigma / 10.0**lg, eps, nu)
            if (b["full_prior_upper"] if kind == "full" else b["target_only_lower"]) <= KS:
                return float(10.0**lg)
        return None

    sd_spm = np.concatenate(
        [
            np.sqrt(SPM_LOG_VAR)
            / np.abs(np.asarray(log_metric_jacobian_diag(st["theta_rc"])).reshape(-1)),
            sd[-n_noise:],
        ]
    )
    for name, c in targets(st["theta_rc"], n_noise).items():
        cw = c * sd
        nu = float(cw @ cw)
        w = vt @ cw
        w_u = w / np.sqrt(nu)
        b = fast_interval(w, s, sigma, eps, nu)
        rho = float(np.sqrt(np.sum(w_u[well] ** 2)))
        w_in = np.where(well, w, 0.0)
        nu_in = float(w_in @ w_in)
        k_in = (
            (lambda g: g / (1 + g))(
                sigma**2 / nu_in * float(np.sum(w_in[well] ** 2 / s[well] ** 2))
            )
            if nu_in > 0
            else None
        )
        gi = gamma_star_interval(w_u, s, sigma, eps, KS)
        # compensation direction in prior-SD units: (F~ + I)^-1 cw, scaled to one prior SD
        d = vt.T @ (w / (1.0 + (s / sigma) ** 2))
        d = d * np.sqrt(nu) / float(cw @ d)  # cw'd = sqrt(nu): one prior SD
        own = cw * np.sqrt(nu) / nu  # min-norm move on own parameters
        chi2_comp = float(np.sum((jw @ d) ** 2) / sigma**2)
        chi2_own = float(np.sum((jw @ own) ** 2) / sigma**2)
        order = np.argsort(-np.abs(d))[:6]
        outside = np.flatnonzero(c == 0)
        order_out = outside[np.argsort(-np.abs(d[outside]))[:6]]
        # same direction under the SPM-width prior
        jws = st["jac"] * sd_spm[None, :]
        cws = c * sd_spm
        hs = jws.T @ jws / sigma**2 + np.eye(sd.size)
        ds = np.linalg.solve(hs, cws)
        ds = ds * np.sqrt(float(cws @ cws)) / float(cws @ ds)
        order_s = np.argsort(-np.abs(ds))[:6]
        res["rows"][name] = {
            "diagnostic": name in DIAGNOSTICS,
            "rho": rho,
            "e_out": 1.0 - rho**2,
            "kappa_inside_well_measured": k_in,
            **b,
            "others_fixed_lower": gi["others_fixed_lower"],
            "others_fixed_upper": gi["others_fixed_upper"],
            "gamma_star_lower": gi["gamma_star_lower"],
            "gamma_star_upper": gi["gamma_star_upper"],
            "snr_multiple_full_prior": snr_multiple(w, nu, "full"),
            "snr_multiple_data_only_lower": snr_multiple(w, nu, "data_only"),
            "chi2_per_prior_sd_compensated": chi2_comp,
            "chi2_per_prior_sd_own_only": chi2_own,
            "compensation_top_model_prior": [[int(i), float(d[i])] for i in order],
            "compensation_top_outside_own": [[int(i), float(d[i])] for i in order_out],
            "compensation_share_outside_own": float(np.sum(d[outside] ** 2) / np.sum(d**2)),
            "compensation_top_spm_prior": [[int(i), float(ds[i])] for i in order_s],
            "_d": d.tolist(),
        }
    res["nonlinear_check"] = nonlinear_check(st, res)
    for r in res["rows"].values():
        r.pop("_d")
    return res


def nonlinear_check(st: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    """Simulate along the compensation direction: chi2 at steps 0.1, 0.5, 1 prior SD."""
    m, sd, sigma = st["m"], st["sd"], st["sigma"]
    n_t = st["theta_rc"].size
    out: dict[str, Any] = {}
    for name, r in res["rows"].items():
        d = np.asarray(r["_d"])
        row = {}
        for step in (0.1, 0.5, 1.0):
            p = st["p0"] + step * d * sd
            m._x_warm = st["x_warm"].copy()
            try:
                g = m.predict(p[:n_t], p[n_t:])
                chi2 = float(np.sum((g - st["y"]) ** 2) / sigma**2)
                stable = bool(m.last_abscissa < 0)
            except RuntimeError:
                chi2, stable = None, False
            lin = step**2 * r["chi2_per_prior_sd_compensated"]
            row[f"{step:g}"] = {"chi2_simulated": chi2, "chi2_linear": lin, "stable": stable}
        out[name] = row
    m._x_warm = st["x_warm"].copy()
    return out


# ----------------------------------------------------------------------------- fits
def synthetic(st: dict[str, Any], noise_seed: int) -> np.ndarray:
    rng = np.random.default_rng(noise_seed)
    out: np.ndarray = st["y"] + st["sigma"] * rng.standard_normal(st["y"].size)
    return out


def fit(
    st: dict[str, Any],
    y: np.ndarray,
    p_start: np.ndarray,
    mu: np.ndarray,
    max_iter: int,
    tol: float = 1e-10,
) -> dict[str, Any]:
    from cmc_inverse.scripts.fit_hbn_stationary import fit_lm

    st["m"]._x_warm = st["x_warm"].copy()
    t0 = time.time()
    try:
        r = fit_lm(st["m"], y, st["sigma"], p_start, mu, st["sd"], max_iter, step_tol=tol)
    except RuntimeError as exc:
        return {"status": f"failed: {exc}", "seconds": time.time() - t0}
    x_star = None if st["m"]._x_warm is None else st["m"]._x_warm.copy()
    return {
        "status": r["status"],
        "n_iter": r["n_iter"],
        "objective": r["objective"],
        "chi2_data": float(np.sum((y - r["g"]) ** 2) / st["sigma"] ** 2),
        "p": r["p"].tolist(),
        "seconds": time.time() - t0,
        "x_star": None if x_star is None else x_star.tolist(),
    }


def posterior_at(st: dict[str, Any], p: np.ndarray) -> dict[str, Any]:
    """Target values, Laplace SDs and intervals at a fitted parameter vector."""
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.run_error_budget_audit import fast_interval

    m, sd, sigma = st["m"], st["sd"], st["sigma"]
    n_t = st["theta_rc"].size
    g, jac = m.predict_and_jacobian(p[:n_t], p[n_t:])
    jw = jac * sd[None, :]
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    th = p[:n_t].reshape(st["theta_rc"].shape)
    out = {}
    for name, fn in EI_ESTIMANDS.items():
        c = np.concatenate([np.asarray(fn.raw_gradient(th)).reshape(-1), np.zeros(m.noise.size)])
        cw = c * sd
        nu = float(cw @ cw)
        b = fast_interval(vt @ cw, s, sigma, st["eps"], nu)
        out[name] = {
            "value": float(fn.evaluate(th)),
            "posterior_sd": float(np.sqrt(b["full_prior_upper"] * nu)),
            **b,
        }
    return out


def part_shift(st: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    fits_dir = args.out / "shift_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    y = synthetic(st, args.noise_seed)
    r_count = st["theta_rc"].shape[0]
    n_t = st["theta_rc"].size
    n_noise = st["m"].noise.size
    arms = [("baseline", "none", 0.0)] + [
        (f"{b}_{k:+g}sd", b, k) for b in (*BLOCKS, NOISE_BLOCK) for k in SHIFTS
    ]
    for arm, block, k in arms:
        path = fits_dir / f"{arm}.json"
        if path.exists():
            continue
        mu = st["mu"].copy()
        idx = block_index(block, r_count, n_noise)
        mu[idx] += k * st["sd"][idx]
        rec = fit(st, y, st["p0"].copy(), mu, args.max_iter, args.tol)
        rec.update({"arm": arm, "block": block, "shift_sd": k})
        if "p" in rec:
            rec["targets"] = posterior_at(st, np.asarray(rec["p"]))
        path.write_text(json.dumps(rec))
        print(
            f"shift {arm:16s} {rec['status']:16s} it {rec.get('n_iter', 0):3d} "
            f"chi2 {rec.get('chi2_data', float('nan')):.2f}  {rec['seconds']:.0f} s",
            flush=True,
        )
    # score: fitted change vs linear prediction c'(F + Pi)^-1 Pi dmu at the truth
    recs = {a: json.loads((fits_dir / f"{a}.json").read_text()) for a, _, _ in arms}
    base = recs["baseline"]
    if "targets" not in base:
        return {"status": "baseline failed"}
    jw = st["jac"] / st["sigma"]
    h = jw.T @ jw + np.diag(1.0 / st["sd"] ** 2)
    pairs = []
    for arm, block, k in arms[1:]:
        r = recs[arm]
        if "targets" not in r:
            continue
        dmu = np.zeros(st["sd"].size)
        idx = block_index(block, r_count, n_noise)
        dmu[idx] = k * st["sd"][idx]
        for name, fn in EI_ESTIMANDS.items():
            if name.startswith("log_tau"):
                continue
            own = (np.asarray(fn.raw_gradient(st["theta_rc"])).reshape(r_count, N_PER) != 0).any(0)
            if block in BLOCKS and own[list(BLOCKS[block])].any():
                continue  # score only against blocks outside the target's definition
            c = np.concatenate(
                [
                    np.asarray(fn.raw_gradient(st["theta_rc"])).reshape(-1),
                    np.zeros(st["sd"].size - n_t),
                ]
            )
            pred = float(c @ np.linalg.solve(h, dmu / st["sd"] ** 2))
            fitted = r["targets"][name]["value"] - base["targets"][name]["value"]
            pairs.append(
                {
                    "arm": arm,
                    "target": name,
                    "predicted": pred,
                    "fitted": fitted,
                    "fitted_in_posterior_sd": fitted / base["targets"][name]["posterior_sd"],
                    "delta_chi2": r["chi2_data"] - base["chi2_data"],
                }
            )
    pr = np.array([q["predicted"] for q in pairs])
    fi = np.array([q["fitted"] for q in pairs])
    slope = float(pr @ fi / (pr @ pr)) if pairs else None
    r2 = float(1 - np.sum((fi - pr) ** 2) / np.sum((fi - fi.mean()) ** 2)) if pairs else None
    return {
        "n_fits_ok": sum("targets" in r for r in recs.values()),
        "n_pairs": len(pairs),
        "r2": r2,
        "slope_through_origin": slope,
        "median_rel_error": float(np.median(np.abs(fi - pr) / np.maximum(np.abs(fi), 1e-12)))
        if pairs
        else None,
        "baseline": {k: v for k, v in base.items() if k != "p"},
        "pairs": pairs,
    }


def newton_decrement(
    st: dict[str, Any], y: np.ndarray, p: np.ndarray, mu: np.ndarray, x_star: Any = None
) -> float:
    """g'H^-1 g in prior-SD units: twice the objective decrease a Newton step predicts.

    The convergence certificate: a fit is at a mode when this is far below one nat,
    whatever the optimiser's own stopping label says."""
    n_t = st["theta_rc"].size
    if x_star is not None:  # the fit's own fixed point; the operating point's may be far away
        st["m"]._x_warm = np.asarray(x_star).copy()
    g, j = st["m"].predict_and_jacobian(p[:n_t], p[n_t:])
    jw = j * st["sd"][None, :] / st["sigma"]
    grad = jw.T @ ((y - g) / st["sigma"]) - (p - mu) / st["sd"]
    return float(grad @ np.linalg.solve(jw.T @ jw + np.eye(p.size), grad))


def feasible_start(
    st: dict[str, Any], rng: np.random.Generator, max_tries: int = 200
) -> tuple[np.ndarray | None, int]:
    """A prior draw of the CMC parameters with a stable fixed point (noise at prior means).

    The stationary observation exists only at a stable fixed point, so draws without one are
    rejected and redrawn; the number of draws is recorded."""
    n_t = st["theta_rc"].size
    for tries in range(1, max_tries + 1):
        p = np.concatenate([rng.normal(st["mu"][:n_t], st["sd"][:n_t]), st["mu"][n_t:]])
        st["m"]._x_warm = st["x_warm"].copy()
        try:
            st["m"].predict(p[:n_t], p[n_t:])
        except RuntimeError:
            continue
        if st["m"].last_abscissa < 0.0:
            return p, tries
    return None, max_tries


MODE_DECREMENT = 1e-6  # a fit counts as a mode when g'H^-1 g is below this
MODE_DIST = 0.05  # two modes are the same if no parameter differs by more (prior SD)


def part_modes(st: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    fits_dir = args.out / "mode_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    y = synthetic(st, args.noise_seed)
    idx = list(range(args.n_starts))
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        idx = idx[i::n]
    for k in idx:
        path = fits_dir / f"start_{k:03d}.json"
        if path.exists():
            continue
        p0, tries = feasible_start(st, np.random.default_rng(args.noise_seed + 1000 + k))
        if p0 is None:
            path.write_text(json.dumps({"start": k, "status": "no_feasible_draw", "draws": tries}))
            continue
        rec = fit(st, y, p0, st["mu"], args.max_iter_modes, args.tol)
        rec.update({"start": k, "draws": tries})
        if "p" in rec:
            try:
                rec["newton_decrement_sq"] = newton_decrement(
                    st, y, np.asarray(rec["p"]), st["mu"], rec.get("x_star")
                )
            except RuntimeError as exc:
                rec["newton_decrement_sq"] = float("inf")
                rec["decrement_error"] = str(exc)
            if rec["newton_decrement_sq"] < MODE_DECREMENT:
                st["m"]._x_warm = np.asarray(rec["x_star"]).copy()
                rec["targets"] = posterior_at(st, np.asarray(rec["p"]))
        path.write_text(json.dumps(rec))
        print(
            f"mode start {k:03d} draws {tries:3d} {rec['status']:16s} "
            f"obj {rec.get('objective', float('nan')):.4f} "
            f"decrement {rec.get('newton_decrement_sq', float('nan')):.1e}  "
            f"{rec.get('seconds', 0):.0f} s",
            flush=True,
        )
    return summarise_modes(st, y, args)


def summarise_modes(st: dict[str, Any], y: np.ndarray, args: argparse.Namespace) -> dict[str, Any]:
    recs = [
        json.loads(f.read_text()) for f in sorted((args.out / "mode_fits").glob("start_*.json"))
    ]
    at_mode = sorted((r for r in recs if "targets" in r), key=lambda r: r["objective"])
    base_path = args.out / "shift_fits" / "baseline.json"
    base = json.loads(base_path.read_text()) if base_path.exists() else None
    truth_obj = float(
        np.sum((y - st["y"]) ** 2) / st["sigma"] ** 2
        + np.sum(((st["p0"] - st["mu"]) / st["sd"]) ** 2)
    )
    modes: list[dict[str, Any]] = []
    for r in at_mode:
        p = np.asarray(r["p"])
        for md in modes:
            if np.max(np.abs(p - md["p"]) / st["sd"]) < MODE_DIST:
                md["starts"].append(r["start"])
                break
        else:
            modes.append(
                {
                    "objective": r["objective"],
                    "p": p,
                    "starts": [r["start"]],
                    "targets": r["targets"],
                }
            )
    best = modes[0]["objective"] if modes else None
    return {
        "n_starts": len(recs),
        "n_no_feasible_draw": sum(r["status"] == "no_feasible_draw" for r in recs),
        "draws_per_feasible_start_median": float(
            np.median([r["draws"] for r in recs if "draws" in r] or [0])
        ),
        "n_at_mode": len(at_mode),
        "n_not_at_mode": sum("p" in r and "targets" not in r for r in recs),
        "objective_at_truth": truth_obj,
        "objective_baseline_fit_from_truth": base["objective"] if base else None,
        "modes": [
            {
                "objective": md["objective"],
                "above_best": md["objective"] - best,
                "n_starts": len(md["starts"]),
                "starts": md["starts"],
                "max_dist_to_baseline_prior_sd": float(
                    np.max(np.abs(md["p"] - np.asarray(base["p"])) / st["sd"])
                )
                if base
                else None,
                "targets": md["targets"],
            }
            for md in modes
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    if not Path("data/derived/admissible_population_20261026").is_dir():
        raise SystemExit("run from the cmc_inverse project directory (outputs/)")
    args.out.mkdir(parents=True, exist_ok=True)
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    st = setup(args)
    parts = [p.strip() for p in args.parts.split(",")]
    for part in parts:
        t0 = time.time()
        if part == "local":
            res = part_local(st)
        elif part == "shift":
            res = part_shift(st, args)
        elif part == "modes":
            res = part_modes(st, args)
        else:
            raise SystemExit(f"unknown part {part}")
        res["seconds"] = time.time() - t0
        res["seed"] = args.seed
        (args.out / f"{part}.json").write_text(json.dumps(res, indent=1, default=float))
        print(f"part {part} done in {res['seconds'] / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
