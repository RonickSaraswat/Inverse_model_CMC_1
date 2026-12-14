"""A3: per-point breakdown of the Jacobian error budget on the stationary cross-spectrum,
an independent finite-difference Jacobian, and the error each verdict can tolerate.

The stationary test (``run_stationary_test.py``) uses one budget at every point,
eps = 1.461e-14 ||J W||_F: ten times the largest forward- versus reverse-mode discrepancy
seen at ten points. That covers one error source. The proposition needs ||J_true - J_used||_2
<= eps where J_used is the matrix whose SVD is used, so at each point this script measures:

(a) eps_ad   ||(J_fwd - J_rev) W||_2, the round-off in automatic differentiation;
(b) eps_fp   ||(J(x_polished) - J(x_hat)) W||_2, the error from linearising at the
             root-finder's fixed point x_hat instead of the exact one. Forward and reverse
             mode differentiate the same x_hat, so (a) cannot see this;
(c) eps_svd  ||J W - U S V'||_2 + s_max (||U'U - I||_2 + ||V'V - I||_2): the computed SVD is
             the exact SVD of a matrix within this distance of J W (polar factors of the
             computed U, V are orthonormal and within ||X'X - I||_2 of them). This is the term
             the manuscript's Remark puts into eps but never measured.

eps_total = eps_ad + eps_fp + eps_svd (triangle inequality).

(d) an independent Jacobian by central finite differences of the WHOLE map
    theta -> x*(theta) -> cross-spectrum, re-solving and polishing the fixed point at every
    step, in prior-rescaled units (step h prior SDs), at h and h/2 with Richardson
    extrapolation. This tests the implicit-function derivative and the AD code itself, which
    (a) cannot, but only down to the finite-difference resolution (truncation plus
    round-off / h), far above (a).

(e) for each target, eps_crit: the largest eps at which the verdict (identified: upper end
    <= kappa*; excluded: lower end > kappa*) still holds, by bisection on log eps. The interval
    widens monotonically with eps, so the verdict holds for every eps < eps_crit. The verdict
    is then independent of the AD budget wherever eps_crit exceeds the finite-difference
    discrepancy.

Cost: about 2 to 4 min per point (dominated by 4 x 188 fixed-point solves for (d)). The
whole population is a local run:

    caffeinate -i python -m cmc_inverse.scripts.run_error_budget_audit \
      --neural-to-noise 10 --out outputs/error_budget_a3_r10_20261123

Resumable: finished seed files are skipped. ``--no-fd`` drops (d) (about 15 s per point).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR = 0.05
EPS_UNIFORM_REL = 1.461e-14  # the stationary test's budget, relative to ||J W||_F


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--population",
        type=Path,
        default=Path("data/derived/admissible_population_20261026"),
    )
    p.add_argument("--seeds", default="")
    p.add_argument("--shard", default="", help="i/n: run every n-th seed starting at i (0-based)")
    p.add_argument("--neural-to-noise", type=float, default=10.0)
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--background-drive", type=float, default=0.5)
    p.add_argument(
        "--self-gain",
        type=float,
        default=1.6875,
        help="1.6875 = paper; 33.75 = canonical (saturation experiment)",
    )
    p.add_argument(
        "--fd-step",
        type=float,
        default=1e-4,
        help="central-difference step in prior SDs; h and h/2 are both run",
    )
    p.add_argument("--no-fd", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def polish(
    m: Any, x: np.ndarray, theta: np.ndarray, n_steps: int = 3
) -> tuple[np.ndarray, list[float]]:
    """Newton steps on f(x, 0, theta) = 0 from x; returns x and the relative residuals."""
    import torch

    th = torch.as_tensor(theta, dtype=torch.float64)
    u0 = torch.zeros(m.r, dtype=torch.float64)
    res = []
    xt = torch.as_tensor(x, dtype=torch.float64)
    for _ in range(n_steps + 1):
        with torch.no_grad():
            fx = m.f(xt, u0, th)
        res.append(float(torch.linalg.norm(fx)) / (float(torch.linalg.norm(xt)) + 1.0))
        if len(res) == n_steps + 1:
            break
        a = torch.func.jacrev(m.f, argnums=0)(xt, u0, th)
        xt = xt - torch.linalg.solve(a, fx)
    return xt.numpy(), res


def jacobians(
    m: Any, x: np.ndarray, theta: np.ndarray, z: np.ndarray, reverse: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """y, J_fwd and (optionally) J_rev at the linearisation point x."""
    import torch

    xt = torch.as_tensor(x, dtype=torch.float64)
    th0 = torch.as_tensor(theta, dtype=torch.float64)
    u0 = torch.zeros(m.r, dtype=torch.float64)
    a0_inv = torch.linalg.inv(torch.func.jacrev(m.f, argnums=0)(xt, u0, th0)).detach()
    p_theta = th0.numel()

    def fn(params: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = m.vector(m._csd(xt, a0_inv, params[:p_theta], params[p_theta:]))
        return out

    params = torch.cat([th0, torch.as_tensor(z, dtype=torch.float64)])
    y = fn(params).detach().numpy()
    jf = torch.func.jacfwd(fn)(params).detach().numpy()
    jr = torch.func.jacrev(fn)(params).detach().numpy() if reverse else None
    return y, jf, jr


def predict_polished(m: Any, theta: np.ndarray, z: np.ndarray, x_guess: np.ndarray) -> np.ndarray:
    """The observation at (theta, z) with the fixed point re-solved and polished."""
    import torch

    x = m.fixed_point(theta, x_guess)
    x, _ = polish(m, x, theta, 2)
    xt = torch.as_tensor(x)
    th = torch.as_tensor(theta, dtype=torch.float64)
    with torch.no_grad():
        u0 = torch.zeros(m.r, dtype=torch.float64)
        a0 = torch.func.jacrev(m.f, argnums=0)(xt, u0, th)
        s = m._csd(xt, torch.linalg.inv(a0), th, torch.as_tensor(z, dtype=torch.float64))
    out: np.ndarray = m.vector(s).numpy()
    return out


def fd_jacobian_w(
    m: Any, theta: np.ndarray, z: np.ndarray, sd: np.ndarray, h: float, x_star: np.ndarray
) -> np.ndarray:
    """Central differences of the whole map, column j = d y / d(param_j / sd_j)."""
    p_theta = theta.size
    full = np.concatenate([theta, z])
    cols = []
    for j in range(full.size):
        step = np.zeros_like(full)
        step[j] = h * sd[j]
        yp = predict_polished(m, (full + step)[:p_theta], (full + step)[p_theta:], x_star)
        ym = predict_polished(m, (full - step)[:p_theta], (full - step)[p_theta:], x_star)
        cols.append((yp - ym) / (2.0 * h))
    return np.stack(cols, axis=1)


def svd_backward_error(jw: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    u, s, vt = np.linalg.svd(jw, full_matrices=False)
    resid = float(np.linalg.norm(jw - (u * s[None, :]) @ vt, 2))
    ou = float(np.linalg.norm(u.T @ u - np.eye(u.shape[1]), 2))
    ov = float(np.linalg.norm(vt @ vt.T - np.eye(vt.shape[0]), 2))
    return resid + float(s[0]) * (ou + ov), s, vt, np.array([resid, ou, ov])


def verdict(b: dict[str, float], kind: str) -> str:
    lo, up = b[f"{kind}_lower"], b[f"{kind}_upper"]
    if up <= KAPPA_STAR:
        return "identified"
    if lo > KAPPA_STAR:
        return "excluded"
    return "undecided"


def fast_interval(
    w: np.ndarray, s: np.ndarray, sigma: float, eps: float, nu: float
) -> dict[str, float]:
    """Vectorised eta_bounds (same grids, same PD rules); checked against it in the tests."""
    from cmc_inverse.evaluation.prior_tolerance import s2_lower_loewner, s2_upper_loewner

    e = w**2 / nu
    up, dn = s2_upper_loewner(s, eps), s2_lower_loewner(s, eps)
    full_lo = float(np.max(np.sum(e[None, :] / (1.0 + up / sigma**2), axis=1)))
    ok = np.all(dn > -(sigma**2), axis=1)
    full_up = min(
        1.0,
        float(np.min(np.sum(e[None, :] / (1.0 + dn[ok] / sigma**2), axis=1))) if ok.any() else 1.0,
    )
    g_lo = sigma**2 / nu * np.sum(w[None, :] ** 2 / up, axis=1)
    pos = np.all(dn > 0.0, axis=1)
    g_up = (sigma**2 / nu * np.sum(w[None, :] ** 2 / dn[pos], axis=1)) if pos.any() else None
    return {
        "full_prior_lower": full_lo,
        "full_prior_upper": full_up,
        "target_only_lower": float(np.max(g_lo / (1.0 + g_lo))),
        "target_only_upper": float(np.min(g_up / (1.0 + g_up))) if g_up is not None else 1.0,
    }


def eps_crit(
    w: np.ndarray, s: np.ndarray, sigma: float, nu: float, kind: str, eps0: float
) -> float:
    """Largest eps keeping the verdict at eps0 (bisection on log10 eps, to 0.01 decade);
    inf if never lost within 1e12 x eps0, 0 if already undecided. The interval widens
    monotonically with eps, so the verdict holds for every eps below the returned value."""
    v0 = verdict(fast_interval(w, s, sigma, eps0, nu), kind)
    if v0 == "undecided":
        return 0.0
    lo, hi = np.log10(eps0), np.log10(eps0) + 12.0
    if verdict(fast_interval(w, s, sigma, 10.0**hi, nu), kind) == v0:
        return float("inf")
    while hi - lo > 0.01:
        mid = 0.5 * (lo + hi)
        if verdict(fast_interval(w, s, sigma, 10.0**mid, nu), kind) == v0:
            lo = mid
        else:
            hi = mid
    return float(10.0**lo)


def run_seed(seed: int, args: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_stationary_csd_probe as probe
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds

    pargs = probe.parse_args(
        [
            "--certificate",
            "data/derived/channel_certificate_20260804/channel_certificate.json",
            "--matched-leadfield",
            "data/derived/matched_leadfield_20260804",
            "--jacobian-manifest",
            "data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json",
            "--background-drive",
            str(args.background_drive),
            "--out",
            str(args.out),
        ]
    )
    from cmc_inverse.scripts import run_admissible_population as pop

    pop.SELF_GAIN = float(args.self_gain)
    op = probe._operating_point(pargs, seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta_rc = np.asarray(op["theta_raw"], dtype=np.float64)
    theta = theta_rc.reshape(-1)
    try:
        x_hat = m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    except RuntimeError as exc:
        return {"seed": seed, "status": f"no fixed point: {exc}"}
    if m.last_abscissa >= 0.0:
        return {"seed": seed, "status": "unstable fixed point"}

    # noise and gain exactly as run_stationary_test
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

    sd_theta = 1.0 / np.sqrt(local_theta_prior_precision_diag(m.r))
    _, sd_noise = m.noise.prior()
    sd = np.concatenate([sd_theta, sd_noise])

    y, jf, jr = jacobians(m, x_hat, theta, z, reverse=True)
    assert jr is not None
    jw = jf * sd[None, :]
    fro = float(np.linalg.norm(jw, "fro"))
    sigma = float(np.sqrt(np.mean((y - y.mean()) ** 2))) / float(args.snr)
    resolution = sigma * np.sqrt(1.0 / KAPPA_STAR - 1.0)

    eps_ad = float(np.linalg.norm((jf - jr) * sd[None, :], 2))
    x_pol, res = polish(m, x_hat, theta, 3)
    _, jf_pol, _ = jacobians(m, x_pol, theta, z, reverse=False)
    eps_fp = float(np.linalg.norm((jf_pol - jf) * sd[None, :], 2))
    eps_svd, s, vt, svd_parts = svd_backward_error(jw)
    eps_total = eps_ad + eps_fp + eps_svd
    eps_uniform = EPS_UNIFORM_REL * fro

    rec: dict[str, Any] = {
        "seed": seed,
        "status": "ok",
        "neural_to_noise": float(args.neural_to_noise),
        "sigma": sigma,
        "s_max": float(s[0]),
        "fro_jw": fro,
        "resolution": resolution,
        "fixed_point_residuals": res,
        "fixed_point_shift_rel": float(np.linalg.norm(x_pol - x_hat) / np.linalg.norm(x_hat)),
        "eps_ad": eps_ad,
        "eps_fp": eps_fp,
        "eps_svd": eps_svd,
        "svd_resid_orthU_orthV": svd_parts.tolist(),
        "eps_total": eps_total,
        "eps_uniform": eps_uniform,
        "eps_total_over_uniform": eps_total / eps_uniform,
        "eps_total_rel_fro": eps_total / fro,
        "eps_total_over_resolution": eps_total / resolution,
    }

    if not args.no_fd:
        h = float(args.fd_step)
        t0 = time.time()
        j_h = fd_jacobian_w(m, theta, z, sd, h, x_hat)
        j_h2 = fd_jacobian_w(m, theta, z, sd, h / 2.0, x_hat)
        j_rich = (4.0 * j_h2 - j_h) / 3.0
        col = np.linalg.norm(jw, axis=0)
        colrel = np.linalg.norm(j_rich - jw, axis=0) / np.where(col > 0, col, 1.0)
        rec["fd"] = {
            "h_prior_sd": h,
            "seconds": time.time() - t0,
            "spectral_fd_h_vs_ad": float(np.linalg.norm(j_h - jw, 2)),
            "spectral_fd_h2_vs_ad": float(np.linalg.norm(j_h2 - jw, 2)),
            "spectral_richardson_vs_ad": float(np.linalg.norm(j_rich - jw, 2)),
            "spectral_h_vs_h2": float(np.linalg.norm(j_h - j_h2, 2)),
            "rel_richardson_vs_ad": float(np.linalg.norm(j_rich - jw, 2) / s[0]),
            "column_rel_max": float(colrel.max()),
            "column_rel_median": float(np.median(colrel)),
            "worst_column": int(np.argmax(colrel)),
        }
        eps_fd = rec["fd"]["spectral_richardson_vs_ad"]
    else:
        eps_fd = None

    def target_rows(cw: np.ndarray) -> dict[str, Any]:
        nu = float(cw @ cw)
        w = vt @ cw
        out: dict[str, Any] = {}
        for kind, key in (("full_prior", "full"), ("target_only", "data_only")):
            bu = eta_bounds(w, s, sigma, eps_uniform, nu)
            bt = eta_bounds(w, s, sigma, 10.0 * eps_total, nu)
            ec = eps_crit(w, s, sigma, nu, kind, max(eps_uniform, 10.0 * eps_total))
            out[key] = {
                "verdict_uniform": verdict(bu, kind),
                "verdict_10x_measured_total": verdict(bt, kind),
                "lower_10x": bt[f"{kind}_lower"],
                "upper_10x": bt[f"{kind}_upper"],
                "lower_uniform": bu[f"{kind}_lower"],
                "upper_uniform": bu[f"{kind}_upper"],
                "eps_crit": ec,
                "eps_crit_over_used": ec / max(eps_uniform, 10.0 * eps_total),
                "eps_crit_over_fd": (ec / eps_fd) if eps_fd else None,
            }
        return out

    rows = {}
    for name, func in EI_ESTIMANDS.items():
        if name.startswith("log_tau"):
            continue
        grad = np.asarray(func.raw_gradient(theta_rc), dtype=np.float64).reshape(-1)
        rows[name] = target_rows(np.concatenate([grad, np.zeros(m.noise.size)]) * sd)
    n_well = int(np.sum(1.0 / (1.0 + (s / sigma) ** 2) <= KAPPA_STAR))
    rows["control_leading"] = target_rows(vt[0])
    if n_well > 0:
        rows["control_last_well_measured"] = target_rows(vt[n_well - 1])
    rec["rows"] = rows
    return rec


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    if not args.seeds and not (args.population / "seeds").is_dir():
        raise SystemExit(
            f"population not found at {args.population.resolve()}; run from the cmc_inverse "
            "project directory (the one containing outputs/) or pass --population"
        )
    out = args.out / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    if args.seeds:
        seeds = [int(v) for v in args.seeds.split(",")]
    else:
        seeds = sorted(
            int(f.stem.split("_")[1])
            for f in (args.population / "seeds").glob("seed_*.json")
            if json.loads(f.read_text())["gate"]["admissible"]
        )
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        seeds = seeds[i::n]
    tag = ("_" + args.shard.replace("/", "of")) if args.shard else ""
    (args.out / f"manifest{tag}.json").write_text(
        json.dumps(
            {
                "script": "run_error_budget_audit.py",
                "args": {k: str(v) for k, v in vars(args).items()},
                "eps_uniform_rel": EPS_UNIFORM_REL,
                "kappa_star": KAPPA_STAR,
            },
            indent=1,
        )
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
        fd = rec.get("fd", {})
        print(
            f"seed {seed}: ad {rec['eps_ad']:.2e} fp {rec['eps_fp']:.2e} svd {rec['eps_svd']:.2e}"
            f" total/uniform {rec['eps_total_over_uniform']:.3f}"
            + (f"  fd rel {fd['rel_richardson_vs_ad']:.1e}" if fd else "")
            + f"  {rec['seconds']:.0f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
