"""Posterior validation: exact NUTS against the test's Gaussian answer, one chain per call.

One call runs one
chain for one dataset; chains of the same dataset share a cached setup.

Setup (per seed, SNR and dataset; deterministic, so parallel chains agree):
1. the operating point, noise parameters, prior and sigma exactly as
   ``run_stationary_test.py`` (sigma = SD(f(theta_op)) / snr);
2. kappa_Laplace at theta_op for every target: the number in the paper's tables, checked
   against a saved record when one exists;
3. a truth drawn from the prior, rejected until it has a stable fixed point, and
   y = f(truth) + sigma * noise;
4. ``--mode full``: the MAP (Levenberg-Marquardt from the truth) and the Laplace covariance
   there, used to whiten NUTS; ``--mode linear``: the first-order model at the truth, whose
   exact posterior is known (the sampler check).

    python -m cmc_inverse.scripts.run_posterior_validation --seed 11 --dataset 0 \\
        --snr 40 --mode linear --chain 0 --out outputs/postval_pilot_20261128
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

SAVED_TEST = Path("outputs/stationary_test_a3_eps10xtotal_r10_20261124/seeds")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seed", type=int, required=True, help="operating point (population seed)")
    p.add_argument("--dataset", type=int, required=True, help="truth and noise draw index")
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--mode", choices=("full", "linear"), default="full")
    p.add_argument("--chain", type=int, default=0)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--max-tree-depth", type=int, default=10)
    p.add_argument(
        "--init-at",
        choices=("dispersed", "map", "truth"),
        default="dispersed",
        help="dispersed: drawn from the whitened Gaussian, shrunk into its typical "
        "set; map / truth: start exactly there (multimodality check)",
    )
    p.add_argument(
        "--full-mass",
        action="store_true",
        help="adapt a dense mass matrix during warm-up (on top of the Laplace "
        "whitening); needed where the posterior is curved",
    )
    p.add_argument("--background-drive", type=float, default=0.5)
    p.add_argument("--self-gain", type=float, default=1.6875)
    p.add_argument("--neural-to-noise", type=float, default=10.0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="print a progress line every N iterations (0 = off)",
    )
    p.add_argument(
        "--setup-only",
        action="store_true",
        help="build and check the setup (kappa at theta_op, truth, MAP), no chain",
    )
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def build_model(args: argparse.Namespace) -> dict[str, Any]:
    """Model, prior and sigma exactly as run_stationary_test.py."""
    import torch

    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_admissible_population as pop
    from cmc_inverse.scripts import run_stationary_csd_probe as probe
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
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
    pop.SELF_GAIN = float(args.self_gain)
    op = probe._operating_point(pargs, args.seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta_rc = np.asarray(op["theta_raw"], dtype=np.float64)
    theta = theta_rc.reshape(-1)
    m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    if not m.last_abscissa < 0.0:
        raise RuntimeError(f"seed {args.seed}: unstable operating point")
    z = np.zeros(m.noise.size)
    diag = m.iu[0] == m.iu[1]
    auto = np.zeros(2 * len(m.freqs) * len(m.iu[0]), dtype=bool)
    auto[: len(m.freqs) * len(m.iu[0])] = np.tile(diag, len(m.freqs))
    y0 = m.predict(theta, z)
    z2 = z.copy()
    z2[-1] = np.log(2.0)
    neural = m.predict(theta, z2) - y0
    z[-1] = np.log(float(args.neural_to_noise) * (y0 - neural)[auto].mean() / neural[auto].mean())
    with torch.no_grad():
        y_op = m.predict(theta, z)
    sigma = float(np.sqrt(np.mean((y_op - y_op.mean()) ** 2))) / float(args.snr)
    sd = np.concatenate([1.0 / np.sqrt(local_theta_prior_precision_diag(m.r)), m.noise.prior()[1]])
    x_op = m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    return {
        "model": m,
        "theta_rc": theta_rc,
        "x_op": x_op,
        "mu": np.concatenate([theta, z]),
        "sd": sd,
        "sigma": sigma,
        "p_theta": theta.size,
    }


def targets() -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    return dict(EI_ESTIMANDS)


def grad_vector(func: Any, params: np.ndarray, p_theta: int, r: int) -> np.ndarray:
    g = np.asarray(func.raw_gradient(params[:p_theta].reshape(r, -1)), dtype=np.float64)
    return np.concatenate([g.reshape(-1), np.zeros(params.size - p_theta)])


def kappa_table(
    cov: np.ndarray, at: np.ndarray, sd: np.ndarray, p_theta: int, r: int
) -> dict[str, float]:
    from cmc_inverse.evaluation.posterior_mcmc import kappa

    return {n: kappa(grad_vector(f, at, p_theta, r), cov, sd) for n, f in targets().items()}


def make_setup(args: argparse.Namespace, ddir: Path) -> dict[str, Any]:
    import torch

    from cmc_inverse.evaluation.posterior_mcmc import (
        LinearProblem,
        OutsideSupport,
        StationaryProblem,
        find_map,
        laplace_cov,
        laplace_factor,
    )

    t0 = time.time()
    b = build_model(args)
    m, mu, sd, sigma, p_theta = b["model"], b["mu"], b["sd"], b["sigma"], b["p_theta"]
    r = m.r
    prob_op = StationaryProblem(m, mu, sd, np.zeros(1), sigma, p_theta, b["x_op"])
    y_op, j_op = prob_op.jacobian(mu)
    cov_op = laplace_cov(j_op, sd, sigma)
    k_op = kappa_table(cov_op, mu, sd, p_theta, r)
    _, s_op, vt_op = np.linalg.svd(j_op * sd[None, :], full_matrices=False)
    n_well = int(np.sum(1.0 / (1.0 + (s_op / sigma) ** 2) <= 0.05))
    controls = {"leading_direction": vt_op[0] / sd}
    if n_well > 0:
        controls["last_well_measured_direction"] = vt_op[n_well - 1] / sd
    k_ctrl_op = {
        n: float(c @ cov_op @ c) / float(np.sum((c * sd) ** 2)) for n, c in controls.items()
    }

    check: dict[str, Any] = {}
    saved = SAVED_TEST / f"seed_{args.seed:05d}.json"
    if (
        saved.exists()
        and args.snr == 40.0
        and args.self_gain == 1.6875
        and args.background_drive == 0.5
    ):
        rec = json.loads(saved.read_text())
        check = {
            "saved_sigma": rec["sigma"],
            "sigma": sigma,
            "kappa": {
                n: {
                    "saved_lower": rec["rows"][n]["full_prior_lower"],
                    "saved_upper": rec["rows"][n]["full_prior_upper"],
                    "here": k_op[n],
                }
                for n in k_op
                if n in rec["rows"]
            },
        }

    # truth from the prior, inside the support
    rng = np.random.default_rng([args.seed, args.dataset, int(round(args.snr * 1000)), 7])
    n_rejected = 0
    while True:
        truth = mu + sd * rng.standard_normal(mu.size)
        try:
            with torch.no_grad():
                f_true = prob_op.predict(torch.as_tensor(truth)).numpy()
            break
        except OutsideSupport:
            n_rejected += 1
            if n_rejected > 500:
                raise RuntimeError("no stable truth in 500 prior draws")
    y = f_true + sigma * rng.standard_normal(f_true.size)

    out: dict[str, Any] = {
        "seed": args.seed,
        "dataset": args.dataset,
        "snr": args.snr,
        "mode": args.mode,
        "sigma": sigma,
        "n_obs": int(y.size),
        "d": int(mu.size),
        "p_theta": p_theta,
        "n_regions": r,
        "n_truth_rejected": n_rejected,
        "n_well_measured_op": n_well,
        "kappa_laplace_op": k_op,
        "kappa_controls_op": k_ctrl_op,
        "saved_test_check": check,
        "targets_true": {
            n: float(f.evaluate(truth[:p_theta].reshape(r, -1))) for n, f in targets().items()
        },
    }
    arrays: dict[str, np.ndarray] = {
        "mu": mu,
        "sd": sd,
        "truth": truth,
        "y": y,
        **{f"control_{n}": c for n, c in controls.items()},
    }
    prob = StationaryProblem(m, mu, sd, y, sigma, p_theta, b["x_op"])
    y_t, j_t = prob.jacobian(truth)
    cov_t = laplace_cov(j_t, sd, sigma)
    out["kappa_laplace_true"] = kappa_table(cov_t, truth, sd, p_theta, r)
    if args.mode == "linear":
        lin = LinearProblem(y0=y_t, jac=j_t, ref=truth, mu=mu, sd=sd, y=y, sigma=sigma)
        center, cov, root = lin.exact_posterior()
        out["kappa_exact_linear"] = kappa_table(cov, center, sd, p_theta, r)
        arrays.update(jac=j_t, y0=y_t)
    else:
        center, info = find_map(prob, truth)
        _, j_map = prob.jacobian(center)
        cov, root, _, _ = laplace_factor(j_map, sd, sigma)
        out["map"] = {
            "objective": info["objective"],
            "iterations": info["iterations"],
            "objective_at_truth_start": info["history"][0] if info["history"] else None,
        }
        out["kappa_laplace_map"] = kappa_table(cov, center, sd, p_theta, r)
        out["laplace_sd_map"] = {
            n: float(
                np.sqrt(
                    grad_vector(f, center, p_theta, r) @ cov @ grad_vector(f, center, p_theta, r)
                )
            )
            for n, f in targets().items()
        }
        out["targets_map"] = {
            n: float(f.evaluate(center[:p_theta].reshape(r, -1))) for n, f in targets().items()
        }
    # Monte Carlo prior variance of each nonlinear target (untruncated prior)
    pr = mu[None, :] + sd[None, :] * np.random.default_rng(99).standard_normal((4000, mu.size))
    pv: dict[str, float] = {}
    for n, f in targets().items():
        vals = []
        for row in pr:
            try:
                vals.append(f.evaluate(row[:p_theta].reshape(r, -1)))
            except ValueError:
                pass
        pv[n] = float(np.var(vals))
    out["prior_var_mc"] = pv
    out["prior_var_linear_op"] = {
        n: float(np.sum((grad_vector(f, mu, p_theta, r) * sd) ** 2)) for n, f in targets().items()
    }
    arrays.update(center=center, chol=root)  # any square root of cov whitens; SVD-based
    out["setup_seconds"] = time.time() - t0
    ddir.mkdir(parents=True, exist_ok=True)
    tmp = ddir / f"setup.{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    tmp.replace(ddir / "setup.npz")
    tmpj = ddir / f"setup.{os.getpid()}.json"
    tmpj.write_text(json.dumps(out, indent=1))
    tmpj.replace(ddir / "setup.json")
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    import torch

    from cmc_inverse.evaluation.posterior_mcmc import (
        LinearProblem,
        StationaryProblem,
        functional_draws,
        run_nuts,
    )

    args = parse_args(argv)
    torch.set_num_threads(int(args.threads))
    ddir = args.out / f"seed{args.seed:03d}_snr{args.snr:g}_ds{args.dataset:03d}_{args.mode}"
    if not (ddir / "setup.json").exists():
        make_setup(args, ddir)
    setup = json.loads((ddir / "setup.json").read_text())
    print(
        json.dumps(
            {k: setup[k] for k in setup if k.startswith(("kappa", "saved", "n_", "map"))}, indent=1
        ),
        flush=True,
    )
    if args.setup_only:
        return 0
    cpath = ddir / f"chain_{args.chain}.npz"
    if cpath.exists():
        print(f"{cpath} exists; skipped")
        return 0
    arr = np.load(ddir / "setup.npz")
    if args.mode == "linear":
        prob: Any = LinearProblem(
            y0=arr["y0"],
            jac=arr["jac"],
            ref=arr["truth"],
            mu=arr["mu"],
            sd=arr["sd"],
            y=arr["y"],
            sigma=setup["sigma"],
        )
    else:
        bm = build_model(args)
        prob = StationaryProblem(
            bm["model"],
            arr["mu"],
            arr["sd"],
            arr["y"],
            setup["sigma"],
            setup["p_theta"],
            bm["x_op"],
        )
    t0 = time.time()
    w_init = None
    if args.init_at == "map":
        w_init = np.zeros(arr["center"].size)
    elif args.init_at == "truth":
        w_init = np.linalg.lstsq(arr["chol"], arr["truth"] - arr["center"], rcond=None)[0]
    res = run_nuts(
        prob,
        arr["center"],
        arr["chol"],
        args.warmup,
        args.draws,
        seed=1000 * args.seed + 10 * args.dataset + args.chain,
        max_tree_depth=args.max_tree_depth,
        progress_every=args.progress_every,
        full_mass=args.full_mass,
        w_init=w_init,
    )
    secs = time.time() - t0
    tdraws = functional_draws(
        res["params"],
        setup["p_theta"],
        setup["n_regions"],
        {n: f.evaluate for n, f in targets().items()},
    )
    np.savez(cpath, params=res["params"], **{f"t_{n}": v for n, v in tdraws.items()})
    steps = np.asarray(res["grad_evals_per_iter"])
    meta = {k: v for k, v in res.items() if k not in ("params", "w")}
    meta["solver_retries"] = int(getattr(prob, "n_solver_retry", 0))
    import hashlib

    here = Path(__file__).resolve()
    meta["code_sha256"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (here, here.parents[1] / "evaluation" / "posterior_mcmc.py")
    }
    meta["start_rule"] = (
        ("fixed:" + args.init_at)
        if args.init_at != "dispersed"
        else ("typical-set (v2, 2026-11-28)")
    )
    meta["args"] = {k: str(v) for k, v in vars(args).items()}
    meta["two_stable_fixed_points"] = int(getattr(prob, "n_two_stable", 0))
    meta["outside_support_evals"] = int(prob.n_outside)
    meta.update(
        seconds=secs,
        seconds_per_grad=secs / max(int(steps.sum()), 1),
        mean_grads_per_iter_sampling=float(steps[args.warmup :].mean()),
        max_tree_depth=args.max_tree_depth,
        full_mass=bool(args.full_mass),
    )
    (ddir / f"chain_{args.chain}.json").write_text(json.dumps(meta))
    print(
        f"chain {args.chain}: {secs / 60:.1f} min, {steps[args.warmup :].mean():.1f} gradient "
        f"evaluations per draw, step size {res['step_size']:.3g}, "
        f"{len(res['divergent_draw_indices'])} divergent draws",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
