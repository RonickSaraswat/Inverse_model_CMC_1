"""How far is the stationary model from linear over the Laplace posterior's width?

Saves, as an artefact, the curvature diagnostics first printed during the posterior-
validation pilot (2026-11-28; ``paper/PLAN_POSTERIOR_VALIDATION_20261128.md`` §9), so that
the numbers quoted from them can be checked:

1. At each operating point theta_op (noise-free data, SNR 40 sigma): for random steps d of
   whitened length t (Laplace square root at theta_op), the actual data misfit
   ||f(theta_op + d) - f(theta_op)||^2 over the linear prediction ||J d||^2. 1 means linear.
2. At the seed-11 pilot dataset's MAP (setup of ``--setup-dir``): the drop in log density
   along whitened direction j at step t, against the Gaussian prediction t^2/2, and the
   norm of the nonlinear part of the prediction change in units of sigma.

    python -m cmc_inverse.scripts.probe_posterior_curvature \\
        --setup-dir outputs/postval_pilot_v2_20261128/seed011_snr40_ds000_full \\
        --out outputs/posterior_curvature_20261128.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    import torch

    from cmc_inverse.evaluation.posterior_mcmc import StationaryProblem, laplace_factor
    from cmc_inverse.scripts.run_posterior_validation import build_model, parse_args

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seeds", default="11,30,161")
    ap.add_argument("--setup-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    out: dict = {"operating_points": {}, "pilot_map": {}}

    for seed in [s.strip() for s in args.seeds.split(",")]:
        b = build_model(
            parse_args(["--seed", seed, "--dataset", "0", "--snr", "40", "--out", "unused"])
        )
        mu, sd, sig = b["mu"], b["sd"], b["sigma"]
        p = StationaryProblem(b["model"], mu, sd, np.zeros(1), sig, b["p_theta"], b["x_op"])
        f0, jac = p.jacobian(mu)
        _, root, _, _ = laplace_factor(jac, sd, sig)
        rng = np.random.default_rng(0)
        rows = {}
        for t in (0.1, 0.5, 1.0):
            rr = []
            for _ in range(8):
                u = rng.standard_normal(mu.size)
                u /= np.linalg.norm(u)
                d = root @ (t * u)
                with torch.no_grad():
                    ft = p.predict(torch.as_tensor(mu + d)).numpy()
                rr.append(float(np.sum((ft - f0) ** 2) / np.sum((jac @ d) ** 2)))
            rows[str(t)] = {
                "ratios": rr,
                "median": float(np.median(rr)),
                "min": float(min(rr)),
                "max": float(max(rr)),
            }
        out["operating_points"][seed] = {
            "abscissa_per_ms": p._abscissa(mu[: b["p_theta"]], p._x_warm),
            "actual_over_linear_misfit": rows,
        }
        print(
            seed,
            {t: round(v["median"], 3) for t, v in rows.items()},
            "max",
            {t: round(v["max"], 2) for t, v in rows.items()},
            flush=True,
        )

    setup = json.loads((args.setup_dir / "setup.json").read_text())
    arr = np.load(args.setup_dir / "setup.npz")
    b = build_model(
        parse_args(
            [
                "--seed",
                str(setup["seed"]),
                "--dataset",
                "0",
                "--snr",
                str(setup["snr"]),
                "--out",
                "unused",
            ]
        )
    )
    c, root = arr["center"], arr["chol"]
    p = StationaryProblem(
        b["model"], arr["mu"], arr["sd"], arr["y"], setup["sigma"], setup["p_theta"], b["x_op"]
    )
    f_map, j_map = p.jacobian(c)
    with torch.no_grad():
        lp0 = float(p.log_density(torch.as_tensor(c)))
    dirs = {}
    for j in (0, 1, 5, 27, 100, 150, 187):
        e = np.zeros(c.size)
        e[j] = 1.0
        steps = {}
        for t in (0.01, 0.05, 0.1, 0.5, -0.5):
            d = t * (root @ e)
            with torch.no_grad():
                ft = p.predict(torch.as_tensor(c + d)).numpy()
                drop = lp0 - float(p.log_density(torch.as_tensor(c + d)))
            lin = j_map @ d
            steps[str(t)] = {
                "drop_log_density": drop,
                "gaussian_drop": t * t / 2.0,
                "linear_change_over_sigma": float(np.linalg.norm(lin) / setup["sigma"]),
                "nonlinear_part_over_sigma": float(
                    np.linalg.norm(ft - f_map - lin) / setup["sigma"]
                ),
            }
        dirs[str(j)] = steps
        print(
            "direction",
            j,
            {t: round(v["drop_log_density"], 3) for t, v in steps.items()},
            flush=True,
        )
    out["pilot_map"] = {
        "setup_dir": str(args.setup_dir),
        "abscissa_truth_per_ms": p._abscissa(
            arr["truth"][: setup["p_theta"]],
            p._solve(arr["truth"][: setup["p_theta"]], b["x_op"], "lm"),
        ),
        "directions": dirs,
    }
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
