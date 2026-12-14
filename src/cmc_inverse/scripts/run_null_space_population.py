"""Flat directions at every valid parameter set, not just three.

The null-space probe (outputs/null_space_probe_20261128) counted the directions
of the prior-rescaled sensitivity matrix J W that have no local effect on the spectrum, at
seeds 203, 11 and 30 only. This script repeats the counting part of that probe at every
parameter set the paper analyses (the 168 with status "ok" in the stationary-test records),
so the abstract can report a range over all of them.

For each parameter set it rebuilds J W exactly as the probe does (and as
run_stationary_test.run_seed does), checks sigma, the error budget and the number of
well-measured directions against the saved stationary-test record, and writes:

* n_exact_null: singular values at most 1e-14 of the largest;
* n_below_eps: singular values at most the error budget (8.14e-13 ||J W||_F);
* n_zero_columns: parameters whose column of J W is at most the error budget;
* per target, the share of prior variance in the exact null space and below the budget,
  and the factor by which the SNR would have to rise for the data-only variance ratio to
  reach 0.05 with those directions removed from the target.

The nonlinear check (moving the full model along the flattest directions) is not repeated;
it was done at the three probe seeds.

Run from cmc_inverse/:
    python -m cmc_inverse.scripts.run_null_space_population \
        --out outputs/null_space_population_20261207

It resumes: parameter sets already written are skipped. --shard i/n splits the work across
terminals. The summary is rewritten at the end of every run from all records present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

EXACT_NULL_REL = 1e-14
EPS_RELATIVE = 8.14e-13
KAPPA_STAR = 0.05
DEFAULT_RECORDS = Path("outputs/stationary_test_a3_eps10xtotal_r10_20261124")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--records",
        type=Path,
        default=DEFAULT_RECORDS,
        help="stationary-test records; their status-ok seeds are the population",
    )
    p.add_argument("--seeds", default="", help="comma-separated seeds (default: all status-ok)")
    p.add_argument("--self-gain", type=float, default=1.6875)
    p.add_argument("--shard", default="1/1", help="i/n: run every n-th seed starting at i")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def build(seed: int, self_gain: float) -> dict[str, Any]:
    """The prior-rescaled sensitivity matrix J W, as in the null-space probe."""
    import torch

    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_admissible_population as pop
    from cmc_inverse.scripts import run_stationary_csd_probe as probe
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    pop.SELF_GAIN = float(self_gain)  # read at call time inside _operating_point
    set_self_connection_box_floor(0.1)  # as run_stationary_test.main does
    pargs = probe.parse_args(
        [
            "--certificate",
            "data/derived/channel_certificate_20260804/channel_certificate.json",
            "--matched-leadfield",
            "data/derived/matched_leadfield_20260804",
            "--jacobian-manifest",
            "data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json",
            "--background-drive",
            "0.5",
            "--out",
            "unused",
        ]
    )
    op = probe._operating_point(pargs, seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta_rc = np.asarray(op["theta_raw"], dtype=np.float64)
    theta = theta_rc.reshape(-1)
    x = m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    z = np.zeros(m.noise.size)
    diag = m.iu[0] == m.iu[1]
    auto = np.zeros(2 * len(m.freqs) * len(m.iu[0]), dtype=bool)
    auto[: len(m.freqs) * len(m.iu[0])] = np.tile(diag, len(m.freqs))
    y0 = m.predict(theta, z)
    z2 = z.copy()
    z2[-1] = np.log(2.0)
    neural = m.predict(theta, z2) - y0
    noise = y0 - neural
    z[-1] = np.log(10.0 * noise[auto].mean() / neural[auto].mean())  # neural-to-noise 10
    xt = torch.as_tensor(x)
    th0 = torch.as_tensor(theta, dtype=torch.float64)
    u0 = torch.zeros(m.r, dtype=torch.float64)
    a0_inv = torch.linalg.inv(torch.func.jacrev(m.f, argnums=0)(xt, u0, th0)).detach()
    p_theta = th0.numel()

    def fn(params: torch.Tensor) -> torch.Tensor:
        return m.vector(m._csd(xt, a0_inv, params[:p_theta], params[p_theta:]))

    params = torch.cat([th0, torch.as_tensor(z, dtype=torch.float64)])
    y = fn(params).detach().numpy()
    jac = torch.func.jacfwd(fn)(params).detach().numpy()
    sd_theta = 1.0 / np.sqrt(local_theta_prior_precision_diag(m.r))
    _, sd_noise = m.noise.prior()
    sd = np.concatenate([sd_theta, sd_noise])
    jw = jac * sd[None, :]
    return {
        "m": m,
        "theta_rc": theta_rc,
        "n_noise": int(z.size),
        "jw": jw,
        "sd": sd,
        "eps": EPS_RELATIVE * float(np.linalg.norm(jw, "fro")),
        "sigma": float(np.sqrt(np.mean((y - y.mean()) ** 2))) / 40.0,
    }


def snr_factor(w: np.ndarray, s: np.ndarray, sigma: float) -> float:
    """SNR multiplier at which the data-only variance ratio of w reaches KAPPA_STAR."""
    g = float(np.sum(w**2 / s**2)) * sigma**2 / float(w @ w)
    return float(np.sqrt(g / (1.0 / KAPPA_STAR - 1.0)))


def analyse(seed: int, self_gain: float, saved: dict[str, Any] | None) -> dict[str, Any]:
    from cmc_inverse.evaluation.estimable_directions import PARAM_NAMES
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    b = build(seed, self_gain)
    jw, sd, eps, sigma = b["jw"], b["sd"], b["eps"], b["sigma"]
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    exact = s <= EXACT_NULL_REL * s[0]
    below = s <= eps
    labels = [f"r{i}:{n}" for i in range(b["m"].r) for n in PARAM_NAMES]
    labels += [f"noise{k}" for k in range(b["n_noise"])]
    zero_cols = [labels[k] for k in np.where(np.linalg.norm(jw, axis=0) <= eps)[0]]
    n_well = int((1.0 / (1.0 + (s / sigma) ** 2) <= KAPPA_STAR).sum())
    rec: dict[str, Any] = {
        "seed": seed,
        "self_gain": self_gain,
        "status": "ok",
        "n_directions": int(s.size),
        "sigma": sigma,
        "eps": eps,
        "n_well_measured": n_well,
        "n_exact_null": int(exact.sum()),
        "n_below_eps": int(below.sum()),
        "n_zero_columns": len(zero_cols),
        "zero_columns": zero_cols,
        "targets": {},
    }
    if saved is not None:  # agreement with the saved stationary-test record
        rec["check"] = {
            "sigma_rel_diff": abs(sigma / saved["sigma"] - 1.0),
            "eps_rel_diff": abs(eps / saved["eps"] - 1.0),
            "n_well_measured_saved": int(saved["n_well_measured"]),
        }
    for name, func in EI_ESTIMANDS.items():
        grad = np.asarray(func.raw_gradient(b["theta_rc"]), dtype=np.float64).reshape(-1)
        w = vt @ (np.concatenate([grad, np.zeros(b["n_noise"])]) * sd)
        nu = float(w @ w)
        rec["targets"][name] = {
            "frac_exact_null": float(np.sum(w[exact] ** 2) / nu),
            "frac_below_eps": float(np.sum(w[below] ** 2) / nu),
            "snr_factor_without_exact_null": snr_factor(w[~exact], s[~exact], sigma),
            "snr_factor_without_below_eps": snr_factor(w[~below], s[~below], sigma),
        }
    return rec


def summarise(out: Path) -> dict[str, Any]:
    recs = [json.loads(f.read_text()) for f in sorted((out / "seeds").glob("seed_*.json"))]
    ok = [r for r in recs if r.get("status") == "ok"]

    def stats(v: list[float]) -> dict[str, float]:
        a = np.asarray(v, dtype=np.float64)
        return {
            "min": float(a.min()),
            "p05": float(np.percentile(a, 5)),
            "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)),
            "max": float(a.max()),
        }

    summ: dict[str, Any] = {
        "n_records": len(recs),
        "n_ok": len(ok),
        "failed": [r["seed"] for r in recs if r.get("status") != "ok"],
    }
    if not ok:
        return summ
    for k in ("n_exact_null", "n_below_eps", "n_zero_columns", "n_well_measured"):
        summ[k] = stats([r[k] for r in ok])
    checks = [r["check"] for r in ok if "check" in r]
    if checks:
        summ["check_vs_saved"] = {
            "max_sigma_rel_diff": max(c["sigma_rel_diff"] for c in checks),
            "max_eps_rel_diff": max(c["eps_rel_diff"] for c in checks),
            "n_well_measured_mismatches": [
                r["seed"]
                for r in ok
                if "check" in r and r["n_well_measured"] != r["check"]["n_well_measured_saved"]
            ],
        }
    summ["targets"] = {
        name: {
            field: stats([r["targets"][name][field] for r in ok])
            for field in ok[0]["targets"][name]
        }
        for name in ok[0]["targets"]
    }
    return summ


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    (args.out / "seeds").mkdir(parents=True, exist_ok=True)
    saved = {}
    for f in sorted((args.records / "seeds").glob("seed_*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "ok":
            saved[int(r["seed"])] = r
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else sorted(saved)
    i, n = (int(x) for x in args.shard.split("/"))
    seeds = seeds[i - 1 :: n]
    script = Path(__file__).read_bytes()
    (args.out / f"manifest_shard{i}of{n}.json").write_text(
        json.dumps(
            {
                "script": "cmc_inverse/scripts/run_null_space_population.py",
                "script_sha256": hashlib.sha256(script).hexdigest(),
                "args": {k: str(v) for k, v in vars(args).items()},
                "seeds": seeds,
                "exact_null_rel": EXACT_NULL_REL,
                "eps_relative": EPS_RELATIVE,
                "kappa_star": KAPPA_STAR,
                "neural_to_noise": 10,
                "snr": 40,
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=1,
        )
    )
    for seed in seeds:
        path = args.out / "seeds" / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        t0 = time.time()
        try:
            rec = analyse(seed, args.self_gain, saved.get(seed))
        except RuntimeError as exc:
            rec = {"seed": seed, "status": f"failed: {exc}"[:300]}
        rec["seconds"] = time.time() - t0
        path.write_text(json.dumps(rec, indent=1))
        if rec["status"] != "ok":
            print(f"seed {seed}: {rec['status']}", flush=True)
            continue
        g = rec["targets"]["log_gain_ratio"]
        print(
            f"seed {seed}: exact null {rec['n_exact_null']}, below budget "
            f"{rec['n_below_eps']}, no-effect params {rec['n_zero_columns']}, gain share "
            f"{100 * g['frac_exact_null']:.1f}%, sigma diff "
            f"{rec.get('check', {}).get('sigma_rel_diff', float('nan')):.1e}, "
            f"{rec['seconds']:.0f} s",
            flush=True,
        )
    summ = summarise(args.out)
    (args.out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"summary: {summ['n_ok']} parameter sets", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
