"""Is the resting null a property of EEG, or of saturated operating points?

At most admissible operating points the inhibitory populations fire at the ceiling
of the Jansen-Rit sigmoid (5 s^-1), where their local gain is near zero. A
saturated population cannot pass a change in its own parameters on to the EEG,
so part of the paper's resting null could come from where the operating points
sit rather than from what the cross-spectrum can see. The node-averaged
estimands cannot separate the two, because each average mixes saturated and
responsive nodes.

This script computes, at every admissible, decidable draw of the population run,

* the node-averaged certificate exactly as ``run_admissible_population`` does
  (it must reproduce the stored values: the reproduction error is recorded);
* the same lower bound for each E/I ratio at each node separately (gradient of
  that node's log-ratio only, not divided by the number of nodes);
* each population's time-averaged sigmoid gain relative to its maximum,
  g = mean_t S'(v(t)) / S'(v0), after a 25% burn-in, on the noise-free resting
  trajectory (and, for comparison with the earlier check, the rate implied by the
  mean membrane potential).

Pre-declared before the population run (see DESIGN.md in the output folder):
a population is saturated if g < 0.1 (about 4.87 s^-1 or 0.13 s^-1). The primary
test is the per-node self-inhibition ratio log(g_ii/g_ee) at nodes where the
superficial pair (E_s and I_s) is not saturated.

It also saves, per draw, the R factors of the QR decompositions of J64 and of
J32 - J64 (152 x 152 each). Any diagonal prior W gives the singular values of
J W from R W and the Jacobian error from R_diff W, so later prior-sensitivity
curves need no new Jacobians.

One file per draw; rerunning skips finished draws and ``--max-new`` stops a session
cleanly. A run refuses to continue into a folder whose manifest records different
code or settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

POPS = ("E_s", "I_s", "E_g", "I_g", "E_d", "I_d")
PAIRS = {"superficial": (0, 1), "deep": (4, 5)}
SATURATED_GAIN = 0.1  # pre-declared: relative sigmoid gain below this is saturated
DECIDABLE_FRACTION = 0.10  # the population run's cut-off, unchanged
SCRIPTS = ("run_per_node_saturation.py", "run_admissible_population.py", "run_evoked_design.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
    # identical to run_admissible_population's defaults, so the certificate matches
    p.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    p.add_argument("--n-steps", type=int, default=1000)
    p.add_argument("--band", default="1,45")
    p.add_argument("--background-drive", type=float, default=0.5)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def node_gradients(theta2d: np.ndarray) -> dict[str, np.ndarray]:
    """Raw gradient of each E/I ratio at each node alone, keyed 'name@r<node>'.

    ``raw_gradient`` returns the node average, sum_r grad_r / R, with each node's
    terms confined to that node's slots, so node r's own gradient is R times the
    average restricted to its slots.
    """
    from cmc_inverse.cmc.node_torch import N_PARAMS
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    r_all = theta2d.shape[0]
    out: dict[str, np.ndarray] = {}
    for name, func in EI_ESTIMANDS.items():
        if name.startswith("log_tau"):
            continue
        avg = func.raw_gradient(theta2d)
        for r in range(r_all):
            g = np.zeros_like(avg)
            sl = slice(r * N_PARAMS, (r + 1) * N_PARAMS)
            g[sl] = avg[sl] * r_all
            out[f"{name}@r{r}"] = g
    return out


def population_gains(args: argparse.Namespace, seed: int, theta_raw: np.ndarray) -> dict[str, Any]:
    """Time-averaged relative sigmoid gain and rate-of-mean-voltage, per node and population."""
    import torch

    from cmc_inverse.cmc.node_torch import (
        _R_MAX,
        _RHO,
        N_PARAMS,
        constrain_params,
        sigmoid_cmc,
    )
    from cmc_inverse.scripts.run_evoked_design import model_at, operating_point

    op = operating_point(args, seed)
    if not np.array_equal(op["theta_raw"], theta_raw):
        raise RuntimeError("draw differs from the one the Jacobian was computed at")
    model = model_at(op, torch.float64)
    s = op["sample"]
    dt = torch.float64
    model.simulator.stimulus = None
    with torch.no_grad():
        params = constrain_params(torch.as_tensor(theta_raw, dtype=dt).reshape(-1, N_PARAMS))
        traj = model.simulator(
            s.trajectory[0].to(dt).unsqueeze(0),
            params.unsqueeze(0),
            s.g_ff.to(dt).unsqueeze(0),
            s.g_fb.to(dt).unsqueeze(0),
            n_steps=int(args.n_steps),
            distances=s.distances.to(dt) if model.use_delays else None,
        )
        v = traj[0, int(0.25 * traj.shape[1]) :, :, :6]  # [T, R, 6]
        rate = sigmoid_cmc(v)
        slope = _RHO * rate * (1.0 - rate / _R_MAX)
        slope_max = _RHO * _R_MAX / 4.0  # S'(v0)
        gain = (slope.mean(dim=0) / slope_max).numpy()
        rate_of_mean = (sigmoid_cmc(v.mean(dim=0)) * 1000.0).numpy()
    return {
        "gain": gain.tolist(),
        "rate_of_mean_hz": rate_of_mean.tolist(),
        "clamped": bool(traj.abs().max() >= 499.0),
    }


def r_factors(jd: dict[str, Any]) -> dict[str, np.ndarray]:
    """R of QR(J64) and of QR(J32 - J64): enough for any diagonal prior later."""
    return {
        "R64": np.asarray(np.linalg.qr(jd["j64"], mode="r")),
        "Rdiff": np.asarray(np.linalg.qr(jd["j32"] - jd["j64"], mode="r")),
    }


def factor_check(
    jd: dict[str, Any], fac: dict[str, np.ndarray], root: np.ndarray
) -> dict[str, float]:
    """The saved factors must reproduce the singular values and the Jacobian error."""
    s_j = np.linalg.svd(jd["j64"] * root[None, :], compute_uv=False)
    s_r = np.linalg.svd(fac["R64"] * root[None, :], compute_uv=False)
    e_j = np.linalg.norm((jd["j32"] - jd["j64"]) * root[None, :], 2)
    e_r = np.linalg.norm(fac["Rdiff"] * root[None, :], 2)
    return {
        "max_abs_sv_diff_over_smax": float(np.max(np.abs(s_j - s_r)) / s_j[0]),
        "eps_rel_diff": float(abs(e_j - e_r) / e_j),
    }


def run_draw(args: argparse.Namespace, seed: int, factor_dir: Path) -> dict[str, Any]:
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.scripts import run_admissible_population as pop

    stored = json.loads((args.population / "seeds" / f"seed_{seed:05d}.json").read_text())
    jd = pop.jacobians_at_seed(args, seed)
    theta, n_regions = jd["theta_raw"], jd["n_regions"]
    base = pop.certificate_from_jacobians(jd, float(args.kappa_star))
    stored_rows = stored["certificate"]["rows"]
    repro = max(
        abs(base["rows"][n]["kappa_lower"] - stored_rows[n]["kappa_lower"]) for n in base["rows"]
    )
    per_node = pop.certificate_from_jacobians(
        jd, float(args.kappa_star), gradients=node_gradients(theta), with_upper=True
    )
    root = 1.0 / np.sqrt(local_theta_prior_precision_diag(n_regions))
    fac = r_factors(jd)
    np.savez_compressed(
        factor_dir / f"seed_{seed:05d}.npz",
        R64=fac["R64"],
        Rdiff=fac["Rdiff"],
        root=root,
        theta_raw=theta,
        signal_std=jd["signal_std"],
        snr=40.0,
    )
    gains = population_gains(args, seed, theta)
    keep = (
        "kappa_lower",
        "kappa_target_only_bound",
        "kappa_full_prior_as_computed",
        "kappa_full_prior_upper",
        "energy_below_eps",
    )
    rows: dict[str, list[dict[str, float]]] = {}
    for key, v in per_node["rows"].items():
        name, node = key.rsplit("@r", 1)
        rows.setdefault(name, [{} for _ in range(n_regions)])[int(node)] = {
            k: float(v[k]) for k in keep
        }
    return {
        "seed": seed,
        "reproduction_max_abs_diff_vs_population": float(repro),
        "factor_check": factor_check(jd, fac, root),
        "eps": per_node["eps"],
        "eps_over_resolution_scale": per_node["eps_over_resolution_scale"],
        "decidable": bool(per_node["eps_over_resolution_scale"] < DECIDABLE_FRACTION),
        "n_identified": per_node["n_identified"],
        "sigma": per_node["sigma"],
        "node_averaged": {
            n: {
                "kappa_lower": float(v["kappa_lower"]),
                "kappa_full_prior_as_computed": float(v["kappa_full_prior_as_computed"]),
            }
            for n, v in base["rows"].items()
        },
        "per_node": rows,
        "population_gain": gains["gain"],
        "rate_of_mean_hz": gains["rate_of_mean_hz"],
        "trajectory_clamped": gains["clamped"],
    }


def _sha256(path: Path) -> str:
    from cmc_inverse.utils.config import resolve_config_path

    return hashlib.sha256(resolve_config_path(path).read_bytes()).hexdigest()


def manifest(args: argparse.Namespace) -> dict[str, Any]:
    here = Path(__file__).resolve().parent

    def git(*cmd: str) -> str:
        try:
            return subprocess.run(
                ["git", *cmd], capture_output=True, text=True, cwd=here, check=False
            ).stdout.strip()
        except OSError:
            return "unavailable"

    settings = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
        if k not in ("max_new", "out", "seeds")
    }
    return {
        "script": "run_per_node_saturation.py",
        "settings": settings,
        "script_sha256": {s: _sha256(here / s) for s in SCRIPTS},
        "git_head": git("rev-parse", "HEAD"),
        "git_status_scripts": git("status", "--short", *[str(here / s) for s in SCRIPTS]),
        "sigma": "SD of the predicted resting cross-spectrum / 40 (population convention)",
        "saturated": f"time-averaged relative sigmoid gain < {SATURATED_GAIN}",
        "decidable_cutoff": f"eps < {DECIDABLE_FRACTION} x resolution scale",
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    seed_dir, factor_dir = args.out / "seeds", args.out / "factors"
    seed_dir.mkdir(parents=True, exist_ok=True)
    factor_dir.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))

    man = manifest(args)
    mpath = args.out / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        if old["settings"] != man["settings"] or old["script_sha256"] != man["script_sha256"]:
            raise SystemExit(
                f"{mpath} records different code or settings; refusing to mix "
                "versions in one folder. Use a new --out."
            )
    else:
        man["created_utc"] = datetime.now(timezone.utc).isoformat()
        mpath.write_text(json.dumps(man, indent=1))

    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = []
        for f in sorted((args.population / "seeds").glob("seed_*.json")):
            r = json.loads(f.read_text())
            if (
                r["gate"]["admissible"]
                and r["certificate"]["eps_over_resolution_scale"] < DECIDABLE_FRACTION
            ):
                seeds.append(int(r["seed"]))
    print(f"{len(seeds)} draw(s) selected", flush=True)

    n_new = 0
    for seed in seeds:
        path = seed_dir / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        if args.max_new is not None and n_new >= int(args.max_new):
            done = len(list(seed_dir.glob("seed_*.json")))
            print(
                f"paused: {done}/{len(seeds)} draws done. Rerun the same command to continue.",
                flush=True,
            )
            summarise(args)
            return 0
        n_new += 1
        t0 = time.time()
        try:
            rec = run_draw(args, seed, factor_dir)
        except Exception as exc:  # recorded, never silently dropped
            rec = {"seed": seed, "error": f"{type(exc).__name__}: {exc}"}
        rec["seconds"] = time.time() - t0
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        if "error" in rec:
            print(f"seed {seed:>4}  ERROR {rec['error']}", flush=True)
            continue
        g = np.array(rec["population_gain"])
        si = [x["kappa_lower"] for x in rec["per_node"]["log_self_inhibition_ratio"]]
        print(
            f"seed {seed:>4}  repro {rec['reproduction_max_abs_diff_vs_population']:.1e}  "
            f"saturated pops {int((g < SATURATED_GAIN).sum())}/{g.size}  "
            f"per-node log(g_ii/g_ee) kappa>= min {min(si):.4f}  "
            f"{rec['seconds']:.0f} s",
            flush=True,
        )

    summarise(args)
    return 0


def summarise(args: argparse.Namespace) -> None:
    """The pre-declared tests (DESIGN.md), evaluated mechanically."""
    from scipy.stats import spearmanr

    recs = [json.loads(p.read_text()) for p in sorted((args.out / "seeds").glob("seed_*.json"))]
    ok = [r for r in recs if "error" not in r and r["decidable"]]
    if not ok:
        return
    ks = float(args.kappa_star)
    names = list(ok[0]["per_node"])
    out: dict[str, Any] = {}
    for name in names:
        res: dict[str, Any] = {}
        for pair, (e, i) in PAIRS.items():
            clean: list[float] = []
            sat: list[float] = []
            for r in ok:
                g = np.array(r["population_gain"])
                for node, row in enumerate(r["per_node"][name]):
                    (
                        clean
                        if (g[node, e] >= SATURATED_GAIN and g[node, i] >= SATURATED_GAIN)
                        else sat
                    ).append(row["kappa_lower"])
            res[pair] = {
                "n_clean": len(clean),
                "n_saturated": len(sat),
                "clean_median": float(np.median(clean)) if clean else None,
                "clean_min": float(np.min(clean)) if clean else None,
                "clean_frac_le_kstar": float(np.mean(np.array(clean) <= ks)) if clean else None,
                "saturated_median": float(np.median(sat)) if sat else None,
            }
        k = np.array([row["kappa_lower"] for r in ok for row in r["per_node"][name]])
        gmin = np.array(
            [
                min(r["population_gain"][node][e] for e in range(6))
                for r in ok
                for node in range(len(r["per_node"][name]))
            ]
        )
        res["spearman_kappa_vs_min_gain"] = float(spearmanr(gmin, k).statistic)
        res["all_nodes"] = {
            "median": float(np.median(k)),
            "min": float(k.min()),
            "n_le_kstar": int(np.sum(k <= ks)),
            "n": int(k.size),
        }
        out[name] = res
    g_all = np.array([r["population_gain"] for r in ok])  # [draws, nodes, pops]
    sat_frac = {p: float(np.mean(g_all[:, :, i] < SATURATED_GAIN)) for i, p in enumerate(POPS)}
    primary = out["log_self_inhibition_ratio"]["superficial"]
    if primary["n_clean"] == 0:
        verdict = "undecidable: no node has an unsaturated superficial pair"
    elif primary["clean_frac_le_kstar"] >= 0.5:
        verdict = "saturation explains the null for this estimand (B)"
    elif primary["clean_median"] >= 0.9:
        verdict = "null not explained by saturation (A)"
    else:
        verdict = "partial: neither A nor B (report as such)"
    payload = {
        "meta": {
            "script": "run_per_node_saturation.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_draws": len(recs),
            "n_decidable": len(ok),
            "errors": [r["seed"] for r in recs if "error" in r],
            "max_reproduction_diff": float(
                max(r["reproduction_max_abs_diff_vs_population"] for r in ok)
            ),
            "max_factor_sv_diff_over_smax": float(
                max(r["factor_check"]["max_abs_sv_diff_over_smax"] for r in ok)
            ),
            "max_factor_eps_rel_diff": float(max(r["factor_check"]["eps_rel_diff"] for r in ok)),
            "saturated_gain_threshold": SATURATED_GAIN,
            "kappa_star": ks,
        },
        "saturated_fraction_by_population": sat_frac,
        "per_node_estimands": out,
        "primary_test": {
            "estimand": "log_self_inhibition_ratio per node",
            "clean": "E_s and I_s both unsaturated",
            **primary,
            "verdict": verdict,
        },
    }
    (args.out / "per_node_saturation.json").write_text(json.dumps(payload, indent=1))
    print(
        f"\nsummary over {len(ok)} decidable draw(s); saturated fraction "
        + ", ".join(f"{p} {v:.2f}" for p, v in sat_frac.items())
    )
    for name, res in out.items():
        s = res["superficial"]

        def f(x: float | None) -> str:
            return "  n/a " if x is None else f"{x:.4f}"

        print(
            f"  {name:40s} clean(sup) n={s['n_clean']:4d} median {f(s['clean_median'])} "
            f"frac<=k* {f(s['clean_frac_le_kstar'])} | saturated median "
            f"{f(s['saturated_median'])} | rho(min gain) "
            f"{res['spearman_kappa_vs_min_gain']:+.2f}"
        )
    print("  PRIMARY:", verdict)


if __name__ == "__main__":
    raise SystemExit(main())
