"""Summarise posterior-validation chains: MCMC against the test's Gaussian answer.

No convergence decision rule was fixed in advance, so this script reports the quantities and applies no verdict. Every dataset is reported;
none is dropped for failing the convergence standard.

Per dataset and target:
* kappa_MCMC = Var_post(g) / c'Sigma c (c = gradient of g at theta_op, the test's prior
  variance), with a 95% Monte Carlo interval (the SE of a variance, from the ESS of the
  squared centred draws), and the same over the Monte Carlo prior variance of g;
* its ratio to kappa_Laplace at theta_op (primary), theta_true and the MAP;
* R-hat, bulk ESS, and divergences split into those in iterations that touched the
  stability boundary (the truncation at work) and the rest;
* whether the MCMC 50%/90% central intervals, and the Laplace ones (g(MAP) +- z SD), contain
  g(theta_true).
A dataset that does not meet the convergence standard is "unresolved": a chain that does not
mix shows the geometry is hard, not what kappa is. Unresolved datasets are reported in their
own category, with best- and worst-case readings (counted as agreeing / disagreeing), never
as evidence about the approximation. Per chain: start rule and code hash (chains of one
pilot dataset may differ; the main study must not), and the chain's own target means, so
chains started at the MAP and at the truth can be compared with the dispersed ones.
``--mode linear`` datasets instead report the sampler check: whitened variances and means
against the exact Gaussian posterior.

    python -m cmc_inverse.scripts.analyse_posterior_validation \\
        --root outputs/postval_pilot_20261128
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

PRIMARY = ("log_gain_ratio", "log_effective_drive_ratio")
KAPPA_STAR = 0.05
Z50, Z90 = 0.6744897501960817, 1.6448536269514722


def _chains(ddir: Path) -> tuple[list[dict[str, np.ndarray]], list[dict[str, Any]]]:
    arrs, metas = [], []
    for f in sorted(ddir.glob("chain_*.npz")):
        arrs.append(dict(np.load(f)))
        meta = json.loads(f.with_suffix(".json").read_text())
        meta["_file"] = f.stem
        metas.append(meta)
    return arrs, metas


def _diag(draws: np.ndarray) -> dict[str, float]:
    """draws [chains, n]: R-hat, bulk ESS, and the MC SE of the variance."""
    import arviz as az

    if float(draws.var()) == 0.0:
        return {"ess_bulk": 0.0, "rhat": float("nan"), "var": 0.0, "var_se": float("nan")}
    out = {"ess_bulk": float(az.ess(draws, method="bulk"))}
    out["rhat"] = float(az.rhat(draws)) if draws.shape[0] > 1 else float("nan")
    sq = (draws - draws.mean()) ** 2
    ess_sq = float(az.ess(sq, method="mean"))
    out["var"] = float(draws.var())
    out["var_se"] = float(sq.std() / np.sqrt(max(ess_sq, 1.0)))
    return out


def dataset_summary(ddir: Path) -> dict[str, Any]:
    from cmc_inverse.evaluation.posterior_mcmc import laplace_factor

    setup = json.loads((ddir / "setup.json").read_text())
    arr = np.load(ddir / "setup.npz")
    chains, metas = _chains(ddir)
    rec: dict[str, Any] = {k: setup[k] for k in ("seed", "dataset", "snr", "mode")}
    rec["n_chains"] = len(chains)
    if not chains:
        rec["status"] = "no chains"
        return rec
    n_draws = [m["n_draws"] for m in metas]
    div_total, div_boundary = 0, 0
    for m in metas:
        out_it = np.asarray(m["outside_evals_per_iter"])
        for i in m["divergent_draw_indices"]:
            div_total += 1
            div_boundary += int(out_it[m["n_warmup"] + i] > 0)
    rec.update(
        draws_per_chain=n_draws,
        divergent=div_total,
        divergent_boundary=div_boundary,
        divergent_nonboundary_frac=(div_total - div_boundary) / float(sum(n_draws)),
        grads_per_draw=[m["mean_grads_per_iter_sampling"] for m in metas],
        minutes_per_chain=[m["seconds"] / 60.0 for m in metas],
        seconds_per_grad=[m["seconds_per_grad"] for m in metas],
        solver_retries=[m.get("solver_retries", 0) for m in metas],
    )
    n_min = min(n_draws)
    params = np.stack([c["params"][:n_min] for c in chains])  # [chains, n, d]
    # a chain whose step size collapsed repeats one draw; it is a failure, not a sample
    distinct = [int(len(np.unique(c["params"][:, 0]))) for c in chains]
    rec["distinct_draws_per_chain"] = distinct
    rec["stuck_chains"] = int(sum(n < 0.1 * m for n, m in zip(distinct, n_draws)))

    if setup["mode"] == "linear":
        cov, _, v, k = laplace_factor(arr["jac"], arr["sd"], setup["sigma"])
        w = ((params - arr["center"]) / arr["sd"]) @ v / np.sqrt(k)
        wv, wm = w.reshape(-1, w.shape[-1]).var(0), w.reshape(-1, w.shape[-1]).mean(0)
        rec["sampler_check"] = {
            "whitened_var_median": float(np.median(wv)),
            "whitened_var_p01_p99": [float(np.percentile(wv, 1)), float(np.percentile(wv, 99))],
            "whitened_abs_mean_max": float(np.abs(wm).max()),
        }
        return rec

    targets: dict[str, np.ndarray] = {
        n[2:]: np.stack([c[n][:n_min] for c in chains]) for n in chains[0] if n.startswith("t_")
    }
    for n in [k for k in arr.files if k.startswith("control_")]:
        targets[n] = params @ arr[n]
    rows: dict[str, Any] = {}
    ok = True
    for name, dr in targets.items():
        dg = _diag(dr)
        if name.startswith("control_"):
            denom = float(np.sum((arr[name] * arr["sd"]) ** 2))
            k_op = setup["kappa_controls_op"][name[len("control_") :]]
            row: dict[str, Any] = {"kappa_laplace_op": k_op}
        else:
            denom = setup["prior_var_linear_op"][name]
            g_true = setup["targets_true"][name]
            row = {
                "kappa_laplace_op": setup["kappa_laplace_op"][name],
                "kappa_laplace_true": setup["kappa_laplace_true"][name],
                "kappa_laplace_map": setup["kappa_laplace_map"][name],
                "kappa_mcmc_over_mc_prior": dg["var"] / setup["prior_var_mc"][name],
            }
            flat = dr.reshape(-1)
            g_map, sd_map = setup["targets_map"][name], setup["laplace_sd_map"][name]
            for lab, q, z in (("50", 0.25, Z50), ("90", 0.05, Z90)):
                lo, hi = np.quantile(flat, [q, 1.0 - q])
                row[f"mcmc_covers_{lab}"] = bool(lo <= g_true <= hi)
                row[f"laplace_covers_{lab}"] = bool(abs(g_true - g_map) <= z * sd_map)
        kap = dg["var"] / denom
        kse = dg["var_se"] / denom
        row.update(
            kappa_mcmc=kap,
            kappa_mcmc_ci95=[kap - 1.96 * kse, kap + 1.96 * kse],
            rhat=dg["rhat"],
            ess_bulk=dg["ess_bulk"],
        )
        for ref in ("op", "true", "map"):
            if f"kappa_laplace_{ref}" in row:
                row[f"ratio_{ref}"] = kap / row[f"kappa_laplace_{ref}"]
        row["verdict_agrees_op"] = bool(
            (kap <= KAPPA_STAR) == (row["kappa_laplace_op"] <= KAPPA_STAR)
        )
        row["mcmc_identifies_laplace_not"] = bool(
            row["kappa_mcmc_ci95"][1] <= KAPPA_STAR < row["kappa_laplace_op"]
        )
        ok &= bool((np.isnan(dg["rhat"]) or dg["rhat"] <= 1.01) and dg["ess_bulk"] >= 400)
        rows[name] = row
    rec["targets"] = rows
    rec["meets_convergence_standard"] = bool(
        ok
        and rec["divergent_nonboundary_frac"] <= 0.01
        and len(chains) >= 4
        and rec["stuck_chains"] == 0
    )
    rec["status"] = "converged" if rec["meets_convergence_standard"] else "unresolved"
    rec["chains"] = [
        {
            "file": m["_file"],
            "start_rule": m.get("start_rule", "unbounded dispersed (v1)"),
            "init_scale_used": m.get("init_scale_used"),
            "init_drop": m.get("init_drop_log_density"),
            "code_sha256": m.get("code_sha256"),
            "step_size": m["step_size"],
            "grads_per_draw": m["mean_grads_per_iter_sampling"],
            "distinct_draws": distinct[k],
            # NUTS with max depth D uses at most 2^D - 1 leapfrog steps; at the cap it explores
            # poorly even without divergences
            "frac_at_depth_cap_sampling": float(
                np.mean(
                    np.asarray(m["grad_evals_per_iter"])[m["n_warmup"] :]
                    >= 2 ** int(m.get("max_tree_depth", 10)) - 1
                )
            ),
            **{f"mean_{t}": float(targets[t][k].mean()) for t in PRIMARY if t in targets},
            **{f"sd_{t}": float(targets[t][k].std()) for t in PRIMARY if t in targets},
        }
        for k, m in enumerate(metas)
    ]
    return rec


def _boot_median(x: np.ndarray, rng: np.random.Generator) -> list[float]:
    if x.size < 2:
        return [float("nan"), float("nan")]
    b = [np.median(rng.choice(x, x.size)) for _ in range(5000)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args(argv)
    recs = [
        dataset_summary(d)
        for d in sorted(args.root.glob("seed*_snr*_ds*_*"))
        if (d / "setup.json").exists()
    ]
    (args.root / "summary_datasets.json").write_text(json.dumps(recs, indent=1))
    rng = np.random.default_rng(20261128)
    lines = [
        "# Posterior validation summary (no decision rule fixed in advance; no verdict applied)",
        "",
    ]
    for r in recs:
        head = (
            f"seed {r['seed']} snr {r['snr']} ds {r['dataset']} {r['mode']}: "
            f"{r['n_chains']} chains"
        )
        if "grads_per_draw" in r:
            head += (
                f", {np.mean(r['grads_per_draw']):.1f} gradients/draw, "
                f"{np.mean(r['minutes_per_chain']):.1f} min/chain, divergent "
                f"{r['divergent']} ({r['divergent_boundary']} at the boundary), "
                f"stuck chains {r.get('stuck_chains', 0)}"
            )
        lines.append(head)
        if "sampler_check" in r:
            lines.append(f"  sampler check: {r['sampler_check']}")
        if r.get("status") == "unresolved":
            lines.append("  UNRESOLVED: the kappa values below are not posterior estimates")
        for n, t in r.get("targets", {}).items():
            lines.append(
                f"  {n:40s} kMCMC {t['kappa_mcmc']:.4f} [{t['kappa_mcmc_ci95'][0]:.4f}, "
                f"{t['kappa_mcmc_ci95'][1]:.4f}]  kLap op {t['kappa_laplace_op']:.4f}  "
                f"ratio op {t['ratio_op']:.3f}  R-hat {t['rhat']:.3f}  ESS {t['ess_bulk']:.0f}"
            )
        if "meets_convergence_standard" in r:
            lines.append(f"  status: {r['status']}")
            for ch in r["chains"]:
                lines.append(
                    f"    {ch['file']}: {ch['start_rule']} (scale {ch['init_scale_used']}), "
                    f"step {ch['step_size']:.3g}, {ch['grads_per_draw']:.0f} grads/draw, "
                    f"{100 * ch['frac_at_depth_cap_sampling']:.0f}% at depth cap, "
                    f"{ch['distinct_draws']} distinct; gain mean "
                    f"{ch.get('mean_log_gain_ratio', float('nan')):.4f} sd "
                    f"{ch.get('sd_log_gain_ratio', float('nan')):.4f}; drive mean "
                    f"{ch.get('mean_log_effective_drive_ratio', float('nan')):.4f} sd "
                    f"{ch.get('sd_log_effective_drive_ratio', float('nan')):.4f}"
                )
    full = [r for r in recs if r.get("mode") == "full" and "targets" in r]
    for snr in sorted({r["snr"] for r in full}):
        allsub = [r for r in full if r["snr"] == snr]
        sub = [r for r in allsub if r["status"] == "converged"]
        n_unres = len(allsub) - len(sub)
        lines += [
            "",
            f"## SNR {snr:g}: {len(allsub)} datasets, {len(sub)} converged, "
            f"{n_unres} unresolved (statistics below use converged datasets only)",
        ]
        for t in PRIMARY:
            agree = sum(r["targets"][t]["verdict_agrees_op"] for r in sub)
            lines.append(
                f"  {t}: kappa* verdict agrees in {agree}/{len(sub)} converged; "
                f"best case {agree + n_unres}/{len(allsub)}, worst case "
                f"{agree}/{len(allsub)}"
            )
        if not sub:
            continue
        for t in PRIMARY:
            rat = np.array([r["targets"][t]["ratio_op"] for r in sub])
            cov90 = np.array([r["targets"][t]["laplace_covers_90"] for r in sub], dtype=float)
            ev = sum(r["targets"][t]["mcmc_identifies_laplace_not"] for r in sub)
            lines.append(
                f"  {t}: median kMCMC/kLap(op) {np.median(rat):.3f} "
                f"(95% bootstrap {_boot_median(rat, rng)}); Laplace 90% coverage "
                f"{cov90.mean():.2f}; MCMC identifies where Laplace does not: {ev}"
            )
    (args.root / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
