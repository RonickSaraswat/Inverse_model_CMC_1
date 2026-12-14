"""A3 summary: the error budget, term by term, and how much error each verdict tolerates.

Part 1, original (transient) observation, from the saved QR factors (seconds):
  * eps_svd, measured on the prior-rescaled R factor, as in run_error_budget_audit;
  * the QR step that produced R cannot be measured without the Jacobian, so it is bounded
    a priori: Householder QR is backward stable with ||Delta||_F <= c m n u ||J W||_F
    (Higham 2002, Thm 19.4); we report c = 1, m = 11968, n = 152;
  * eps_crit for every target, point and verdict (full prior and data only), at the
    budget the population tables use (7.70e-15 ||J W||_F), and its ratio to
    (a) that budget and (b) the a-priori QR bound.

Part 2, stationary observation: aggregates ``run_error_budget_audit`` seed files (any
number of them; the full population is a local run).

    python -m cmc_inverse.scripts.analyse_error_budget \
      --audit outputs/error_budget_a3_r10_20261123 \
      --out outputs/error_budget_a3_summary_20261123.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

KS = 0.05
U = float(np.finfo(np.float64).eps) / 2.0  # unit round-off, 1.11e-16
R = "outputs"
TARGETS = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)


def q(x: list[float]) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {"median": float(np.median(a)), "min": float(a.min()), "max": float(a.max())}


def transient(eps_rel: float, m_rows: int) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor
    from cmc_inverse.scripts.run_error_budget_audit import (
        eps_crit,
        fast_interval,
        svd_backward_error,
        verdict,
    )

    set_self_connection_box_floor(0.1)
    svd_rel: list[float] = []
    crit: list[float] = []
    per_target: dict[str, dict[str, list[float]]] = {
        t: {"full": [], "data_only": []} for t in TARGETS
    }
    tightest: list[tuple[float, int, str, str]] = []
    verdicts: dict[str, dict[str, int]] = {t: {} for t in TARGETS}
    n = 152
    qr_rel = m_rows * n * U
    qr_dir = Path(f"{R}/transient_qr_audit_a3_20261123/seeds")
    prec_dir = Path(f"{R}/jacobian_precision_rev_20261114/seeds")
    measured: list[dict[str, float]] = []
    for npz in sorted(glob.glob(f"{R}/heteroscedastic_20261114/factors/seed_*.npz")):
        seed = int(Path(npz).stem.split("_")[1])
        f = np.load(npz)
        root, theta = f["root"], f["theta_raw"]
        jw = f["R_iso"]  # pre-whitened factor (see analyse_prior_trust --factors-prewhitened)
        sigma = float(f["signal_std"]) / float(f["snr"])
        fro = float(np.linalg.norm(jw, "fro"))
        e_svd, s, vt, _ = svd_backward_error(jw)
        svd_rel.append(e_svd / fro)
        eps = eps_rel * fro
        seed_crit = float("inf")
        for t in TARGETS:
            cw = EI_ESTIMANDS[t].raw_gradient(theta) * root
            w, nu = vt @ cw, float(cw @ cw)
            b = fast_interval(w, s, sigma, eps, nu)
            for kind, key in (("full_prior", "full"), ("target_only", "data_only")):
                v = verdict(b, kind)
                verdicts[t][f"{key}:{v}"] = verdicts[t].get(f"{key}:{v}", 0) + 1
                ec = eps_crit(w, s, sigma, nu, kind, eps)
                per_target[t][key].append(ec / fro)
                crit.append(ec / fro)
                tightest.append((ec / fro, seed, t, key))
                seed_crit = min(seed_crit, ec / fro)
        qf = qr_dir / f"seed_{seed:05d}.json"
        if qf.exists():
            qa = json.loads(qf.read_text())
            ad = json.loads((prec_dir / f"seed_{seed:05d}.json").read_text())["eps_64_relative"]
            tot = ad + qa["eps_qr_rel_fro"] + e_svd / fro
            measured.append(
                {
                    "seed": seed,
                    "ad": ad,
                    "qr": qa["eps_qr_rel_fro"],
                    "svd": e_svd / fro,
                    "total": tot,
                    "crit": seed_crit,
                    "r_diff": qa["saved_R_max_abs_diff_rel"],
                }
            )
    tightest.sort()
    return {
        "eps_used_rel_fro": eps_rel,
        "eps_svd_rel_fro": q(svd_rel),
        "qr_a_priori_rel_fro": qr_rel,
        "verdicts": verdicts,
        "eps_crit_rel_fro": {t: {k: q(v) for k, v in d.items()} for t, d in per_target.items()},
        "min_eps_crit_over_used": float(min(crit) / eps_rel),
        "min_eps_crit_over_qr_bound": float(min(crit) / qr_rel),
        "n_cases": len(crit),
        "n_cases_eps_crit_below_qr_bound": int(sum(c < qr_rel for c in crit)),
        "tightest_10": [
            {"eps_crit_rel": c, "seed": s, "target": t, "kind": k} for c, s, t, k in tightest[:10]
        ],
        "measured": None
        if not measured
        else {
            "n_points": len(measured),
            "ad_rel_fro": q([x["ad"] for x in measured]),
            "qr_rel_fro": q([x["qr"] for x in measured]),
            "svd_rel_fro": q([x["svd"] for x in measured]),
            "total_rel_fro": q([x["total"] for x in measured]),
            "total_over_used": q([x["total"] / eps_rel for x in measured]),
            "n_total_above_used": int(sum(x["total"] > eps_rel for x in measured)),
            "crit_over_total": q([x["crit"] / x["total"] for x in measured]),
            "crit_over_10x_total_min": float(min(x["crit"] / (10 * x["total"]) for x in measured)),
            "saved_R_max_diff": float(max(x["r_diff"] for x in measured)),
        },
    }


def stationary(audit: str) -> dict[str, Any] | None:
    recs = [json.load(open(f)) for f in sorted(glob.glob(f"{audit}/seeds/*.json"))]
    recs = [r for r in recs if r.get("status") == "ok"]
    if not recs:
        return None
    out: dict[str, Any] = {"n_points": len(recs)}
    for k in ("eps_ad", "eps_fp", "eps_svd", "eps_total"):
        out[f"{k}_rel_fro"] = q([r[k] / r["fro_jw"] for r in recs])
        out[f"{k}_rel_smax"] = q([r[k] / r["s_max"] for r in recs])
    out["eps_total_over_uniform"] = q([r["eps_total_over_uniform"] for r in recs])
    out["n_total_above_uniform"] = int(sum(r["eps_total_over_uniform"] > 1.0 for r in recs))
    out["n_svd_largest_term"] = int(
        sum(r["eps_svd"] >= max(r["eps_ad"], r["eps_fp"]) for r in recs)
    )
    out["fixed_point_residual_final"] = q([r["fixed_point_residuals"][-1] for r in recs])
    out["fixed_point_shift_rel"] = q([r["fixed_point_shift_rel"] for r in recs])
    fd = [r["fd"] for r in recs if "fd" in r]
    if fd:
        out["fd"] = {
            "n": len(fd),
            "richardson_vs_ad_rel_smax": q([d["rel_richardson_vs_ad"] for d in fd]),
            "h_over_h2_error_ratio": q(
                [d["spectral_fd_h_vs_ad"] / d["spectral_fd_h2_vs_ad"] for d in fd]
            ),
        }
    rows: dict[str, Any] = {}
    names = list(recs[0]["rows"])
    for t in names:
        rs = [r["rows"][t] for r in recs if t in r["rows"]]
        rows[t] = {}
        for key in ("full", "data_only"):
            vs = [x[key] for x in rs]
            rows[t][key] = {
                "verdicts_uniform": {
                    v: sum(x["verdict_uniform"] == v for x in vs)
                    for v in ("identified", "excluded", "undecided")
                },
                "verdict_changes_10x_total": int(
                    sum(x["verdict_uniform"] != x["verdict_10x_measured_total"] for x in vs)
                ),
                "eps_crit_over_used": q(
                    [x["eps_crit_over_used"] for x in vs if x["eps_crit_over_used"] > 0]
                )
                if any(x["eps_crit_over_used"] > 0 for x in vs)
                else None,
                "eps_crit_over_fd": q(
                    [x["eps_crit_over_fd"] for x in vs if x.get("eps_crit_over_fd")]
                )
                if any(x.get("eps_crit_over_fd") for x in vs)
                else None,
                "max_width_10x": float(max(x["upper_10x"] - x["lower_10x"] for x in vs)),
            }
    out["rows"] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", default=f"{R}/error_budget_a3_r10_20261123")
    p.add_argument("--transient-eps-rel", type=float, default=7.70e-15)
    p.add_argument("--transient-m", type=int, default=11968)
    p.add_argument("--out", type=Path, default=Path(f"{R}/error_budget_a3_summary_20261123.json"))
    args = p.parse_args(argv)
    res = {
        "transient": transient(args.transient_eps_rel, args.transient_m),
        "stationary": stationary(args.audit),
    }
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
