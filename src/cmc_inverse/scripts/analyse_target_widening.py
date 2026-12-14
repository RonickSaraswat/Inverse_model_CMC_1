"""A6: same-estimand prior widening, and what it says about the single-source comparison.

Two questions, both answered from saved artefacts (no new Jacobians):

1. For each source-averaged E/I ratio, how far must its OWN prior variance be widened,
   everything else fixed, for kappa to reach kappa*? (alpha*, the certified value using
   the upper end of the full-prior interval.) What happens to the posterior SD meanwhile?
   Formulas and their exactness: ``cmc_inverse/evaluation/target_widening.py``.

2. Section 1.5 compares a ratio at one source with the same ratio averaged over eight. That
   changes the estimand AND its prior width (2.9x in SD). Split the change into
   * the part a pure widening of the AVERAGE's prior to the single source's width would
     give:  kappa_avg(alpha_src) and SD_avg(alpha_src),
     alpha_src = (prior SD at the source / prior SD of the average)^2 at the same point;
   * the rest, which is the change of estimand:  kappa_src vs kappa_avg(alpha_src), and
     SD_src / SD_avg(alpha_src).

Inputs
  stationary: outputs/stationary_test_a2_r{10,1,100}_20261123/seeds
  transient : outputs/per_node_eta_20261118/per_node_eta.json (per source),
              outputs/prior_trust_a2_169_20261123/prior_trust.json (average a),
              outputs/heteroscedastic_20261114/factors (average prior SD)

    python -m cmc_inverse.scripts.analyse_target_widening \
      --out outputs/target_widening_a6_20261123.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from cmc_inverse.evaluation.target_widening import (
    alpha_star,
    kappa_alpha,
    sd_ratio_alpha,
    sd_ratio_limit,
)

KS = 0.05
R = "outputs"
TARGETS = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)
ALPHAS = (2.0, 4.0, 8.41, 16.0, 100.0)  # 8.41 = 2.9^2, the single-source width


def q(x: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {
        "median": float(np.median(a)),
        "q05": float(np.quantile(a, 0.05)),
        "q95": float(np.quantile(a, 0.95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def averaged(a_lo: np.ndarray, a_hi: np.ndarray) -> dict[str, Any]:
    """Question 1 for one target over the population."""
    ast_cert = alpha_star(a_hi, KS)  # smallest widening that GUARANTEES kappa <= k*
    ast_lo = alpha_star(a_lo, KS)
    fin = np.isfinite(ast_cert)
    out: dict[str, Any] = {
        "n": int(a_hi.size),
        "kappa_at_1_upper": q(a_hi),
        "alpha_star_certified": q(ast_cert[fin]) if fin.any() else None,
        "alpha_star_infinite": int(np.sum(~fin)),
        "max_rel_gap_alpha_star_ends": float(np.max(np.abs(ast_cert[fin] / ast_lo[fin] - 1.0)))
        if fin.any()
        else None,
        "prior_sd_factor_at_alpha_star": q(np.sqrt(ast_cert[fin])) if fin.any() else None,
        "posterior_sd_ratio_at_alpha_star": q(sd_ratio_alpha(a_hi[fin], ast_cert[fin]))
        if fin.any()
        else None,
        "posterior_sd_ratio_limit": q(sd_ratio_limit(a_hi[a_hi < 1.0]))
        if np.any(a_hi < 1.0)
        else None,
        "by_alpha": {},
    }
    for al in ALPHAS:
        k = kappa_alpha(a_hi, al)
        out["by_alpha"][f"{al:g}"] = {
            "kappa_upper": q(k),
            "n_identified": int(np.sum(k <= KS)),
            "posterior_sd_ratio": q(sd_ratio_alpha(a_hi, al)),
        }
    return out


def decompose(cells: list[dict[str, float]]) -> dict[str, Any]:
    """Question 2. Each cell: a_avg (upper), sd_avg (posterior), prior_avg, and the source's
    kappa upper, posterior SD and prior SD, all at the same operating point."""
    a_avg = np.array([c["a_avg"] for c in cells])
    alpha_src = np.array([(c["prior_src"] / c["prior_avg"]) ** 2 for c in cells])
    k_pred = kappa_alpha(a_avg, alpha_src)
    k_src = np.array([c["k_src"] for c in cells])
    sd_width = sd_ratio_alpha(a_avg, alpha_src)  # SD_avg(alpha_src) / SD_avg(1)
    sd_total = np.array([c["sd_src"] / c["sd_avg"] for c in cells])
    sd_estimand = sd_total / sd_width  # SD_src / SD_avg(alpha_src)
    return {
        "n_sources": len(cells),
        "alpha_src": q(alpha_src),
        "kappa_avg_at_1": q(a_avg),
        "kappa_avg_widened_to_source_width": q(k_pred),
        "kappa_source": q(k_src),
        "n_identified_widened_average": int(np.sum(k_pred <= KS)),
        "n_identified_source": int(np.sum(k_src <= KS)),
        "n_source_kappa_below_widened_average": int(np.sum(k_src < k_pred)),
        "sd_ratio_total": q(sd_total),
        "sd_ratio_width_part": q(sd_width),
        "sd_ratio_estimand_part": q(sd_estimand),
        "n_estimand_part_below_one": int(np.sum(sd_estimand < 1.0)),
    }


def stationary(run: str) -> dict[str, Any]:
    recs = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/{run}/seeds/*.json"))]
    recs = [r for r in recs if r.get("status") == "ok"]
    out: dict[str, Any] = {"n_points": len(recs), "averaged": {}, "single_source": {}}
    for t in TARGETS:
        a_lo = np.array([r["rows"][t]["full_prior_lower"] for r in recs])
        a_hi = np.array([r["rows"][t]["full_prior_upper"] for r in recs])
        out["averaged"][t] = averaged(a_lo, a_hi)
        cells = []
        for r in recs:
            avg = r["rows"][t]
            for k, v in r["per_source"].items():
                if k.startswith(t + "@") and v["responsive"]:
                    cells.append(
                        {
                            "a_avg": avg["full_prior_upper"],
                            "sd_avg": avg["posterior_sd_full"],
                            "prior_avg": avg["prior_sd"],
                            "k_src": v["full_prior_upper"],
                            "sd_src": v["posterior_sd_full"],
                            "prior_src": v["prior_sd"],
                        }
                    )
        out["single_source"][t] = decompose(cells)
    return out


def transient() -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
    pt = json.load(open(f"{R}/prior_trust_a2_169_20261123/prior_trust.json"))["per_draw"]
    pn = {
        d["seed"]: d
        for d in json.load(open(f"{R}/per_node_eta_20261118/per_node_eta.json"))["per_draw"]
    }
    out: dict[str, Any] = {"averaged": {}, "single_source": {}}
    prior_avg: dict[int, dict[str, float]] = {}
    for npz in sorted(glob.glob(f"{R}/heteroscedastic_20261114/factors/seed_*.npz")):
        seed = int(Path(npz).stem.split("_")[1])
        f = np.load(npz)
        root, theta = f["root"], f["theta_raw"]
        prior_avg[seed] = {
            t: float(np.linalg.norm(EI_ESTIMANDS[t].raw_gradient(theta) * root)) for t in TARGETS
        }
    for t in TARGETS:
        seeds = sorted(int(s) for s in pt)
        a_lo = np.array([pt[str(s)][t]["at_declared_prior"] for s in seeds])
        a_hi = np.array([pt[str(s)][t]["at_declared_prior_upper"] for s in seeds])
        out["averaged"][t] = averaged(a_lo, a_hi)
        cells = []
        for s in seeds:
            if s not in pn or t not in pn[s]["rows"]:
                continue
            a = pt[str(s)][t]["at_declared_prior_upper"]
            pa = prior_avg[s][t]
            for v in pn[s]["rows"][t]:
                if v["clean"]:
                    cells.append(
                        {
                            "a_avg": a,
                            "sd_avg": float(np.sqrt(a)) * pa,
                            "prior_avg": pa,
                            "k_src": v["full_prior_upper"],
                            "sd_src": v["posterior_sd"],
                            "prior_src": v["prior_sd"],
                        }
                    )
        if cells:
            out["single_source"][t] = decompose(cells)
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(f"{R}/target_widening_a6_20261123.json"))
    args = p.parse_args(argv)
    res = {
        "meta": {
            "script": "analyse_target_widening.py",
            "kappa_star": KS,
            "alphas": ALPHAS,
            "widening": "target's marginal prior variance x alpha in prior-rescaled "
            "coordinates; orthogonal complement unchanged",
        },
        "transient": transient(),
    }
    for ratio in (10, 1, 100):
        res[f"stationary_r{ratio}"] = stationary(f"stationary_test_a2_r{ratio}_20261123")
    args.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
