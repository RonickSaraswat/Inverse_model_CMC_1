"""Aggregate the extended stationary test into the numbers the manuscript quotes.

Reads ``outputs/stationary_test_full_r{1,10,100}_20261123/seeds/*.json``
(written by ``run_stationary_test.py`` with controls, SPM-width rows and per-source
rows) and prints, per neural-to-noise ratio:

* the main table (source-averaged targets, model prior): median and range of the
  full-prior variance ratio, points identified (full-prior UPPER bound <= kappa*, the
  Box 1 rule), median gamma* (grid value), median others-fixed bound, smallest data-only
  lower bound, widest interval;
* the positive controls;
* the SPM-width prior;
* the single-source comparison, among sources whose superficial pair is responsive at
  the fixed point, including the posterior-SD ratio to the source average at the same
  operating point.

It also checks the main rows against the earlier ``stationary_test_r{r}_20261120`` run,
which used the same code path for them, and writes everything to one JSON.

    python -m cmc_inverse.scripts.analyse_stationary_full \
      --out outputs/stationary_full_summary_20261123.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR = 0.05
R = "outputs"
TARGETS = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)


def load(directory: str) -> list[dict[str, Any]]:
    recs = [json.load(open(f)) for f in sorted(glob.glob(f"{directory}/seeds/*.json"))]
    return [r for r in recs if r.get("status") == "ok"]


def med(x: list[float]) -> float:
    return float(np.median(np.asarray(x, dtype=np.float64)))


def _three_tier(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Box 1: identified iff upper <= kappa*, excluded iff lower > kappa*, else undecided."""
    ident = sum(v["full_prior_upper"] <= KAPPA_STAR for v in rows)
    excl = sum(v["full_prior_lower"] > KAPPA_STAR for v in rows)
    return {
        "n_identified": int(ident),
        "n_excluded": int(excl),
        "n_undecided": int(len(rows) - ident - excl),
    }


def _gamma_bracket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """A2 bisection bracket; empty if the run predates it."""
    if "gamma_star_lower" not in rows[0]:
        return {}
    gl = np.array([v["gamma_star_lower"] for v in rows])
    gu = np.array([v["gamma_star_upper"] for v in rows])
    pos = (gl > 0) & np.isfinite(gu) & (gu > 0)
    return {
        "gamma_star_lower_median": float(np.median(gl)),
        "gamma_star_lower_q05_q95": [float(np.quantile(gl, 0.05)), float(np.quantile(gl, 0.95))],
        "gamma_star_upper_median": float(np.median(gu)),
        "gamma_star_lower_zero": int(np.sum(gl == 0.0)),
        "gamma_star_upper_zero": int(np.sum(gu == 0.0)),
        "gamma_star_lower_ge_one": int(np.sum(gl >= 1.0)),
        "gamma_star_lower_ceiling": int(np.sum(gl >= 1e16)),
        "max_log10_bracket_width": (
            float(np.max(np.log10(gu[pos] / gl[pos]))) if pos.any() else 0.0
        ),
        "others_fixed_upper_median": float(np.median([v["others_fixed_upper"] for v in rows])),
        "max_abs_kappa1_vs_eta_upper": float(
            max(abs(v["kappa_at_1_upper"] - v["full_prior_upper"]) for v in rows)
        ),
    }


def summarise(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_points": len(recs)}
    main: dict[str, Any] = {}
    for t in TARGETS:
        rows = [r["rows"][t] for r in recs]
        up = [v["full_prior_upper"] for v in rows]
        main[t] = {
            "full_prior_median": med(up),
            "full_prior_min": float(min(up)),
            "full_prior_max": float(max(up)),
            "identified_upper": int(sum(u <= KAPPA_STAR for u in up)),
            "identified_lower": int(sum(v["full_prior_lower"] <= KAPPA_STAR for v in rows)),
            "gamma_star_median": med([v["gamma_star"] for v in rows]),
            "gamma_star_zero": int(sum(v["gamma_star"] == 0.0 for v in rows)),
            "gamma_star_below_one": int(sum(v["gamma_star"] < 1.0 for v in rows)),
            "others_fixed_median": med([v["others_fixed_lower"] for v in rows]),
            "data_only_lower_min": float(min(v["data_only_lower"] for v in rows)),
            "data_only_upper_min": float(min(v["data_only_upper"] for v in rows)),
            "interval_width_max": float(
                max(v["full_prior_upper"] - v["full_prior_lower"] for v in rows)
            ),
            "posterior_sd_median": med([v["posterior_sd_full"] for v in rows]),
            **_three_tier(rows),
            **_gamma_bracket(rows),
            "prior_sd_median": (
                med([v["prior_sd"] for v in rows]) if "prior_sd" in rows[0] else None
            ),
        }
    out["main"] = main

    ctrl: dict[str, Any] = {}
    for c in ("leading_direction", "last_well_measured_direction"):
        cs = [r["controls"][c] for r in recs if c in r["controls"]]
        ctrl[c] = {
            "n": len(cs),
            "full_prior_upper_max": float(max(v["full_prior_upper"] for v in cs)),
            "full_prior_upper_median": med([v["full_prior_upper"] for v in cs]),
            "identified_upper": int(sum(v["full_prior_upper"] <= KAPPA_STAR for v in cs)),
            "data_only_upper_min": float(min(v["data_only_upper"] for v in cs)),
            "data_only_lower_max": float(max(v["data_only_lower"] for v in cs)),
            **_gamma_bracket(cs),
        }
    out["controls"] = ctrl

    spm: dict[str, Any] = {}
    for t in TARGETS:
        rows = [r["spm_width_rows"][t] for r in recs]
        spm[t] = {
            "full_prior_median": med([v["full_prior_upper"] for v in rows]),
            "full_prior_min": float(min(v["full_prior_upper"] for v in rows)),
            "identified_upper": int(sum(v["full_prior_upper"] <= KAPPA_STAR for v in rows)),
            "data_only_lower_min": float(min(v["data_only_lower"] for v in rows)),
            **_three_tier(rows),
            **_gamma_bracket(rows),
        }
    out["spm_width"] = spm

    per: dict[str, Any] = {}
    n_resp_total = 0
    data_only_one = 0
    pairs = 0
    for t in TARGETS:
        cells, sd_ratio, prior_ratio = [], [], []
        for r in recs:
            avg = r["rows"][t]
            for k, v in r["per_source"].items():
                if not k.startswith(t + "@") or not v["responsive"]:
                    continue
                cells.append(v)
                sd_ratio.append(v["posterior_sd_full"] / avg["posterior_sd_full"])
                if "prior_sd" in avg:
                    prior_ratio.append(v["prior_sd"] / avg["prior_sd"])
        pairs += len(cells)
        data_only_one += sum(v["data_only_upper"] >= 1.0 for v in cells)
        if t == TARGETS[0]:
            n_resp_total = len(cells)
        up = [v["full_prior_upper"] for v in cells]
        per[t] = {
            "n_responsive": len(cells),
            "identified_upper": int(sum(u <= KAPPA_STAR for u in up)),
            "full_prior_median": med(up),
            "full_prior_min": float(min(up)),
            "posterior_sd_ratio_median": med(sd_ratio),
            "prior_sd_ratio_median": med(prior_ratio) if prior_ratio else None,
            **_three_tier(cells),
        }
    out["per_source"] = per
    out["per_source_pairs"] = pairs
    out["per_source_data_only_upper_one"] = int(data_only_one)
    out["responsive_sources"] = n_resp_total
    out["total_sources"] = 8 * len(recs)
    out["eps_over_resolution_median"] = med([r["eps_over_resolution"] for r in recs])
    out["eps_over_resolution_max"] = float(max(r["eps_over_resolution"] for r in recs))
    out["well_measured_median"] = med([r["n_well_measured"] for r in recs])
    out["well_measured_range"] = [
        int(min(r["n_well_measured"] for r in recs)),
        int(max(r["n_well_measured"] for r in recs)),
    ]
    return out


def consistency(full: list[dict[str, Any]], old_dir: str) -> float:
    """Largest absolute difference in the main rows against the earlier run."""
    old = {r["seed"]: r for r in load(old_dir)}
    diff = 0.0
    for r in full:
        o = old.get(r["seed"])
        if o is None:
            continue
        for t in TARGETS:
            for k in ("full_prior_upper", "data_only_lower", "gamma_star", "others_fixed_lower"):
                diff = max(diff, abs(r["rows"][t][k] - o["rows"][t][k]))
    return diff


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(f"{R}/stationary_full_summary_20261123.json"))
    p.add_argument(
        "--run",
        default="stationary_test_full_r{ratio}_20261123",
        help="run directory pattern under results_estimability, with {ratio}",
    )
    p.add_argument(
        "--compare",
        default="stationary_test_r{ratio}_20261120",
        help="earlier run whose main rows must match",
    )
    args = p.parse_args(argv)
    result: dict[str, Any] = {}
    for ratio in (10, 1, 100):
        recs = load(f"{R}/" + args.run.format(ratio=ratio))
        if not recs:
            continue
        s = summarise(recs)
        s["max_diff_vs_compare"] = consistency(recs, f"{R}/" + args.compare.format(ratio=ratio))
        result[f"r{ratio}"] = s
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
