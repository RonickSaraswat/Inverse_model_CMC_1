"""A7 summary: second-observation designs with the stationary resting block.

Population: points that are plausible under the deviant parameters as well (the original run's
160) and have a stable fixed point for the stationary observation. Applies the pre-declared rules
unchanged, and the Box 1 rule beside them.

    python -m cmc_inverse.scripts.analyse_stationary_second_obs \
      --out outputs/stationary_second_obs_a7_summary_20261126.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

KS = 0.05
R = "outputs"
RUN = f"{R}/stationary_second_obs_a7_20261126"
TC = f"{R}/two_condition_eta_20261116"
BASE = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)
H2_PREFIXES = ("delta[s0@", "delta[s1@", "change[log_self_inhibition_ratio@")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(f"{RUN}_summary.json"))
    args = p.parse_args(argv)
    recs = {}
    for f in sorted(glob.glob(f"{RUN}/seeds/*.json")):
        r = json.load(open(f))
        if r.get("status") != "ok":
            continue
        tc = json.load(open(f"{TC}/seeds/seed_{r['seed']:05d}.json"))
        if not tc["gate_deviant"]["admissible"]:
            continue
        r["_tc"] = tc
        recs[r["seed"]] = r
    n = len(recs)
    out: dict[str, Any] = {
        "n_points": n,
        "kappa_star": KS,
        "transient_check_max": float(
            max(r.get("transient_check_max_abs_diff_full_upper", 0.0) for r in recs.values())
        ),
    }
    # baseline ratios under each design: Box 1 counts, medians, data-only
    des: dict[str, Any] = {}
    for d in ("rest", "rest+standard", "joint"):
        des[d] = {}
        for t in BASE:
            rows = [r["designs"][d]["rows"][t] for r in recs.values()]
            up = np.array([x["full_prior_upper"] for x in rows])
            lo = np.array([x["full_prior_lower"] for x in rows])
            des[d][t] = {
                "full_prior_median": float(np.median(up)),
                "full_prior_min": float(up.min()),
                "identified": int(np.sum(up <= KS)),
                "excluded": int(np.sum(lo > KS)),
                "identified_seeds": sorted(
                    s
                    for s, r in recs.items()
                    if r["designs"][d]["rows"][t]["full_prior_upper"] <= KS
                ),
                "data_only_lower_min": float(min(x["target_only_lower"] for x in rows)),
                "data_only_upper_min": float(min(x["target_only_upper"] for x in rows)),
            }
        des[d]["n_well_median"] = float(
            np.median([r["designs"][d]["n_well"] for r in recs.values()])
        )
    out["baseline"] = des
    # transient comparison (stored, same points): rest+standard and joint, full prior upper
    tcmp: dict[str, Any] = {}
    for t in BASE:
        tcmp[t] = {
            "transient_rest+standard_identified": int(
                sum(
                    r["_tc"]["baseline"]["rest+standard"]["rows"][t]["full_prior_upper_eta"] <= KS
                    for r in recs.values()
                )
            ),
            "transient_joint_identified": int(
                sum(
                    r["_tc"]["arms"]["main"]["certificates"]["joint"]["rows"][t][
                        "full_prior_upper_eta"
                    ]
                    <= KS
                    for r in recs.values()
                )
            ),
        }
    out["transient_same_points"] = tcmp
    # H1: newly identified baseline ratio (pre-declared form: data-only lower <= k*)
    h1 = {}
    for t in BASE:
        new = [
            s
            for s, r in recs.items()
            if r["designs"]["joint"]["rows"][t]["target_only_lower"] <= KS
            and r["designs"]["rest+standard"]["rows"][t]["target_only_lower"] > KS
        ]
        new_box1 = [
            s
            for s, r in recs.items()
            if r["designs"]["joint"]["rows"][t]["full_prior_upper"] <= KS
            and r["designs"]["rest+standard"]["rows"][t]["full_prior_upper"] > KS
        ]
        h1[t] = {"newly_meets_predeclared": new, "newly_identified_full_prior": new_box1}
    out["H1"] = h1
    # changes and deltas, joint design
    names = [
        k
        for k in next(iter(recs.values()))["designs"]["joint"]["rows"]
        if k.startswith(("delta[", "change[", "posctrl["))
    ]
    ch: dict[str, Any] = {}
    for k in names:
        rows = [r["designs"]["joint"]["rows"][k] for r in recs.values()]
        lo_do = np.array([x["target_only_lower"] for x in rows])
        up = np.array([x["full_prior_upper"] for x in rows])
        meets = (lo_do <= KS) & (up <= KS)
        ch[k] = {
            "full_prior_median": float(np.median(up)),
            "full_prior_min": float(up.min()),
            "full_prior_max": float(up.max()),
            "identified_full_prior": int(np.sum(up <= KS)),
            "meets_predeclared": int(np.sum(meets)),
            "fraction_meets_predeclared": float(np.mean(meets)),
            "H2_supported": bool(k.startswith(H2_PREFIXES) and np.mean(meets) >= 0.5),
        }
        tc_rows = [
            r["_tc"]["arms"]["main"]["certificates"]["joint"]["rows"].get(k) for r in recs.values()
        ]
        if all(x is not None for x in tc_rows):
            tl = np.array([x["kappa_lower"] for x in tc_rows])
            tu = np.array([x["full_prior_upper_eta"] for x in tc_rows])
            ch[k]["transient_meets_predeclared"] = int(np.sum((tl <= KS) & (tu <= KS)))
            ch[k]["transient_identified_full_prior"] = int(np.sum(tu <= KS))
    out["joint_changes"] = ch
    out["eps_over_resolution_like"] = {
        k: float(np.median([r["eps"][k] for r in recs.values()]))
        for k in ("stationary", "standard", "standard+deviant")
    }
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "baseline"}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
