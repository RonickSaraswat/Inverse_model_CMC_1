"""Table 1: what the resting cross-spectrum determines about each ratio.

Reads the per-point records written by ``run_stationary_test`` (neural-to-noise 10,
error budget 8.14e-13 x ||J W||_F) and writes the table as CSV and Markdown, plus the
summary checks quoted in its caption and in Section 3.1.

    python scripts/make_table1.py \\
        --records outputs/stationary_test_a3_eps10xtotal_r10_20261124 \\
        --out results/table1.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

KAPPA_STAR = 0.05
TARGETS = {
    "log_gain_ratio": "gain, log(He/Hi)",
    "log_effective_drive_ratio": "drive, log(He tau_e / Hi tau_i)",
    "log_coupling_ratio_effect_grouped": "coupling, E/I-effect",
    "log_coupling_ratio_pyramidal": "coupling, pyramidal",
    "log_self_inhibition_ratio": "self-inhibition, superficial",
    "log_self_inhibition_ratio_all_layers": "self-inhibition, all layers",
}


def load(records: Path) -> list[dict]:
    """Load every per-point record with status 'ok'."""
    recs = [json.load(open(f)) for f in sorted(glob.glob(str(records / "seeds" / "*.json")))]
    return [r for r in recs if r.get("status") == "ok"]


def sig(x: float) -> str:
    """Three significant figures, scientific below 1e-3."""
    return f"{x:.1e}" if 0 < abs(x) < 1e-3 else f"{x:.3f}"


def main(argv: list[str] | None = None) -> int:
    """Build Table 1 and print the caption checks."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--records", type=Path, default=Path("outputs/stationary_test_a3_eps10xtotal_r10_20261124")
    )
    p.add_argument("--out", type=Path, default=Path("results/table1.csv"))
    args = p.parse_args(argv)
    recs = load(args.records)
    n = len(recs)
    rows = []
    for key, label in TARGETS.items():
        full_u = np.array([r["rows"][key]["full_prior_upper"] for r in recs])
        fixed_u = np.array([r["rows"][key]["others_fixed_upper"] for r in recs])
        spm_u = np.array([r["spm_width_rows"][key]["full_prior_upper"] for r in recs])
        gstar = np.array([r["rows"][key]["gamma_star_lower"] for r in recs])
        n_zero = int(np.sum(fixed_u > KAPPA_STAR))
        g_med = float(np.median(gstar))
        rows.append(
            {
                "target": label,
                "others_fixed": sig(float(np.median(fixed_u))),
                "model_prior": f"{np.median(full_u):.3f} ({full_u.min():.3f}-{full_u.max():.3f})",
                "identified": f"{int(np.sum(full_u <= KAPPA_STAR))} of {n}",
                "spm_width": f"{np.median(spm_u):.3f}",
                "gamma_star": f"0 at {n_zero}" if n_zero > n / 2 else sig(g_med),
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = [
        "| Target | Others fixed | Model prior | Identified | SPM width | gamma* |",
        "|---|---|---|---|---|---|",
    ]
    md += [f"| {' | '.join(r.values())} |" for r in rows]
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    all_keys = list(recs[0]["rows"]) + list(recs[0]["controls"])
    data_low = min(min(r["rows"][k]["data_only_lower"] for k in recs[0]["rows"]) for r in recs)
    width = max(
        max(r["rows"][k]["full_prior_upper"] - r["rows"][k]["full_prior_lower"] for k in TARGETS)
        for r in recs
    )
    print("\n".join(md))
    print(
        f"points {n}; target-point cases {n * len(TARGETS)}; "
        f"smallest data-only lower bound (8 rows) {data_low:.12f}; "
        f"widest full-prior interval {width:.2e}; keys {len(all_keys)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
