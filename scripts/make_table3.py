"""Table 3: the test at points fitted to the cleaned HBN recordings (primary noise model).

Reads the PREP records (``run_hbn_prep``) and the test summary (``analyse_hbn_test``)
and writes the table as CSV and Markdown, plus the median cross-spectral R^2.

    python scripts/make_table3.py --prep outputs/hbn_prep_20261126 \\
        --summary outputs/hbn_a10_test_v2_20261126/summary.json --out results/table3.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    """Build Table 3."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--prep", type=Path, default=Path("outputs/hbn_prep_20261126"))
    p.add_argument(
        "--summary", type=Path, default=Path("outputs/hbn_a10_test_v2_20261126/summary.json")
    )
    p.add_argument("--noise", default="diag", help="primary noise model")
    p.add_argument("--out", type=Path, default=Path("results/table3.csv"))
    args = p.parse_args(argv)
    subjects = json.loads(args.summary.read_text())["subjects"]
    rows = []
    for sub, s in sorted(subjects.items()):
        if not s.get("included"):
            continue
        prep = json.loads((args.prep / f"{sub}.json").read_text())
        fq = s["fit_quality"]
        ratios = s["test"][args.noise]["ratios"]
        rows.append(
            {
                "recording": sub.replace("sub-NDAR", ""),
                "bad": f"{len(prep['bads'])} / {len(prep['selected_bads'])}",
                "r2_cross": f"{fq['r2_cross']:.3f}",
                "chi2_per_n": f"{fq['chi2_per_live_diag']:.1f}",
                "rate_hz": f"{fq['rate_pyramidal_hz']:.2f}",
                "data_only_lower": f"{s['primary_min_data_only_lower']:.6f}",
                "gain": f"{ratios['log_gain_ratio']['full_prior_upper']:.3f}",
                "drive": f"{ratios['log_effective_drive_ratio']['full_prior_upper']:.3f}",
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    md += ["| " + " | ".join(r.values()) + " |" for r in rows]
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    r2 = [subjects[f"sub-NDAR{r['recording']}"]["fit_quality"]["r2_cross"] for r in rows]
    print("\n".join(md))
    print(f"recordings {len(rows)}; median R2 cross {np.median(r2):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
