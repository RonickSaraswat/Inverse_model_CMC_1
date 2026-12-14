"""Table 2: full-prior variance ratio of the gain and drive ratios at each operating regime.

Reads ``saturation_analysis.json`` written by ``analyse_saturation_experiment`` and writes
the table as CSV and Markdown. Rows follow the manuscript's order.

    python scripts/make_table2.py \\
        --analysis outputs/sat_analysis_20261127/saturation_analysis.json \\
        --out results/table2.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROWS = (  # (level key, strength, prior, drive)
    ("P1M_d0.50", 33.75, "matched", 0.50),
    ("P1_d0.50", 33.75, "theta", 0.50),
    ("SENS_d0.50", 33.75, "noise", 0.50),
    ("S2M_d0.35", 33.75, "matched", 0.35),
    ("S2M_d0.20", 33.75, "matched", 0.20),
    ("S1_d0.70", 1.6875, "-", 0.70),
    ("S1_d0.35", 1.6875, "-", 0.35),
    ("S1_d0.20", 1.6875, "-", 0.20),
)
TARGETS = (("gain", "log_gain_ratio"), ("drive", "log_effective_drive_ratio"))


def main(argv: list[str] | None = None) -> int:
    """Build Table 2 from the saturation analysis."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--analysis",
        type=Path,
        default=Path("outputs/sat_analysis_20261127/saturation_analysis.json"),
    )
    p.add_argument("--out", type=Path, default=Path("results/table2.csv"))
    args = p.parse_args(argv)
    levels = json.loads(args.analysis.read_text())["levels"]
    rows = []
    for key, strength, prior, drive in ROWS:
        lv = levels[key]
        row = {
            "strength": strength,
            "prior": prior,
            "drive": f"{drive:.2f}",
            "pairs": lv["n_paired_plausible"],
            "exponent": f"{lv['exponent_median']:.2f}",
            "ceiling": f"{lv['frac_interneuron_at_ceiling_median']:.2f}",
        }
        for short, t in TARGETS:
            d = lv["targets"][t]["plausible"]
            lo, hi = d["rel_change_ci95"]
            row[f"{short}_kfull"] = (
                f"{d['kfull_median_baseline']:.3f}->{d['kfull_median_level']:.3f}"
            )
            row[f"{short}_change"] = f"{d['rel_change_median']:.2f} ({lo:.2f}, {hi:.2f})"
            row[f"{short}_identified"] = d["n_identified_level"]
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    md += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows]
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
