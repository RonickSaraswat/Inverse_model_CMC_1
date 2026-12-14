"""A10 stop-point sensitivity: do the verdicts depend on where the fit stopped?

Why this exists
---------------
The fits run on a near-flat ridge: in the pilot probe, 1,000 more iterations moved some
parameters by up to 5 prior SDs while chi^2/n changed by under 1%, and every stopping rule
tried was fooled by plateaus. So the A10 claim cannot rest on the stopping rule. This
script compares the test at the same (subject, start) at several stop points, the
snapshots at 300 and 1,000 iterations and the final end point, and reports whether the
verdicts agree (plan §4b, amendment 2026-11-26).

    python -m cmc_inverse.scripts.analyse_stop_point \\
        --tests it300=outputs/hbn_a10_test_it0300_20261126 \\
                it1000=outputs/hbn_a10_test_it1000_20261126 \\
                final=outputs/hbn_a10_test_20261126 \\
        --out outputs/hbn_a10_stop_point_20261126
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    from cmc_inverse.scripts.run_hbn_test import NOISE_MODELS, RATIOS

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tests", nargs="+", required=True, help="label=test_dir, 2 or more")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    runs: dict[str, dict[str, Any]] = {}
    for item in args.tests:
        label, d = item.split("=", 1)
        runs[label] = {
            f.stem: json.loads(f.read_text())
            for f in sorted((Path(d) / "tests").glob("sub-*_start*.json"))
        }
        runs[label] = {k: v for k, v in runs[label].items() if v.get("status") == "ok"}
    labels = list(runs)
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    if not common:
        raise SystemExit("no (subject, start) was tested at every stop point")

    rows: list[dict[str, Any]] = []
    agree = {(kind, crit): 0 for kind in NOISE_MODELS for crit in ("data_only", "full_prior")}
    n_cmp = 0
    max_dlo = {kind: 0.0 for kind in NOISE_MODELS}
    for key in common:
        for kind in NOISE_MODELS:
            if not all(kind in runs[lab][key]["noise_models"] for lab in labels):
                continue
            for ratio in RATIOS:
                cells = {
                    lab: runs[lab][key]["noise_models"][kind]["rows"][ratio] for lab in labels
                }
                lo = [c["data_only_lower"] for c in cells.values()]
                vd = {c["verdict_data_only"] for c in cells.values()}
                vf = {c["verdict_full_prior"] for c in cells.values()}
                agree[(kind, "data_only")] += int(len(vd) == 1)
                agree[(kind, "full_prior")] += int(len(vf) == 1)
                max_dlo[kind] = max(max_dlo[kind], float(np.max(lo) - np.min(lo)))
                rows.append(
                    {
                        "fit": key,
                        "noise": kind,
                        "ratio": ratio,
                        **{
                            f"{lab}_data_only_lower": cells[lab]["data_only_lower"]
                            for lab in labels
                        },
                        **{
                            f"{lab}_full_prior": cells[lab]["verdict_full_prior"] for lab in labels
                        },
                        **{
                            f"{lab}_full_prior_upper": cells[lab]["full_prior_upper"]
                            for lab in labels
                        },
                    }
                )
        n_cmp += 1
    per_kind = len(RATIOS) * n_cmp
    summary = {
        "stop_points": labels,
        "fits_compared": common,
        "n_fits": n_cmp,
        "comparisons_per_noise_model": per_kind,
        "agreement": {f"{k}:{c}": v for (k, c), v in agree.items()},
        "max_spread_data_only_lower": max_dlo,
        "rows": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stop_point.json").write_text(json.dumps(summary, indent=1))
    lines = [
        f"# Stop-point sensitivity ({', '.join(labels)}), {n_cmp} fits",
        "",
        "| noise | data-only verdicts agree | full-prior verdicts agree | "
        "max spread of data-only lower |",
        "|---|---|---|---|",
    ]
    for kind in NOISE_MODELS:
        lines.append(
            f"| {kind} | {agree[(kind, 'data_only')]} / {per_kind} | "
            f"{agree[(kind, 'full_prior')]} / {per_kind} | {max_dlo[kind]:.2e} |"
        )
    dis = [r for r in rows if len({r[f"{lab}_full_prior"] for lab in labels}) > 1]
    if dis:
        lines += ["", "Full-prior disagreements:", ""]
        lines += [
            f"- {r['fit']} {r['noise']} {r['ratio']}: "
            + ", ".join(
                f"{lab} {r[f'{lab}_full_prior']} (upper {r[f'{lab}_full_prior_upper']:.3f})"
                for lab in labels
            )
            for r in dis
        ]
    (args.out / "stop_point.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
