"""Section 3.1: Spearman correlation of kappa_full with the number of responsive sources.

    python scripts/compute_spearman_responsive.py \\
        --records outputs/stationary_test_a3_eps10xtotal_r10_20261124
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from scipy.stats import spearmanr

TARGETS = ("log_gain_ratio", "log_effective_drive_ratio")


def main(argv: list[str] | None = None) -> int:
    """Print the rank correlation for the gain and drive ratios and write it as JSON."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--records", type=Path, default=Path("outputs/stationary_test_a3_eps10xtotal_r10_20261124")
    )
    p.add_argument("--out", type=Path, default=Path("results/spearman_responsive.json"))
    args = p.parse_args(argv)
    recs = [json.load(open(f)) for f in sorted(glob.glob(str(args.records / "seeds" / "*.json")))]
    recs = [r for r in recs if r.get("status") == "ok"]
    n_resp = [r["n_responsive_sources"] for r in recs]
    out = {"n_points": len(recs)}
    for t in TARGETS:
        res = spearmanr([r["rows"][t]["full_prior_upper"] for r in recs], n_resp)
        out[t] = {"spearman": float(res.statistic), "p": float(res.pvalue)}
        print(f"{t}: Spearman {res.statistic:.3f} (p {res.pvalue:.1e}, n {len(recs)})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
