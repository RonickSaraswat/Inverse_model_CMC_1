"""Supplementary S2: how far two SVD routines agree on the smallest singular values.

Computes the singular values of one cached sensitivity matrix (default: the float64
seed-11 Jacobian of the original observation, cache key 39df7f071992151b) twice with
NumPy's LAPACK SVD, once with singular vectors (``compute_uv=True``) and once without
(``compute_uv=False``). Reports the relative disagreement on the smallest singular
values and the last index at which the two agree to 1e-6 relative.

    python scripts/compare_svd_drivers.py --out results/svd_driver_comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    """Compare the two singular-value computations and write the result."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--jacobian",
        type=Path,
        default=Path("outputs/_jacobian_cache/jacobian_39df7f071992151b.npz"),
    )
    p.add_argument("--n-smallest", type=int, default=8)
    p.add_argument("--agree-rtol", type=float, default=1e-6)
    p.add_argument("--out", type=Path, default=Path("results/svd_driver_comparison.json"))
    args = p.parse_args(argv)
    with np.load(args.jacobian) as data:
        jac = data["jacobian"].astype(np.float64)
    s_vec = np.linalg.svd(jac, compute_uv=True)[1]
    s_val = np.linalg.svd(jac, compute_uv=False)
    rel = np.abs(s_vec - s_val) / np.maximum(np.abs(s_vec), np.abs(s_val))
    agree = rel <= args.agree_rtol
    last_agree = (
        int(np.argmin(agree)) if not agree.all() else int(s_vec.size)
    )  # first disagreement
    k = args.n_smallest
    out = {
        "jacobian": str(args.jacobian),
        "shape": list(jac.shape),
        "smallest_rel_disagreement_min": float(rel[-k:].min()),
        "smallest_rel_disagreement_max": float(rel[-k:].max()),
        "n_leading_values_agreeing": last_agree,
        "s_over_smax_at_last_agreeing": float(s_vec[last_agree - 1] / s_vec[0]),
        "s_over_smax_at_first_disagreeing": float(s_vec[last_agree] / s_vec[0])
        if last_agree < s_vec.size
        else None,
        "smallest_with_vectors": s_vec[-k:].tolist(),
        "smallest_without_vectors": s_val[-k:].tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(
        json.dumps({k: v for k, v in out.items() if not k.startswith("smallest_with")}, indent=1)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
