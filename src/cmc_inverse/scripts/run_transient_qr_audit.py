"""A3, original (transient) observation: measure the decomposition error the saved QR
factors carry, instead of bounding it a priori.

The transient tables use the 152 x 152 factor R_iso of the prior-rescaled float64
Jacobian J W (11968 x 152), saved by run_heteroscedastic_population.py, and the budget
eps = 7.70e-15 ||J W||_F, which covers only forward- versus reverse-mode disagreement.
Two decompositions sit between J W and the singular values the bounds use:

  QR   J W = Q R,   backward error  ||J W - Q R||_2 + ||R||_2 ||Q'Q - I||_2
  SVD  R = U S V',  backward error  measured in analyse_error_budget (part 1)

A priori, Householder QR is only guaranteed to c m n u ||J W||_F ~ 2e-10 relative, which
would leave two population verdicts (gain ratio at seeds 101 and 184) undecided. This script
recomputes J W at each point (about 3 s each, same code path and settings as the
heteroscedastic run), and measures:

  * the QR backward error;
  * the SVD backward error of J W directly, as a cross-check;
  * agreement of the recomputed R with the saved one (|R| entrywise, since QR signs are
    arbitrary), which checks that the recomputed matrix is the one the tables used.

    caffeinate -i python -m cmc_inverse.scripts.run_transient_qr_audit \
      --out outputs/transient_qr_audit_a3_20261123

About 10 to 15 min for all 169 points. Resumable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

HET = Path("outputs/heteroscedastic_20261114")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seeds", default="")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def het_args() -> argparse.Namespace:
    """The exact settings of the heteroscedastic run, from its manifest."""
    from cmc_inverse.scripts.run_heteroscedastic_population import parse_args as hp

    s = json.loads((HET / "manifest.json").read_text())["settings"]
    argv = ["--out", "/dev/null"]
    for k, v in s.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return hp(argv)


def backward_qr(a: np.ndarray) -> tuple[float, np.ndarray]:
    q, r = np.linalg.qr(a, mode="reduced")
    resid = float(np.linalg.norm(a - q @ r, 2))
    orth = float(np.linalg.norm(q.T @ q - np.eye(q.shape[1]), 2))
    return resid + float(np.linalg.norm(r, 2)) * orth, r


def run_seed(seed: int, hargs: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.scripts import run_admissible_population as pop
    from cmc_inverse.scripts.run_error_budget_audit import svd_backward_error

    jd = pop.jacobians_at_seed(hargs, seed)
    root = 1.0 / np.sqrt(local_theta_prior_precision_diag(jd["n_regions"]))
    jw = jd["j64"] * root[None, :]
    fro = float(np.linalg.norm(jw, "fro"))
    e_qr, r = backward_qr(jw)
    e_svd_direct, s, _, parts = svd_backward_error(jw)
    saved = np.load(HET / "factors" / f"seed_{seed:05d}.npz")["R_iso"]
    return {
        "seed": seed,
        "status": "ok",
        "m": int(jw.shape[0]),
        "fro_jw": fro,
        "s_max": float(s[0]),
        "eps_qr": e_qr,
        "eps_qr_rel_fro": e_qr / fro,
        "eps_svd_direct": e_svd_direct,
        "eps_svd_direct_rel_fro": e_svd_direct / fro,
        "svd_direct_parts": parts.tolist(),
        "saved_R_max_abs_diff_rel": float(
            np.max(np.abs(np.abs(r) - np.abs(saved))) / np.max(np.abs(saved))
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    out = args.out / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    hargs = het_args()
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(hargs.box_floor))
    seeds = (
        [int(v) for v in args.seeds.split(",")]
        if args.seeds
        else sorted(int(f.stem.split("_")[1]) for f in (HET / "factors").glob("seed_*.npz"))
    )
    for seed in seeds:
        path = out / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        t0 = time.time()
        rec = run_seed(seed, hargs)
        rec["seconds"] = time.time() - t0
        path.write_text(json.dumps(rec, indent=1))
        print(
            f"seed {seed}: qr {rec['eps_qr_rel_fro']:.2e}  "
            f"svd {rec['eps_svd_direct_rel_fro']:.2e}  "
            f"R diff {rec['saved_R_max_abs_diff_rel']:.1e}  {rec['seconds']:.0f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
