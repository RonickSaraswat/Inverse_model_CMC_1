"""A8: per-point spectral data for the stationary figures (prior-tolerance curves, alignment,
share of each target below the error budget).

For every stationary point (neural-to-noise ratio 10) this saves the prior-rescaled singular
values s (188), each target's coordinates w = V' cw in the right-singular basis, its prior
variance nu, and the budget eps = 10 x the measured total (A3), in units where sigma = 1. The
same quantities as run_stationary_test, kept so that figures need no Jacobian.

    python -m cmc_inverse.scripts.build_stationary_figure_data \
      --out outputs/stationary_figure_data_a8_20261126

About 3 s per point.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

TARGETS = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if not Path("data/derived/admissible_population_20261026").is_dir():
        raise SystemExit("run from the cmc_inverse project directory (outputs/)")
    (args.out / "seeds").mkdir(parents=True, exist_ok=True)
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor
    from cmc_inverse.scripts.run_error_budget_audit import svd_backward_error
    from cmc_inverse.scripts.run_stationary_second_obs import parse_args as sp
    from cmc_inverse.scripts.run_stationary_second_obs import stationary_block

    set_self_connection_box_floor(0.1)
    sargs = sp(["--out", str(args.out)])
    seeds = sorted(
        json.load(open(f))["seed"]
        for f in glob.glob("outputs/stationary_test_a2_r10_20261123/seeds/*.json")
        if json.load(open(f))["status"] == "ok"
    )
    for seed in seeds:
        path = args.out / "seeds" / f"seed_{seed:05d}.npz"
        if path.exists():
            continue
        t0 = time.time()
        st = stationary_block(seed, sargs)
        if st is None:
            continue
        sd = np.concatenate([st["sd_theta"], st["sd_noise"]])
        e_svd, s, vt, _ = svd_backward_error(st["a"] * sd[None, :])
        w = {}
        nu = {}
        for t in TARGETS:
            g = np.concatenate(
                [
                    np.asarray(EI_ESTIMANDS[t].raw_gradient(st["theta_rc"])).reshape(-1),
                    np.zeros(st["sd_noise"].size),
                ]
            )
            cw = g * sd
            nu[t] = float(cw @ cw)
            w[t] = vt @ cw
        np.savez_compressed(
            path,
            s=s,
            eps=st["eps_w"] + e_svd,
            **{f"w__{t}": w[t] for t in TARGETS},
            **{f"nu__{t}": nu[t] for t in TARGETS},
        )
        print(f"seed {seed}  {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
